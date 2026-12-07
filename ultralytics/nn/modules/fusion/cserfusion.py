"""Cross-scale edge residual fusion for RGB+Edge object detection.

The Edge branch is used as structural evidence instead of a second semantic
stream. P4 extracts a reliability-filtered boundary residual, while P5
propagates that residual across scales and uses Edge-P5 only as a confidence
calibrator. Both blocks preserve the channel width of plain concatenation so
the following CSP block remains identical to the concat baseline.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv

__all__ = ("CSERFusionP4", "CSERFusionP5")


def _bounded_scale(init: float, maximum: float) -> nn.Parameter:
    """Create an unconstrained parameter mapped to (-maximum, maximum)."""
    if maximum <= 0.0 or abs(init) >= maximum:
        raise ValueError(f"require maximum > 0 and abs(init) < maximum, got init={init}, maximum={maximum}")
    return nn.Parameter(torch.tensor(math.atanh(init / maximum), dtype=torch.float32))


def _validate_inputs(x: Sequence[torch.Tensor], count: int, name: str) -> None:
    if not isinstance(x, (list, tuple)) or len(x) != count:
        raise ValueError(f"{name} expects {count} input tensors, got {type(x).__name__}")
    if any(not isinstance(t, torch.Tensor) or t.ndim != 4 for t in x):
        raise ValueError(f"{name} expects BCHW tensors, got {[getattr(t, 'shape', None) for t in x]}")


class CSERFusionP4(nn.Module):
    """RGB-anchored reliable edge residual fusion at P4.

    Output is ``cat([rgb, bounded_reliable_edge_residual], 1)``. Its width is
    therefore the same as ordinary RGB/Edge concatenation when the two input
    widths are equal.
    """

    def __init__(
        self,
        inc: Sequence[int],
        max_scale: float = 0.35,
        scale_init: float = 0.10,
        reduction: int = 8,
    ):
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 2:
            raise ValueError(f"CSERFusionP4 expects [c_rgb, c_edge], got {inc}")
        c_rgb, c_edge = (int(c) for c in inc)
        if min(c_rgb, c_edge, reduction) <= 0:
            raise ValueError(f"channels and reduction must be positive, got inc={inc}, reduction={reduction}")

        hidden = max(c_rgb // reduction, 8)
        self.max_scale = float(max_scale)
        self.scale_param = _bounded_scale(float(scale_init), self.max_scale)
        self.edge_align = Conv(c_edge, c_rgb, 1, 1)
        self.residual_refine = nn.Sequential(
            Conv(c_rgb, c_rgb, 3, 1, g=c_rgb),
            Conv(c_rgb, c_rgb, 1, 1, act=False),
        )
        self.channel_confidence = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2 * c_rgb, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_rgb, 1, bias=True),
            nn.Sigmoid(),
        )
        self.spatial_confidence = nn.Sequential(
            nn.Conv2d(4, 1, 7, padding=3, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        _validate_inputs(x, 2, self.__class__.__name__)
        rgb, edge = x
        if rgb.shape[0] != edge.shape[0] or rgb.shape[-2:] != edge.shape[-2:]:
            raise ValueError(f"P4 RGB/Edge shapes must align, got {rgb.shape} and {edge.shape}")

        edge = self.edge_align(edge)
        edge_high = edge - F.avg_pool2d(edge, kernel_size=3, stride=1, padding=1)
        discrepancy = torch.abs(rgb - edge)
        spatial_seed = torch.cat(
            (
                edge_high.abs().mean(1, keepdim=True),
                edge_high.abs().amax(1, keepdim=True),
                discrepancy.mean(1, keepdim=True),
                discrepancy.amax(1, keepdim=True),
            ),
            dim=1,
        )
        confidence = self.channel_confidence(torch.cat((rgb, edge), dim=1))
        confidence = confidence * self.spatial_confidence(spatial_seed)
        scale = self.max_scale * torch.tanh(self.scale_param)
        residual = scale * confidence * self.residual_refine(edge_high)
        return torch.cat((rgb, residual), dim=1)


class CSERFusionP5(nn.Module):
    """Cross-scale P5 fusion without direct Edge-P5 feature injection.

    Inputs are ``[rgb_p5, edge_p5, p4_cser_output]``. The second half of the
    P4 output is its filtered boundary residual. It is downsampled to P5 and
    calibrated by RGB/Edge-P5 agreement; Edge-P5 controls confidence only.
    """

    def __init__(
        self,
        inc: Sequence[int],
        max_scale: float = 0.25,
        scale_init: float = 0.05,
        reduction: int = 8,
    ):
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 3:
            raise ValueError(f"CSERFusionP5 expects [c_rgb5, c_edge5, c_p4_fused], got {inc}")
        c_rgb, c_edge, c_p4 = (int(c) for c in inc)
        if min(c_rgb, c_edge, c_p4, reduction) <= 0 or c_p4 % 2:
            raise ValueError(f"invalid channels/reduction, got inc={inc}, reduction={reduction}")

        c_p4_residual = c_p4 // 2
        hidden = max(c_rgb // reduction, 8)
        self.p4_split = c_p4_residual
        self.max_scale = float(max_scale)
        self.scale_param = _bounded_scale(float(scale_init), self.max_scale)
        self.edge_align = Conv(c_edge, c_rgb, 1, 1)
        self.residual_downsample = Conv(c_p4_residual, c_rgb, 3, 2)
        self.residual_refine = nn.Sequential(
            Conv(c_rgb, c_rgb, 3, 1, g=c_rgb),
            Conv(c_rgb, c_rgb, 1, 1, act=False),
        )
        self.channel_confidence = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(3 * c_rgb, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_rgb, 1, bias=True),
            nn.Sigmoid(),
        )
        self.spatial_confidence = nn.Sequential(
            nn.Conv2d(4, 1, 5, padding=2, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        _validate_inputs(x, 3, self.__class__.__name__)
        rgb, edge, p4_fused = x
        if rgb.shape[0] != edge.shape[0] or rgb.shape[-2:] != edge.shape[-2:]:
            raise ValueError(f"P5 RGB/Edge shapes must align, got {rgb.shape} and {edge.shape}")
        if p4_fused.shape[1] != 2 * self.p4_split:
            raise ValueError(f"unexpected P4 fusion width {p4_fused.shape[1]}, expected {2 * self.p4_split}")

        # The P4 module guarantees [RGB, residual], so only its residual half
        # is propagated. This prevents RGB duplication in the P5 branch.
        p4_residual = p4_fused[:, self.p4_split :, :, :]
        propagated = self.residual_downsample(p4_residual)
        if propagated.shape[-2:] != rgb.shape[-2:]:
            propagated = F.interpolate(propagated, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        edge = self.edge_align(edge)
        edge_high = edge - F.avg_pool2d(edge, kernel_size=3, stride=1, padding=1)
        disagreement = torch.abs(rgb - edge)
        spatial_seed = torch.cat(
            (
                propagated.abs().mean(1, keepdim=True),
                propagated.abs().amax(1, keepdim=True),
                edge_high.abs().mean(1, keepdim=True),
                disagreement.mean(1, keepdim=True),
            ),
            dim=1,
        )
        confidence = self.channel_confidence(torch.cat((rgb, edge, propagated), dim=1))
        confidence = confidence * self.spatial_confidence(spatial_seed)
        scale = self.max_scale * torch.tanh(self.scale_param)
        residual = scale * confidence * self.residual_refine(propagated)
        return torch.cat((rgb, residual), dim=1)
