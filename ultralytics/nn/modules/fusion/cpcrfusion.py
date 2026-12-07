"""Concat-preserving cross-scale complementary residual fusion."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ("CPCRFusion",)


class CPCRFusion(nn.Module):
    """Joint P4/P5 fusion that preserves native concatenation exactly at initialization.

    The module deliberately does not align, filter, or reweight either raw
    modality.  It first forms the standard ``Concat(RGB, Edge)`` features at
    P4 and P5.  Its only learned contribution is a bounded residual made from
    the component of Edge that is orthogonal to RGB at every spatial location.
    A global descriptor from the *other* scale controls this residual, so P5
    semantics can decide how much P4 geometric complement is injected and P4
    geometry can decide how much P5 complementary Edge information is injected.

    Args:
        inc: Channels ``[rgb_p4, edge_p4, rgb_p5, edge_p5]``. RGB and Edge
            widths must match within each scale.
        hidden_channels: Bottleneck width of the two cross-scale gate MLPs.
        max_gain: Maximum absolute complementary residual gain.
        gain_init: Initial signed gain.  ``0.0`` makes the outputs exactly
            equal to the two native Concats.
        eps: Stability term for the orthogonal projection.
    """

    def __init__(
        self,
        inc: Sequence[int],
        hidden_channels: int = 32,
        max_gain: float = 0.10,
        gain_init: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 4:
            raise ValueError(f"CPCRFusion expects [rgb_p4, edge_p4, rgb_p5, edge_p5], got {inc}")
        c_r4, c_e4, c_r5, c_e5 = (int(c) for c in inc)
        if min(c_r4, c_e4, c_r5, c_e5) <= 0 or c_r4 != c_e4 or c_r5 != c_e5:
            raise ValueError(f"CPCRFusion requires equal positive RGB/Edge widths per scale, got {inc}")
        if hidden_channels <= 0:
            raise ValueError(f"hidden_channels must be positive, got {hidden_channels}")
        if not 0.0 < max_gain < 1.0:
            raise ValueError(f"max_gain must be in (0, 1), got {max_gain}")
        if abs(gain_init) >= max_gain:
            raise ValueError(f"abs(gain_init) must be smaller than max_gain, got {gain_init} vs {max_gain}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        self.c4, self.c5 = c_r4, c_r5
        self.max_gain = float(max_gain)
        self.eps = float(eps)

        # P5 descriptor controls the P4 complementary residual; P4 controls P5.
        self.p5_to_p4 = self._make_gate(3 * c_r5, int(hidden_channels), c_r4)
        self.p4_to_p5 = self._make_gate(3 * c_r4, int(hidden_channels), c_r5)

        gain_ratio = float(gain_init) / self.max_gain
        self.p4_gain_parameter = nn.Parameter(torch.tensor(math.atanh(gain_ratio), dtype=torch.float32))
        self.p5_gain_parameter = nn.Parameter(torch.tensor(math.atanh(gain_ratio), dtype=torch.float32))

    @staticmethod
    def _make_gate(in_channels: int, hidden_channels: int, out_channels: int) -> nn.Sequential:
        """Build a zero-logit gate so its initial multiplicative value is one."""
        gate = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_channels, out_channels),
        )
        nn.init.zeros_(gate[-1].weight)
        nn.init.zeros_(gate[-1].bias)
        return gate

    @property
    def p4_gain(self) -> torch.Tensor:
        """Bounded signed P4 residual gain."""
        return self.max_gain * torch.tanh(self.p4_gain_parameter)

    @property
    def p5_gain(self) -> torch.Tensor:
        """Bounded signed P5 residual gain."""
        return self.max_gain * torch.tanh(self.p5_gain_parameter)

    def _orthogonal_edge(self, rgb: torch.Tensor, edge: torch.Tensor) -> torch.Tensor:
        """Remove the per-location RGB projection from Edge in float32."""
        rgb_float, edge_float = rgb.float(), edge.float()
        projection = (rgb_float * edge_float).sum(dim=1, keepdim=True)
        projection = projection / (rgb_float.square().sum(dim=1, keepdim=True) + self.eps)
        return (edge_float - projection * rgb_float).to(edge.dtype)

    @staticmethod
    def _descriptor(rgb: torch.Tensor, edge: torch.Tensor, edge_orthogonal: torch.Tensor) -> torch.Tensor:
        """Summarize raw modalities and their genuinely complementary Edge energy."""
        return torch.cat(
            (
                F.adaptive_avg_pool2d(rgb, 1).flatten(1),
                F.adaptive_avg_pool2d(edge, 1).flatten(1),
                F.adaptive_avg_pool2d(edge_orthogonal.abs(), 1).flatten(1),
            ),
            dim=1,
        )

    @staticmethod
    def _validate_feature(name: str, feature: torch.Tensor, channels: int) -> None:
        if not isinstance(feature, torch.Tensor) or feature.ndim != 4:
            raise ValueError(f"{name} must be a 4D tensor, got {type(feature).__name__}")
        if feature.shape[1] != channels:
            raise ValueError(f"{name} expected {channels} channels, got {feature.shape[1]}")

    def forward(self, x: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return concat-width P4 and P5 features for their original CSP blocks."""
        if not isinstance(x, (list, tuple)) or len(x) != 4:
            raise ValueError("CPCRFusion expects [rgb_p4, edge_p4, rgb_p5, edge_p5]")
        rgb4, edge4, rgb5, edge5 = x
        self._validate_feature("rgb_p4", rgb4, self.c4)
        self._validate_feature("edge_p4", edge4, self.c4)
        self._validate_feature("rgb_p5", rgb5, self.c5)
        self._validate_feature("edge_p5", edge5, self.c5)
        if rgb4.shape != edge4.shape or rgb5.shape != edge5.shape:
            raise ValueError(
                f"CPCRFusion requires matching RGB/Edge shapes per scale, got P4={rgb4.shape}/{edge4.shape}, "
                f"P5={rgb5.shape}/{edge5.shape}"
            )

        edge4_orthogonal = self._orthogonal_edge(rgb4, edge4)
        edge5_orthogonal = self._orthogonal_edge(rgb5, edge5)

        # 2 * sigmoid gives a neutral value of 1.0 at zero logits.  Gates only
        # affect the residual; the raw concatenated carrier is never attenuated.
        gate4 = (2.0 * torch.sigmoid(self.p5_to_p4(self._descriptor(rgb5, edge5, edge5_orthogonal)))).to(edge4.dtype)
        gate5 = (2.0 * torch.sigmoid(self.p4_to_p5(self._descriptor(rgb4, edge4, edge4_orthogonal)))).to(edge5.dtype)
        edge4_enhanced = edge4 + self.p4_gain.to(edge4.dtype) * gate4[:, :, None, None] * edge4_orthogonal
        edge5_enhanced = edge5 + self.p5_gain.to(edge5.dtype) * gate5[:, :, None, None] * edge5_orthogonal
        return torch.cat((rgb4, edge4_enhanced), dim=1), torch.cat((rgb5, edge5_enhanced), dim=1)
