"""Semantic-boundary reconstruction fusion for RGB+Edge features."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.extraction.c3k2_variants import CSP_MSDWResV2
from ultralytics.nn.modules.conv import Conv

__all__ = ("SBRFusion",)


class SBRFusion(nn.Module):
    """Replace ``Concat + CSP_MSDWResV2`` with semantic-boundary reconstruction.

    The main path is the proven concat reconstruction baseline. A lightweight
    auxiliary path extracts high-frequency Edge detail and injects it only at
    locations supported by both a boundary gate and a semantic gate. The detail
    residual is RMS-calibrated against the reconstructed feature, so the learned
    scalar represents a real relative amplitude and cannot be bypassed by an
    unbounded correction convolution.

    Args:
        inc: Input channels as ``[c_rgb, c_edge]``.
        ouc: Output channels of the reconstructed feature.
        num_blocks: Number of internal MSDWResV2 blocks.
        detail_ratio: Width ratio of the Edge-detail branch.
        max_scale: Maximum RMS-relative boundary residual strength.
        scale_init: Initial residual strength in ``(0, max_scale)``.
        expansion: Expansion ratio of the internal CSP reconstruction.
        partial_ratio: Multi-scale partial-channel ratio in MSDWResV2.
        reduction: Channel reduction ratio in MSDWResV2.
        gamma_init: Initial residual scale used inside MSDWResV2.
        highpass_kernel: Odd average-pooling kernel used to extract Edge detail.
        eps: Numerical stability constant for RMS calibration.
    """

    def __init__(
        self,
        inc: Sequence[int] | int,
        ouc: int | None = None,
        num_blocks: int = 1,
        detail_ratio: float = 0.25,
        max_scale: float = 0.10,
        scale_init: float = 0.05,
        expansion: float = 0.5,
        partial_ratio: float = 0.5,
        reduction: int = 8,
        gamma_init: float = 0.10,
        highpass_kernel: int = 3,
        eps: float = 1e-6,
    ):
        super().__init__()
        if isinstance(inc, int):
            c_rgb = c_edge = int(inc)
        else:
            if len(inc) != 2:
                raise ValueError(f"SBRFusion expects two input channel values, got {inc}")
            c_rgb, c_edge = int(inc[0]), int(inc[1])
        ouc = int(ouc or c_rgb)

        if min(c_rgb, c_edge, ouc) <= 0:
            raise ValueError(f"SBRFusion channel values must be positive, got inc={inc}, ouc={ouc}")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        if not 0.0 < detail_ratio <= 1.0:
            raise ValueError(f"detail_ratio must be in (0, 1], got {detail_ratio}")
        if max_scale <= 0.0:
            raise ValueError(f"max_scale must be positive, got {max_scale}")
        if not 0.0 < scale_init < max_scale:
            raise ValueError(f"scale_init must be in (0, max_scale), got {scale_init} vs {max_scale}")
        if not 0.0 < expansion <= 1.0:
            raise ValueError(f"expansion must be in (0, 1], got {expansion}")
        if not 0.0 < partial_ratio <= 1.0:
            raise ValueError(f"partial_ratio must be in (0, 1], got {partial_ratio}")
        if reduction <= 0:
            raise ValueError(f"reduction must be positive, got {reduction}")
        if highpass_kernel <= 1 or highpass_kernel % 2 == 0:
            raise ValueError(f"highpass_kernel must be an odd number greater than 1, got {highpass_kernel}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        detail_channels = max(int(ouc * detail_ratio), 8)
        self.highpass_kernel = int(highpass_kernel)
        self.max_scale = float(max_scale)
        self.eps = float(eps)

        # Strong main path: exactly the role of Concat + CSP_MSDWResV2.
        self.reconstruct = CSP_MSDWResV2(
            c_rgb + c_edge,
            ouc,
            n=num_blocks,
            shortcut=True,
            e=expansion,
            partial_ratio=partial_ratio,
            reduction=reduction,
            gamma_init=gamma_init,
        )

        # Edge detail is projected after explicit high-pass extraction. It is
        # intentionally independent of RGB channel ordering.
        self.detail_proj = nn.Sequential(
            Conv(c_edge, detail_channels, 1, 1),
            Conv(detail_channels, detail_channels, 3, 1, g=detail_channels),
            nn.Conv2d(detail_channels, ouc, 1, bias=False),
        )
        self.boundary_gate = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=True),
            nn.Sigmoid(),
        )
        self.semantic_gate = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=True),
            nn.Sigmoid(),
        )

        scale_ratio = float(scale_init) / self.max_scale
        scale_logit = math.log(scale_ratio / (1.0 - scale_ratio))
        self.scale_param = nn.Parameter(torch.tensor(scale_logit, dtype=torch.float32))

    @property
    def residual_scale(self) -> torch.Tensor:
        """Return the positive RMS-relative residual scale."""
        return self.max_scale * torch.sigmoid(self.scale_param)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("SBRFusion expects [rgb_feature, edge_feature]")
        rgb, edge = x
        if not isinstance(rgb, torch.Tensor) or not isinstance(edge, torch.Tensor):
            raise ValueError("SBRFusion inputs must be torch tensors")
        if rgb.ndim != 4 or edge.ndim != 4:
            raise ValueError(f"SBRFusion expects 4D inputs, got rgb={rgb.shape}, edge={edge.shape}")
        if rgb.shape[0] != edge.shape[0] or rgb.shape[-2:] != edge.shape[-2:]:
            raise ValueError(f"RGB/Edge batch and spatial shapes must match, got rgb={rgb.shape}, edge={edge.shape}")

        shared = self.reconstruct(torch.cat((rgb, edge), dim=1))

        edge_low = F.avg_pool2d(
            edge,
            kernel_size=self.highpass_kernel,
            stride=1,
            padding=self.highpass_kernel // 2,
        )
        edge_high = edge - edge_low
        edge_abs = edge_high.abs()

        detail = self.detail_proj(edge_high)
        detail_rms = torch.sqrt(detail.square().mean(dim=(2, 3), keepdim=True) + self.eps)
        shared_rms = torch.sqrt(shared.square().mean(dim=(2, 3), keepdim=True) + self.eps).detach()
        detail = detail / detail_rms * shared_rms

        boundary_seed = torch.cat(
            (edge_abs.mean(1, keepdim=True), edge_abs.amax(1, keepdim=True)),
            dim=1,
        )
        semantic_seed = torch.cat(
            (shared.mean(1, keepdim=True), shared.amax(1, keepdim=True)),
            dim=1,
        )
        gate = self.boundary_gate(boundary_seed) * self.semantic_gate(semantic_seed)

        return shared + self.residual_scale * gate * detail
