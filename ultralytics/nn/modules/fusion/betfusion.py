"""Boundary-aware edge transport fusion for RGB+Edge object detection."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.extraction.c3k2_variants import CSP_MSDWResV2
from ultralytics.nn.modules.conv import Conv

__all__ = ("BETFusion",)


class BETFusion(nn.Module):
    """Replace P3 ``Concat + CSP_MSDWResV2`` with boundary-aware edge transport.

    The first two inputs reproduce the original semantic neck path. The third
    input is the high-resolution Edge feature. Only a small output-channel
    subset receives RMS-calibrated Edge detail gated by a learned boundary map.
    The module is optimized only by the original detection losses.
    """

    is_bet_fusion = True

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        num_blocks: int = 1,
        transport_ratio: float = 0.25,
        min_scale: float = 0.02,
        max_scale: float = 0.12,
        scale_init: float = 0.05,
        expansion: float = 0.5,
        partial_ratio: float = 0.5,
        reduction: int = 8,
        gamma_init: float = 0.10,
        highpass_kernel: int = 3,
        eps: float = 1e-6,
    ):
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 3:
            raise ValueError(f"BETFusion expects three input channel values, got {inc}")
        c_context, c_rgb, c_edge = (int(c) for c in inc)
        ouc = int(ouc)
        if min(c_context, c_rgb, c_edge, ouc) <= 0:
            raise ValueError(f"BETFusion channel values must be positive, got inc={inc}, ouc={ouc}")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        if not 0.0 < transport_ratio < 1.0:
            raise ValueError(f"transport_ratio must be in (0, 1), got {transport_ratio}")
        if not 0.0 <= min_scale < scale_init < max_scale:
            raise ValueError(
                f"expected 0 <= min_scale < scale_init < max_scale, got "
                f"{min_scale}, {scale_init}, {max_scale}"
            )
        if highpass_kernel <= 1 or highpass_kernel % 2 == 0:
            raise ValueError(f"highpass_kernel must be an odd number greater than 1, got {highpass_kernel}")

        transport_channels = max(8, int(round(ouc * transport_ratio)))
        transport_channels = min(transport_channels, ouc - 1)
        hidden_channels = max(16, transport_channels)

        self.transport_channels = transport_channels
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.highpass_kernel = int(highpass_kernel)
        self.eps = float(eps)

        # Preserve the proven Concat(context, RGB) + CSP_MSDWResV2 path.
        self.reconstruct = CSP_MSDWResV2(
            c_context + c_rgb,
            ouc,
            n=num_blocks,
            shortcut=False,
            e=expansion,
            partial_ratio=partial_ratio,
            reduction=reduction,
            gamma_init=gamma_init,
        )
        self.edge_encoder = nn.Sequential(
            Conv(c_edge, hidden_channels, 1, 1),
            Conv(hidden_channels, hidden_channels, 3, 1, g=hidden_channels),
        )
        self.semantic_encoder = Conv(ouc, hidden_channels, 1, 1)
        self.boundary_head = nn.Sequential(
            Conv(2 * hidden_channels, hidden_channels, 3, 1),
            nn.Conv2d(hidden_channels, 1, 1, bias=True),
        )
        self.transport = nn.Sequential(
            Conv(hidden_channels, transport_channels, 3, 1, g=hidden_channels),
            nn.Conv2d(transport_channels, transport_channels, 1, bias=False),
        )

        nn.init.constant_(self.boundary_head[-1].bias, -2.0)
        ratio = (float(scale_init) - self.min_scale) / (self.max_scale - self.min_scale)
        self.scale_param = nn.Parameter(torch.tensor(math.log(ratio / (1.0 - ratio)), dtype=torch.float32))

    @property
    def residual_scale(self) -> torch.Tensor:
        """Return the bounded RMS-relative edge transport strength."""
        return self.min_scale + (self.max_scale - self.min_scale) * torch.sigmoid(self.scale_param)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 3:
            raise ValueError("BETFusion expects [context_feature, rgb_feature, edge_feature]")
        context, rgb, edge = x
        if not all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in x):
            raise ValueError("BETFusion inputs must be 4D torch tensors")
        shape = context.shape[0], context.shape[-2], context.shape[-1]
        if any((t.shape[0], t.shape[-2], t.shape[-1]) != shape for t in (rgb, edge)):
            raise ValueError(
                f"BETFusion batch/spatial shapes must match, got context={context.shape}, "
                f"rgb={rgb.shape}, edge={edge.shape}"
            )

        base = self.reconstruct(torch.cat((context, rgb), dim=1))
        edge_high = edge - F.avg_pool2d(
            edge,
            kernel_size=self.highpass_kernel,
            stride=1,
            padding=self.highpass_kernel // 2,
        )
        edge_feature = self.edge_encoder(edge_high)
        semantic_feature = self.semantic_encoder(base)
        boundary_logits = self.boundary_head(torch.cat((semantic_feature, edge_feature), dim=1))

        detail = self.transport(edge_feature)
        semantic_channels = base.shape[1] - self.transport_channels
        base_semantic, base_detail = base.split((semantic_channels, self.transport_channels), dim=1)
        detail_rms = torch.sqrt(detail.float().square().mean((2, 3), keepdim=True) + self.eps)
        base_rms = torch.sqrt(base_detail.detach().float().square().mean((2, 3), keepdim=True) + self.eps)
        detail = (detail.float() / detail_rms * base_rms).to(base.dtype)
        gate = boundary_logits.sigmoid().to(base.dtype)
        refined_detail = base_detail + self.residual_scale.to(base.dtype) * gate * detail
        return torch.cat((base_semantic, refined_detail), dim=1)
