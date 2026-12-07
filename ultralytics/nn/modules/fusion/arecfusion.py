"""Asymmetric reliability-guided Edge calibration fusion for RGB+Edge detection."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.extraction.c3k2_variants import CSP_MSDWResV2
from ultralytics.nn.modules.conv import Conv

__all__ = ("ARECFusion",)


class ARECFusion(nn.Module):
    """Replace ``Concat + CSP_MSDWResV2`` with RGB-anchored Edge calibration.

    RGB remains unchanged and acts as the semantic anchor. A lightweight
    reliability estimator measures spatial and channel agreement between
    aligned RGB/Edge features, then only attenuates unreliable Edge responses.
    The calibrated pair is reconstructed by the same CSP_MSDWResV2 role used
    in the baseline, without adding a post-fusion residual.

    Args:
        inc: Input channels as ``[c_rgb, c_edge]``.
        ouc: Output channels of the reconstructed feature.
        num_blocks: Number of internal MSDWResV2 blocks.
        hidden_ratio: Width ratio of the reliability embeddings.
        max_suppression: Maximum fraction by which an unreliable Edge response can be reduced.
        suppression_init: Initial suppression strength in ``(0, max_suppression)``.
        expansion: CSP expansion ratio.
        partial_ratio: MSDWResV2 partial-channel ratio.
        reduction: MSDWResV2 channel reduction ratio.
        gamma_init: MSDWResV2 internal residual initialization.
        shortcut: Whether internal MSDWResV2 blocks use residual shortcuts.
        eps: Numerical stability constant used by feature normalization.
    """

    is_arec_fusion = True

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        num_blocks: int = 1,
        hidden_ratio: float = 0.25,
        max_suppression: float = 0.50,
        suppression_init: float = 0.10,
        expansion: float = 0.5,
        partial_ratio: float = 0.5,
        reduction: int = 8,
        gamma_init: float = 0.10,
        shortcut: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 2:
            raise ValueError(f"ARECFusion expects two input channel values, got {inc}")
        c_rgb, c_edge = (int(c) for c in inc)
        ouc = int(ouc)
        if min(c_rgb, c_edge, ouc) <= 0:
            raise ValueError(f"ARECFusion channels must be positive, got inc={inc}, ouc={ouc}")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        if not 0.0 < hidden_ratio <= 1.0:
            raise ValueError(f"hidden_ratio must be in (0, 1], got {hidden_ratio}")
        if not 0.0 < suppression_init < max_suppression <= 1.0:
            raise ValueError(
                "expected 0 < suppression_init < max_suppression <= 1, got "
                f"{suppression_init}, {max_suppression}"
            )
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        hidden_channels = max(16, int(round(min(c_rgb, c_edge) * hidden_ratio)))
        channel_hidden = max(8, hidden_channels // 4)
        self.max_suppression = float(max_suppression)
        self.eps = float(eps)

        # Modality-specific projections are needed because corresponding RGB
        # and Edge backbone channels do not necessarily share semantics.
        self.rgb_align = Conv(c_rgb, hidden_channels, 1, 1)
        self.edge_align = Conv(c_edge, hidden_channels, 1, 1)

        # Four interpretable spatial cues: cosine agreement, discrepancy,
        # RGB response strength, and Edge response strength.
        self.spatial_confidence = nn.Sequential(
            Conv(4, 8, 3, 1),
            nn.Conv2d(8, 1, 1, bias=True),
        )
        self.channel_confidence = nn.Sequential(
            nn.Conv2d(3 * hidden_channels, channel_hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(channel_hidden, c_edge, 1, bias=True),
        )

        # A high initial confidence keeps this module close to the plain
        # Concat+CSP baseline while still allowing useful first-step gradients.
        nn.init.normal_(self.spatial_confidence[-1].weight, mean=0.0, std=1e-2)
        nn.init.constant_(self.spatial_confidence[-1].bias, 2.0)
        nn.init.normal_(self.channel_confidence[-1].weight, mean=0.0, std=1e-2)
        nn.init.constant_(self.channel_confidence[-1].bias, 2.0)

        ratio = float(suppression_init) / self.max_suppression
        self.suppression_param = nn.Parameter(
            torch.tensor(math.log(ratio / (1.0 - ratio)), dtype=torch.float32)
        )

        # Preserve the original Concat + CSP_MSDWResV2 reconstruction role.
        self.reconstruct = CSP_MSDWResV2(
            c_rgb + c_edge,
            ouc,
            n=num_blocks,
            shortcut=shortcut,
            e=expansion,
            partial_ratio=partial_ratio,
            reduction=reduction,
            gamma_init=gamma_init,
        )

    @property
    def suppression_scale(self) -> torch.Tensor:
        """Return the bounded maximum Edge attenuation strength."""
        return self.max_suppression * torch.sigmoid(self.suppression_param)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("ARECFusion expects [rgb_feature, edge_feature]")
        rgb, edge = x
        if not isinstance(rgb, torch.Tensor) or not isinstance(edge, torch.Tensor):
            raise ValueError("ARECFusion inputs must be torch tensors")
        if rgb.ndim != 4 or edge.ndim != 4:
            raise ValueError(f"ARECFusion expects 4D inputs, got rgb={rgb.shape}, edge={edge.shape}")
        if rgb.shape[0] != edge.shape[0] or rgb.shape[-2:] != edge.shape[-2:]:
            raise ValueError(f"RGB/Edge batch and spatial shapes must match, got rgb={rgb.shape}, edge={edge.shape}")

        rgb_embed = self.rgb_align(rgb)
        edge_embed = self.edge_align(edge)
        rgb_unit = F.normalize(rgb_embed.float(), dim=1, eps=self.eps)
        edge_unit = F.normalize(edge_embed.float(), dim=1, eps=self.eps)

        agreement = (rgb_unit * edge_unit).sum(1, keepdim=True).add(1.0).mul(0.5)
        discrepancy = (rgb_unit - edge_unit).abs().mean(1, keepdim=True)
        rgb_energy = rgb_embed.float().abs().mean(1, keepdim=True)
        edge_energy = edge_embed.float().abs().mean(1, keepdim=True)
        energy_norm = (rgb_energy + edge_energy).detach().clamp_min(self.eps)
        spatial_cues = torch.cat(
            (agreement, discrepancy, rgb_energy / energy_norm, edge_energy / energy_norm),
            dim=1,
        ).to(rgb.dtype)
        # A weak analytic agreement prior gives the alignment projections a
        # direct gradient from the first iteration without dominating the
        # learned confidence head.
        agreement_prior = 0.25 * (agreement - 0.5).to(rgb.dtype)
        spatial_reliability = (self.spatial_confidence(spatial_cues) + agreement_prior).sigmoid()

        pooled = torch.cat(
            (
                F.adaptive_avg_pool2d(rgb_embed, 1),
                F.adaptive_avg_pool2d(edge_embed, 1),
                F.adaptive_avg_pool2d((rgb_embed - edge_embed).abs(), 1),
            ),
            dim=1,
        )
        channel_reliability = self.channel_confidence(pooled).sigmoid()

        reliability = 0.5 * (spatial_reliability + channel_reliability)
        attenuation = 1.0 - self.suppression_scale.to(edge.dtype) * (1.0 - reliability)
        calibrated_edge = edge * attenuation
        return self.reconstruct(torch.cat((rgb, calibrated_edge), dim=1))
