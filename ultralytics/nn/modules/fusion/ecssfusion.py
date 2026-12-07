"""Reliability-Adaptive Signed-Energy ECSS (RASE-ECSS).

The block is a true plug-in feature transform: it changes neither the Detect
head nor the loss and requires no auxiliary targets, pretrained weights or
epoch-aware schedule. Zero-initialized signed frequency gates make its initial
output exactly equal to the RGB semantic carrier, while a learned reliability
map lets unreliable Edge observations fall back to the RGB path. High and
middle bands can both be enhanced or suppressed instead of being assigned a
fixed dataset-specific direction.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv

__all__ = ("ECSSFusion",)


class ECSSFusion(nn.Module):
    """RASE-ECSS fusion for ``[semantic_P3, RGB_P3, Edge_P2]``.

    Edge-P2 is reduced to P3 with pixel-unshuffle, preserving its four spatial
    sub-cells. RGB and Edge embeddings form agreement, discrepancy and raw
    local-energy cues. These predict group-wise signed high/middle frequency
    weights and an explicit reliability map. The carrier itself remains RGB:

    ``out = semantic + max_gain * tanh(channel_scale) * reliability * signed_residual``.

    The signed-gate projection starts at zero. Consequently the module is an
    exact identity at initialization while its gate receives detection
    gradients immediately and every branch remains in the DDP autograd graph.
    """

    is_ecss_fusion = True

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        hidden_ratio: float = 0.25,
        max_gain: float = 0.20,
        gate_groups: int = 8,
        eps: float = 1e-6,
    ):
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 3:
            raise ValueError(f"ECSSFusion expects [semantic P3, RGB P3, Edge P2] channels, got {inc}")
        c_semantic, c_rgb, c_edge = (int(c) for c in inc)
        ouc = int(ouc)
        if min(c_semantic, c_rgb, c_edge, ouc) <= 0:
            raise ValueError(f"ECSSFusion channels must be positive, got inc={inc}, ouc={ouc}")
        if not 0.0 < hidden_ratio <= 1.0:
            raise ValueError(f"hidden_ratio must be in (0, 1], got {hidden_ratio}")
        if max_gain <= 0.0 or eps <= 0.0:
            raise ValueError(f"max_gain and eps must be positive, got {max_gain}, {eps}")
        gate_groups = int(gate_groups)
        if gate_groups <= 0:
            raise ValueError(f"gate_groups must be positive, got {gate_groups}")
        gate_groups = min(gate_groups, ouc)
        while ouc % gate_groups:
            gate_groups -= 1

        hidden = max(16, int(round(min(c_rgb, c_edge, ouc) * hidden_ratio)))
        self.max_gain = float(max_gain)
        self.gate_groups = gate_groups
        self.channels_per_group = ouc // gate_groups
        self.eps = float(eps)
        # Nonzero LayerScale avoids a double-zero gate while tanh keeps the
        # learned per-channel residual strength bounded by max_gain.
        self.channel_scale = nn.Parameter(torch.full((1, ouc, 1, 1), 0.5))

        self.semantic_align = Conv(c_semantic, ouc, 1, 1) if c_semantic != ouc else nn.Identity()
        self.rgb_encoder = nn.Sequential(
            Conv(c_rgb, hidden, 1, 1),
            Conv(hidden, hidden, 3, 1, g=hidden),
        )
        self.edge_encoder = nn.Sequential(
            Conv(c_edge, hidden, 1, 1),
            Conv(hidden, hidden, 3, 1, g=hidden),
        )
        self.edge_subcell = Conv(4 * hidden, hidden, 1, 1)

        # GroupNorm avoids extra running-statistics coupling between modalities.
        self.rgb_norm = nn.GroupNorm(1, hidden)
        self.edge_norm = nn.GroupNorm(1, hidden)
        self.gate_body = nn.Sequential(
            Conv(4 * hidden, hidden, 1, 1),
            Conv(hidden, hidden, 3, 1, g=hidden),
        )
        self.signed_gate = nn.Conv2d(hidden, 2 * gate_groups, 1, bias=True)
        nn.init.zeros_(self.signed_gate.weight)
        nn.init.zeros_(self.signed_gate.bias)

        reliability_hidden = max(hidden // 4, 8)
        self.reliability = nn.Sequential(
            Conv(hidden + 2, reliability_hidden, 1, 1),
            nn.Conv2d(reliability_hidden, 1, 1, bias=True),
        )
        nn.init.zeros_(self.reliability[-1].weight)
        nn.init.constant_(self.reliability[-1].bias, -1.0)

        self.high_refine = nn.Sequential(
            Conv(ouc, ouc, 3, 1, g=ouc),
            Conv(ouc, ouc, 1, 1, act=False),
        )
        self.middle_refine = nn.Sequential(
            Conv(ouc, ouc, 3, 1, g=ouc),
            Conv(ouc, ouc, 1, 1, act=False),
        )
        self.high_norm = nn.GroupNorm(1, ouc)
        self.middle_norm = nn.GroupNorm(1, ouc)

    @property
    def residual_scale(self) -> torch.Tensor:
        """Return per-channel residual strength bounded by ``max_gain``."""
        return self.max_gain * torch.tanh(self.channel_scale)

    def _align_edge(self, edge_p2: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        edge = self.edge_encoder(edge_p2)
        height, width = size
        if edge.shape[-2:] == (2 * height, 2 * width):
            return self.edge_subcell(F.pixel_unshuffle(edge, 2))
        edge = F.interpolate(edge, size=size, mode="bilinear", align_corners=False)
        return self.edge_subcell(edge.repeat(1, 4, 1, 1))

    def _relative_energy(self, feature: torch.Tensor) -> torch.Tensor:
        """Return bounded local energy before cross-modal feature normalization."""
        feature_f = feature.float()
        energy = feature_f.square().mean(1, keepdim=True).add(self.eps).sqrt()
        reference = energy.mean((-2, -1), keepdim=True).detach().add(self.eps)
        return (energy / reference).clamp(max=4.0).to(feature.dtype)

    def _energy_cap(self, residual: torch.Tensor, carrier: torch.Tensor) -> torch.Tensor:
        """Only attenuate a combined residual whose channel RMS exceeds the carrier."""
        residual_f = residual.float()
        carrier_f = carrier.detach().float()
        residual_rms = residual_f.square().mean((-2, -1), keepdim=True).add(self.eps).sqrt()
        carrier_rms = carrier_f.square().mean((-2, -1), keepdim=True).add(self.eps).sqrt()
        scale = (carrier_rms / residual_rms).clamp(max=1.0)
        return (residual_f * scale).to(carrier.dtype)

    def _expand_group_gate(self, gate: torch.Tensor) -> torch.Tensor:
        """Expand group-wise spatial coefficients to carrier channels."""
        return gate.repeat_interleave(self.channels_per_group, dim=1)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 3:
            raise ValueError("ECSSFusion expects [semantic_p3, rgb_p3, edge_p2]")
        semantic, rgb_p3, edge_p2 = x
        if any(not isinstance(t, torch.Tensor) or t.ndim != 4 for t in x):
            raise ValueError(f"ECSSFusion expects three BCHW tensors, got {[getattr(t, 'shape', None) for t in x]}")
        if not (semantic.shape[0] == rgb_p3.shape[0] == edge_p2.shape[0]):
            raise ValueError(f"ECSSFusion batch sizes must match, got {[t.shape for t in x]}")

        semantic = self.semantic_align(semantic)
        size = semantic.shape[-2:]
        if rgb_p3.shape[-2:] != size:
            rgb_p3 = F.interpolate(rgb_p3, size=size, mode="bilinear", align_corners=False)

        rgb_raw = self.rgb_encoder(rgb_p3)
        edge_raw = self._align_edge(edge_p2, size)
        rgb_energy = self._relative_energy(rgb_raw)
        edge_energy = self._relative_energy(edge_raw)
        rgb = self.rgb_norm(rgb_raw)
        edge = self.edge_norm(edge_raw)
        agreement = rgb * edge
        discrepancy = (rgb - edge).abs()
        gate_feature = self.gate_body(torch.cat((rgb, edge, agreement, discrepancy), 1))
        high_gate, middle_gate = self.signed_gate(gate_feature).tanh().chunk(2, 1)
        high_gate = self._expand_group_gate(high_gate)
        middle_gate = self._expand_group_gate(middle_gate)
        reliability = self.reliability(torch.cat((gate_feature, rgb_energy, edge_energy), 1)).sigmoid()

        blur3 = F.avg_pool2d(semantic, 3, 1, 1, count_include_pad=False)
        blur7 = F.avg_pool2d(semantic, 7, 1, 3, count_include_pad=False)
        high = self.high_norm(self.high_refine(semantic - blur3))
        middle = self.middle_norm(self.middle_refine(blur3 - blur7))
        spectral_residual = reliability * (high_gate * high + middle_gate * middle)
        spectral_residual = self._energy_cap(spectral_residual, semantic)

        return semantic + self.residual_scale.to(semantic.dtype) * spectral_residual
