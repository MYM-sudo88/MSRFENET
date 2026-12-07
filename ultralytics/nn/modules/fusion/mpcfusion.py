"""Marginal-preserving local soft-copula fusion for RGB+Edge detection."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.extraction.c3k2_variants import CSP_MSDWResV2

__all__ = ("MPCFusion",)


class MPCFusion(nn.Module):
    """Preserve raw Concat marginals and inject local rank dependence into CSP.

    Existing fusion blocks commonly overwrite RGB/Edge features with gates,
    alignment, subtraction, or residual reconstruction.  MPC instead treats
    native concatenation as the marginal-information carrier. Independent
    projections are converted to local soft empirical CDF values, from which
    concordance and asymmetric modality innovations are measured. These
    dependence descriptors enter the hidden state of the original
    CSP_MSDWResV2 through a zero-initialized projection.

    At initialization, ``relation_inject == 0`` and this module is numerically
    identical to ``CSP_MSDWResV2(cat(RGB, Edge))``. Raw modality features are
    never gated, scaled, aligned, or discarded.

    Args:
        inc: Input channels ``[c_rgb, c_edge]``.
        ouc: Output width of the native post-Concat CSP block.
        num_blocks: Number of internal MSDWResV2 units.
        shortcut: Shortcut setting of the native CSP block.
        relation_ratio: Relation projection width relative to ``ouc``.
        rank_kernels: Odd local windows used by the soft empirical CDF.
        temperature: Smoothness of pairwise rank comparisons.
        expansion: Native CSP hidden expansion ratio.
        partial_ratio: MSDWResV2 partial multi-scale ratio.
        reduction: MSDWResV2 channel-reduction factor.
        gamma_init: MSDWResV2 internal residual initialization.
        eps: Stability term for per-image standardization.
    """

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        num_blocks: int = 1,
        shortcut: bool = True,
        relation_ratio: float = 0.03125,
        rank_kernels: Sequence[int] = (3, 5),
        temperature: float = 0.50,
        expansion: float = 0.5,
        partial_ratio: float = 0.5,
        reduction: int = 8,
        gamma_init: float = 0.10,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 2:
            raise ValueError(f"MPCFusion expects channels [RGB, Edge], got {inc}")
        c_rgb, c_edge = (int(c) for c in inc)
        ouc = int(ouc)
        if min(c_rgb, c_edge, ouc, int(num_blocks)) <= 0:
            raise ValueError(f"MPCFusion channels and num_blocks must be positive, got inc={inc}, ouc={ouc}")
        if not 0.0 < relation_ratio <= 0.5:
            raise ValueError(f"relation_ratio must be in (0, 0.5], got {relation_ratio}")
        if not isinstance(rank_kernels, (list, tuple)) or not rank_kernels:
            raise ValueError(f"rank_kernels must be a non-empty sequence, got {rank_kernels}")
        kernels = tuple(int(k) for k in rank_kernels)
        if any(k < 3 or k % 2 == 0 for k in kernels):
            raise ValueError(f"rank_kernels must contain odd integers >= 3, got {kernels}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        relation_channels = max(8, int(round(ouc * float(relation_ratio))))
        self.in_channels = (c_rgb, c_edge)
        self.out_channels = ouc
        self.relation_channels = relation_channels
        self.rank_kernels = kernels
        self.temperature = float(temperature)
        self.eps = float(eps)

        # Separate projections do not assume aligned RGB/Edge channel indices.
        self.rgb_relation = nn.Conv2d(c_rgb, relation_channels, 1, bias=False)
        self.edge_relation = nn.Conv2d(c_edge, relation_channels, 1, bias=False)

        self.reconstruct = CSP_MSDWResV2(
            c_rgb + c_edge,
            ouc,
            n=int(num_blocks),
            shortcut=bool(shortcut),
            e=float(expansion),
            partial_ratio=float(partial_ratio),
            reduction=int(reduction),
            gamma_init=float(gamma_init),
        )

        # For every scale: concordance, Edge-only innovation, RGB-only rescue.
        descriptor_channels = 3 * relation_channels * len(kernels)
        hidden_channels = 2 * self.reconstruct.c
        self.relation_inject = nn.Conv2d(descriptor_channels, hidden_channels, 1, bias=False)
        nn.init.zeros_(self.relation_inject.weight)

    def _standardize(self, feature: torch.Tensor) -> torch.Tensor:
        """Remove per-image marginal location and scale before ranking."""
        feature = feature.float()
        mean = feature.mean(dim=(-2, -1), keepdim=True)
        variance = (feature - mean).square().mean(dim=(-2, -1), keepdim=True)
        return (feature - mean) * torch.rsqrt(variance + self.eps)

    def _soft_local_cdf(self, feature: torch.Tensor, kernel: int) -> torch.Tensor:
        """Return differentiable local empirical ranks in [0, 1]."""
        batch, channels, height, width = feature.shape
        padding = kernel // 2
        padded = F.pad(feature, (padding, padding, padding, padding), mode="replicate")
        neighbours = F.unfold(padded, kernel_size=kernel)
        neighbours = neighbours.view(batch, channels, kernel * kernel, height, width)
        center = feature.unsqueeze(2)
        return torch.sigmoid((center - neighbours) / self.temperature).mean(dim=2)

    def _dependence_descriptors(self, rgb: torch.Tensor, edge: torch.Tensor) -> torch.Tensor:
        """Encode shared rank dependence and directional private evidence."""
        rgb_relation = self._standardize(self.rgb_relation(rgb))
        edge_relation = self._standardize(self.edge_relation(edge))
        descriptors = []
        for kernel in self.rank_kernels:
            rgb_rank = self._soft_local_cdf(rgb_relation, kernel)
            edge_rank = self._soft_local_cdf(edge_relation, kernel)
            rgb_centered = 2.0 * rgb_rank - 1.0
            edge_centered = 2.0 * edge_rank - 1.0
            concordance = rgb_centered * edge_centered
            edge_innovation = F.relu(edge_rank - rgb_rank)
            rgb_rescue = F.relu(rgb_rank - edge_rank)
            descriptors.extend((concordance, edge_innovation, rgb_rescue))
        return torch.cat(descriptors, dim=1).to(rgb.dtype)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("MPCFusion expects [RGB_feature, Edge_feature]")
        rgb, edge = x
        if not all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in x):
            raise ValueError("MPCFusion inputs must be 4D torch tensors")
        if rgb.shape != edge.shape:
            raise ValueError(f"MPCFusion requires matching RGB/Edge shapes, got {rgb.shape} and {edge.shape}")
        if (rgb.shape[1], edge.shape[1]) != self.in_channels:
            raise ValueError(
                f"MPCFusion expected channels {self.in_channels}, got {(rgb.shape[1], edge.shape[1])}"
            )

        # Native Concat carrier and native CSP forward, with one optional
        # relation injection into cv1's hidden state.
        carrier = torch.cat((rgb, edge), dim=1)
        relation = self._dependence_descriptors(rgb, edge)
        hidden = self.reconstruct.cv1(carrier) + self.relation_inject(relation)
        states = list(hidden.chunk(2, dim=1))
        states.extend(block(states[-1]) for block in self.reconstruct.m)
        return self.reconstruct.cv2(torch.cat(states, dim=1))
