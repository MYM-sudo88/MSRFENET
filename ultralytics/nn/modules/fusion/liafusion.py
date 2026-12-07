"""Lossless interaction augmentation fusion for RGB+Edge detection."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ("LIAFusion",)


class LIAFusion(nn.Module):
    """Preserve raw inputs and append compact cross-modal relation maps.

    The first output channels are exactly ``[semantic, RGB, Edge]``. Separate
    linear embeddings map RGB and Edge to a small set of relation vectors at
    every location. Their cosine agreement and normalized absolute difference
    are appended as explicit second-order observations. No gate, residual, or
    suppression is applied to any original feature.

    Args:
        inc: Input channels ``[c_semantic, c_rgb, c_edge]``.
        relation_groups: Number of agreement and discrepancy output maps.
        embedding_dim: Latent vector dimension used by each relation group.
        eps: Numerical stability constant used by vector normalization.
    """

    def __init__(
        self,
        inc: Sequence[int],
        relation_groups: int = 8,
        embedding_dim: int = 4,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 3:
            raise ValueError(f"LIAFusion expects channels [semantic, RGB, Edge], got {inc}")
        if any(int(channels) <= 0 for channels in inc):
            raise ValueError(f"LIAFusion channel values must be positive, got {inc}")
        if relation_groups <= 0:
            raise ValueError(f"relation_groups must be positive, got {relation_groups}")
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        self.input_channels = tuple(int(channels) for channels in inc)
        self.relation_groups = int(relation_groups)
        self.embedding_dim = int(embedding_dim)
        self.relation_channels = 2 * self.relation_groups
        self.eps = float(eps)

        latent_channels = self.relation_groups * self.embedding_dim
        self.rgb_embedding = nn.Conv2d(self.input_channels[1], latent_channels, 1, bias=False)
        self.edge_embedding = nn.Conv2d(self.input_channels[2], latent_channels, 1, bias=False)

    def _relation_vectors(self, feature: torch.Tensor, embedding: nn.Conv2d) -> torch.Tensor:
        """Project a feature into unit relation vectors at every location."""
        batch, _, height, width = feature.shape
        vectors = embedding(feature).float()
        vectors = vectors.view(batch, self.relation_groups, self.embedding_dim, height, width)
        return F.normalize(vectors, p=2.0, dim=2, eps=self.eps)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 3:
            raise ValueError("LIAFusion expects [semantic_P3, RGB_P3, Edge_P3]")
        semantic, rgb, edge = x
        if any(not isinstance(feature, torch.Tensor) for feature in x):
            raise ValueError("LIAFusion inputs must be torch tensors")
        if any(feature.ndim != 4 for feature in x):
            raise ValueError(f"LIAFusion expects 4D inputs, got {[feature.shape for feature in x]}")
        if any(feature.shape[0] != semantic.shape[0] for feature in (rgb, edge)):
            raise ValueError(f"LIAFusion batch sizes must match, got {[feature.shape for feature in x]}")

        target_size = semantic.shape[-2:]
        if rgb.shape[-2:] != target_size:
            rgb = F.interpolate(rgb, size=target_size, mode="bilinear", align_corners=False)
        if edge.shape[-2:] != target_size:
            edge = F.interpolate(edge, size=target_size, mode="bilinear", align_corners=False)

        expected = self.input_channels
        actual = (semantic.shape[1], rgb.shape[1], edge.shape[1])
        if actual != expected:
            raise ValueError(f"LIAFusion channel mismatch: expected {expected}, got {actual}")

        rgb_vectors = self._relation_vectors(rgb, self.rgb_embedding)
        edge_vectors = self._relation_vectors(edge, self.edge_embedding)

        # Cosine agreement is bounded in [-1, 1]. The L1 distance between unit
        # vectors is divided by two, keeping the discrepancy maps compact while
        # retaining information that a linear Concat projection cannot express.
        agreement = (rgb_vectors * edge_vectors).sum(dim=2)
        discrepancy = 0.5 * (rgb_vectors - edge_vectors).abs().mean(dim=2)
        relations = torch.cat((agreement, discrepancy), dim=1).to(rgb.dtype)

        return torch.cat((semantic, rgb, edge, relations), dim=1)
