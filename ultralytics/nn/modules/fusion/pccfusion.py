"""Prototype-based clutter cancellation fusion for RGB+Edge detection."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ("PCCFusion",)


class PCCFusion(nn.Module):
    """Remove sample-specific background components from Edge before Concat.

    PCCFusion is deliberately asymmetric. The semantic and RGB carriers pass
    through unchanged, while a robust low-semantic-response mask estimates a
    per-image background prototype in the Edge feature. Only the projection of
    Edge onto that prototype is attenuated. Unlike conventional attention or
    residual fusion, this block cannot amplify Edge or write an Edge residual
    into the semantic carrier.

    The output channel order matches ``torch.cat((semantic, rgb, edge), 1)`` so
    it can replace a three-input Concat without changing the downstream neck.

    Args:
        inc: Input channels ``[c_semantic, c_rgb, c_edge]``.
        groups: Number of independent channel groups used for Edge prototypes.
        max_rejection: Upper bound of the learnable clutter rejection strength.
        rejection_init: Initial rejection strength in ``(0, max_rejection)``.
        temperature: Temperature of the robust background-membership mask.
        eps: Numerical stability constant.
    """

    def __init__(
        self,
        inc: Sequence[int],
        groups: int = 8,
        max_rejection: float = 0.50,
        rejection_init: float = 0.05,
        temperature: float = 0.75,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 3:
            raise ValueError(f"PCCFusion expects channels [semantic, RGB, Edge], got {inc}")
        if any(int(channels) <= 0 for channels in inc):
            raise ValueError(f"PCCFusion channel values must be positive, got {inc}")
        if groups <= 0:
            raise ValueError(f"groups must be positive, got {groups}")
        if max_rejection <= 0.0 or max_rejection > 1.0:
            raise ValueError(f"max_rejection must be in (0, 1], got {max_rejection}")
        if not 0.0 < rejection_init < max_rejection:
            raise ValueError(
                f"rejection_init must be in (0, max_rejection), got {rejection_init} vs {max_rejection}"
            )
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        self.input_channels = tuple(int(channels) for channels in inc)
        self.groups = math.gcd(int(groups), self.input_channels[2])
        self.channels_per_group = self.input_channels[2] // self.groups
        self.max_rejection = float(max_rejection)
        self.temperature = float(temperature)
        self.eps = float(eps)

        ratio = float(rejection_init) / self.max_rejection
        logit = math.log(ratio / (1.0 - ratio))
        self.rejection_logits = nn.Parameter(torch.full((self.groups,), logit, dtype=torch.float32))

    @property
    def rejection_strength(self) -> torch.Tensor:
        """Return bounded, group-wise clutter rejection strengths."""
        return self.max_rejection * self.rejection_logits.sigmoid()

    def _background_statistics(self, semantic: torch.Tensor, edge: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Estimate a robust background mask and grouped Edge prototypes.

        Statistics are intentionally detached. They describe the current sample
        but must not become a shortcut that trains the semantic carrier to open
        or close the fusion path.
        """
        with torch.no_grad():
            semantic_float = semantic.detach().float()
            edge_float = edge.detach().float()

            # Per-location semantic energy is normalized with median/MAD, which
            # is insensitive to dataset-specific feature magnitude. Small UAVs
            # occupy few locations, so low-energy positions provide a robust
            # estimate of the dominant background.
            activity = semantic_float.square().mean(dim=1, keepdim=True).add(self.eps).sqrt()
            flat_activity = activity.flatten(2)
            median = flat_activity.median(dim=2, keepdim=True).values.unsqueeze(-1)
            deviation = (activity - median).abs()
            mad = deviation.flatten(2).median(dim=2, keepdim=True).values.unsqueeze(-1)
            robust_score = (activity - median) / (1.4826 * mad + self.eps)
            background_mask = torch.sigmoid(-robust_score / self.temperature)

            batch, _, height, width = edge_float.shape
            edge_groups = edge_float.view(batch, self.groups, self.channels_per_group, height, width)
            mask = background_mask.unsqueeze(1)
            denominator = mask.sum(dim=(-2, -1), keepdim=True).clamp_min(self.eps)
            prototype = (edge_groups * mask).sum(dim=(-2, -1), keepdim=True) / denominator
            prototype = prototype / prototype.square().sum(dim=2, keepdim=True).add(self.eps).sqrt()

        return background_mask, prototype

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 3:
            raise ValueError("PCCFusion expects [semantic_P3, RGB_P3, Edge_P3]")
        semantic, rgb, edge = x
        if any(not isinstance(feature, torch.Tensor) for feature in x):
            raise ValueError("PCCFusion inputs must be torch tensors")
        if any(feature.ndim != 4 for feature in x):
            raise ValueError(f"PCCFusion expects 4D inputs, got {[feature.shape for feature in x]}")
        if any(feature.shape[0] != semantic.shape[0] for feature in (rgb, edge)):
            raise ValueError(f"PCCFusion batch sizes must match, got {[feature.shape for feature in x]}")

        target_size = semantic.shape[-2:]
        if rgb.shape[-2:] != target_size:
            rgb = F.interpolate(rgb, size=target_size, mode="bilinear", align_corners=False)
        if edge.shape[-2:] != target_size:
            edge = F.interpolate(edge, size=target_size, mode="bilinear", align_corners=False)

        expected = self.input_channels
        actual = (semantic.shape[1], rgb.shape[1], edge.shape[1])
        if actual != expected:
            raise ValueError(f"PCCFusion channel mismatch: expected {expected}, got {actual}")

        background_mask, prototype = self._background_statistics(semantic, edge)
        batch, _, height, width = edge.shape
        edge_groups = edge.float().view(batch, self.groups, self.channels_per_group, height, width)

        # Orthogonal projection onto the detached background direction. Because
        # the prototype is unit-normalized, the removed component cannot have
        # greater energy than the original Edge group.
        coefficient = (edge_groups * prototype).sum(dim=2, keepdim=True)
        clutter = coefficient * prototype
        strength = self.rejection_strength.view(1, self.groups, 1, 1, 1)
        clean_groups = edge_groups - strength * background_mask.unsqueeze(1) * clutter
        clean_edge = clean_groups.reshape_as(edge).to(edge.dtype)

        return torch.cat((semantic, rgb, clean_edge), dim=1)
