"""Boundary-to-Region Topology Fusion (BRTFusion).

BRTFusion is a strict, identity-initialized replacement for a three-input
Concat. It does not add another frequency or multi-scale convolution path.
Instead, RGB semantics and Edge continuity define a dynamic four-neighbour
graph, on which thin boundary seeds are propagated into locally consistent
region support. The resulting topology descriptor applies a bounded affine
correction to the semantic carrier before the original inputs are concatenated.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv

__all__ = ("BRTFusion",)


class BRTFusion(nn.Module):
    """Replace ``Concat([semantic_P3, RGB_P3, Edge_P3])`` with topology fusion.

    The output channel count is exactly ``sum(inc)`` and the output is exactly
    ``torch.cat(x, 1)`` at initialization. This preserves the downstream
    MSDWRes carrier and makes BRTFusion suitable for a controlled ablation.
    """

    is_brt_fusion = True

    def __init__(
        self,
        inc: Sequence[int],
        hidden_ratio: float = 0.25,
        propagation_steps: int = 2,
        max_gain: float = 0.10,
        eps: float = 1e-6,
    ):
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 3:
            raise ValueError(f"BRTFusion expects three input channel counts, got {inc}")
        c_semantic, c_rgb, c_edge = (int(c) for c in inc)
        if min(c_semantic, c_rgb, c_edge) <= 0:
            raise ValueError(f"BRTFusion input channels must be positive, got {inc}")
        if not 0.0 < hidden_ratio <= 1.0:
            raise ValueError(f"hidden_ratio must be in (0, 1], got {hidden_ratio}")
        propagation_steps = int(propagation_steps)
        if not 1 <= propagation_steps <= 4:
            raise ValueError(f"propagation_steps must be in [1, 4], got {propagation_steps}")
        if max_gain <= 0.0 or eps <= 0.0:
            raise ValueError(f"max_gain and eps must be positive, got {max_gain}, {eps}")

        hidden = max(16, int(round(min(inc) * hidden_ratio)))
        self.out_channels = c_semantic + c_rgb + c_edge
        self.propagation_steps = propagation_steps
        self.max_gain = float(max_gain)
        self.eps = float(eps)

        # Only 1x1 projections are used; spatial interaction is performed by
        # explicit graph propagation rather than another convolutional scale.
        self.semantic_encoder = Conv(c_semantic, hidden, 1, 1)
        self.rgb_encoder = Conv(c_rgb, hidden, 1, 1)
        self.edge_encoder = Conv(c_edge, hidden, 1, 1)
        self.context_norm = nn.GroupNorm(1, hidden)
        self.edge_norm = nn.GroupNorm(1, hidden)

        self.seed = nn.Sequential(
            Conv(hidden, hidden, 1, 1),
            nn.Conv2d(hidden, hidden, 1, bias=True),
        )

        # A shared directional head evaluates semantic compatibility, Edge
        # continuity and their neighbour differences for each graph edge.
        self.affinity = nn.Sequential(
            Conv(6 * hidden, hidden, 1, 1),
            nn.Conv2d(hidden, 1, 1, bias=True),
        )
        nn.init.constant_(self.affinity[-1].bias, 1.0)

        # Bidirectional return consistency plus propagated region support form
        # the topology descriptor. No boundary labels or auxiliary loss exist.
        self.topology = nn.Sequential(
            Conv(4 * hidden + 1, hidden, 1, 1),
            Conv(hidden, hidden, 1, 1),
        )
        self.affine = nn.Conv2d(hidden, 2 * c_semantic, 1, bias=True)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    @staticmethod
    def _shift(x: torch.Tensor, direction: str) -> torch.Tensor:
        """Return a non-wrapping four-neighbour shift."""
        height, width = x.shape[-2:]
        if direction == "left":
            return F.pad(x, (1, 0, 0, 0))[..., :width]
        if direction == "right":
            return F.pad(x, (0, 1, 0, 0))[..., 1 : width + 1]
        if direction == "up":
            return F.pad(x, (0, 0, 1, 0))[..., :height, :]
        if direction == "down":
            return F.pad(x, (0, 0, 0, 1))[..., 1 : height + 1, :]
        raise ValueError(f"Unsupported direction {direction!r}")

    def _directional_affinity(
        self,
        context: torch.Tensor,
        edge: torch.Tensor,
        direction: str,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        neighbour_context = self._shift(context, direction)
        neighbour_edge = self._shift(edge, direction)
        cue = torch.cat(
            (
                context,
                neighbour_context,
                edge,
                neighbour_edge,
                (context - neighbour_context).abs(),
                edge * neighbour_edge,
            ),
            1,
        )
        return self.affinity(cue).sigmoid() * valid

    def _propagate(
        self,
        seed: torch.Tensor,
        affinities: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        region = seed
        for _ in range(self.propagation_steps):
            numerator = seed
            denominator = torch.ones_like(seed[:, :1])
            for direction, affinity in affinities.items():
                numerator = numerator + affinity * self._shift(region, direction)
                denominator = denominator + affinity
            region = numerator / denominator
        return region

    def _return_consistency(self, affinities: dict[str, torch.Tensor]) -> torch.Tensor:
        left = affinities["left"] * self._shift(affinities["right"], "left")
        right = affinities["right"] * self._shift(affinities["left"], "right")
        up = affinities["up"] * self._shift(affinities["down"], "up")
        down = affinities["down"] * self._shift(affinities["up"], "down")
        return 0.25 * (left + right + up + down)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 3:
            raise ValueError("BRTFusion expects [semantic_p3, rgb_p3, edge_p3]")
        semantic, rgb, edge = x
        if any(not isinstance(t, torch.Tensor) or t.ndim != 4 for t in x):
            raise ValueError(f"BRTFusion expects three BCHW tensors, got {[getattr(t, 'shape', None) for t in x]}")
        if not (semantic.shape[0] == rgb.shape[0] == edge.shape[0]):
            raise ValueError(f"BRTFusion batch sizes must match, got {[t.shape for t in x]}")

        size = semantic.shape[-2:]
        if rgb.shape[-2:] != size:
            rgb = F.interpolate(rgb, size=size, mode="bilinear", align_corners=False)
        if edge.shape[-2:] != size:
            edge = F.interpolate(edge, size=size, mode="bilinear", align_corners=False)

        context = self.context_norm(self.semantic_encoder(semantic) + self.rgb_encoder(rgb))
        edge_feature = self.edge_norm(self.edge_encoder(edge))
        boundary_seed = self.seed(edge_feature).sigmoid()

        valid_source = torch.ones_like(boundary_seed[:, :1])
        affinities = {
            direction: self._directional_affinity(
                context,
                edge_feature,
                direction,
                self._shift(valid_source, direction),
            )
            for direction in ("left", "right", "up", "down")
        }
        region = self._propagate(boundary_seed, affinities)
        return_consistency = self._return_consistency(affinities)
        topology = self.topology(
            torch.cat(
                (
                    boundary_seed,
                    region,
                    boundary_seed * region,
                    (boundary_seed - region).abs(),
                    return_consistency,
                ),
                1,
            )
        )

        scale, shift = self.affine(topology).chunk(2, 1)
        semantic_rms = (
            semantic.detach().float().square().mean((-2, -1), keepdim=True).add(self.eps).sqrt().to(semantic.dtype)
        )
        semantic_out = semantic * (1.0 + self.max_gain * scale.tanh())
        semantic_out = semantic_out + self.max_gain * shift.tanh() * semantic_rms
        return torch.cat((semantic_out, rgb, edge), 1)
