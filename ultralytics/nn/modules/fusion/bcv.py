"""Boundary consensus voting for Edge-guided tiny-object center evidence."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv

__all__ = ("BCV",)


class BCV(nn.Module):
    """Convert opposite Edge boundary pairs into compact P3 center evidence.

    For each radius and direction, BCV samples two locations symmetric around
    every P2 position and multiplies their bounded descriptors. Closed or
    approximately symmetric tiny-object contours therefore vote near their
    center, while isolated clutter edges receive little support. The votes are
    fused and max-pooled to P3 before being appended to the unchanged semantic
    carrier immediately before Detect.

    Args:
        c1: Edge-P2 input channels.
        c2: Output center-vote channels at P3 resolution.
        radii: Positive P2-grid voting radii.
        hidden_channels: Width of the bounded Edge descriptor.
        detach_edge: Read Edge features without changing their DSE backbone.
    """

    _DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))

    def __init__(
        self,
        c1: int,
        c2: int,
        radii: Sequence[int] = (1, 2, 3),
        hidden_channels: int = 16,
        detach_edge: bool = True,
    ) -> None:
        super().__init__()
        c1, c2, hidden_channels = int(c1), int(c2), int(hidden_channels)
        if min(c1, c2, hidden_channels) <= 0:
            raise ValueError(
                f"BCV channels must be positive, got c1={c1}, c2={c2}, hidden={hidden_channels}"
            )
        if not isinstance(radii, (list, tuple)) or not radii:
            raise ValueError(f"BCV radii must be a non-empty list or tuple, got {radii}")
        radii = tuple(sorted({int(radius) for radius in radii}))
        if any(radius <= 0 for radius in radii):
            raise ValueError(f"BCV radii must be positive integers, got {radii}")

        self.in_channels = c1
        self.out_channels = c2
        self.hidden_channels = hidden_channels
        self.radii = radii
        self.detach_edge = bool(detach_edge)
        self.downsample_factor = 2
        self.max_radius = max(radii)
        self.num_votes = len(radii) * len(self._DIRECTIONS)

        self.edge_projection = Conv(c1, hidden_channels, 1, 1)
        self.vote_fusion = Conv(hidden_channels * self.num_votes, c2, 1, 1)
        self.refine = Conv(c2, c2, 3, 1)
        self.downsample = nn.MaxPool2d(kernel_size=2, stride=2)

    def _shift(self, x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
        """Sample ``x[p + (dy, dx)]`` without circular border wrapping."""
        pad = self.max_radius
        height, width = x.shape[-2:]
        padded = F.pad(x, (pad, pad, pad, pad), mode="constant", value=0.0)
        y0, x0 = pad + int(dy), pad + int(dx)
        return padded[:, :, y0 : y0 + height, x0 : x0 + width]

    def forward(self, edge: torch.Tensor) -> torch.Tensor:
        if not isinstance(edge, torch.Tensor) or edge.ndim != 4:
            raise ValueError("BCV expects one 4D Edge-P2 tensor")
        if edge.shape[1] != self.in_channels:
            raise ValueError(f"BCV expected {self.in_channels} channels, got {edge.shape[1]}")
        if edge.shape[-2] % 2 or edge.shape[-1] % 2:
            raise ValueError(f"BCV requires even P2 spatial dimensions, got {edge.shape[-2:]}")

        edge_source = edge.detach() if self.detach_edge else edge
        descriptor = torch.tanh(self.edge_projection(edge_source))

        votes = []
        for radius in self.radii:
            for dy, dx in self._DIRECTIONS:
                positive = self._shift(descriptor, radius * dy, radius * dx)
                negative = self._shift(descriptor, -radius * dy, -radius * dx)
                # Only same-sign bilateral evidence forms a center vote.
                votes.append(F.relu(positive * negative))

        consensus = self.vote_fusion(torch.cat(votes, dim=1))
        return self.refine(self.downsample(consensus))
