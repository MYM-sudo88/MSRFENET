"""Isolation-delayed mixing fusion for RGB+Edge feature streams."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from ultralytics.nn.extraction.c3k2_variants import MSDWResUnitV2
from ultralytics.nn.modules.conv import Conv

__all__ = ("IDMFusion",)


class IDMFusion(nn.Module):
    """Keep modality-private channels isolated and mix only an exchange subspace.

    Each modality is first projected with its own normalization statistics. A
    fixed channel partition creates a private subspace and an exchange subspace.
    RGB-private and Edge-private features are processed independently, while
    only the two exchange slices are concatenated and processed jointly. The
    three outputs meet for the first time in the final 1x1 projection.

    No content-dependent gates, similarity measures, feature subtraction,
    frequency transforms, or alignment assumptions are used.

    Args:
        inc: Input channels ``[c_rgb, c_edge]``.
        ouc: Output channels.
        num_blocks: Number of MSDWResV2 units in each of the three paths.
        shortcut: Shortcut setting of the MSDWResV2 units.
        expansion: Per-modality hidden width relative to ``ouc``.
        exchange_ratio: Fraction of each modality hidden state assigned to the
            joint exchange path; the remainder stays modality-private.
        partial_ratio: MSDWResV2 partial multi-scale ratio.
        reduction: MSDWResV2 channel reduction.
        gamma_init: MSDWResV2 internal residual initialization.
    """

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        num_blocks: int = 1,
        shortcut: bool = True,
        expansion: float = 0.5,
        exchange_ratio: float = 0.5,
        partial_ratio: float = 0.5,
        reduction: int = 8,
        gamma_init: float = 0.10,
    ) -> None:
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 2:
            raise ValueError(f"IDMFusion expects channels [RGB, Edge], got {inc}")
        c_rgb, c_edge = (int(c) for c in inc)
        ouc = int(ouc)
        if min(c_rgb, c_edge, ouc, int(num_blocks)) <= 0:
            raise ValueError(f"IDMFusion channels and num_blocks must be positive, got inc={inc}, ouc={ouc}")
        if not 0.0 < expansion <= 1.0:
            raise ValueError(f"expansion must be in (0, 1], got {expansion}")
        if not 0.0 < exchange_ratio < 1.0:
            raise ValueError(f"exchange_ratio must be in (0, 1), got {exchange_ratio}")

        hidden = max(16, int(round(ouc * float(expansion))))
        exchange_channels = int(round(hidden * float(exchange_ratio)))
        exchange_channels = min(max(exchange_channels, 8), hidden - 8)
        private_channels = hidden - exchange_channels

        self.in_channels = (c_rgb, c_edge)
        self.out_channels = ouc
        self.hidden_channels = hidden
        self.private_channels = private_channels
        self.exchange_channels = exchange_channels

        # Independent stems preserve modality-specific normalization statistics.
        self.rgb_stem = Conv(c_rgb, hidden, 1, 1)
        self.edge_stem = Conv(c_edge, hidden, 1, 1)

        def make_path(channels: int) -> nn.Sequential:
            return nn.Sequential(
                *(
                    MSDWResUnitV2(
                        channels,
                        partial_ratio=float(partial_ratio),
                        reduction=int(reduction),
                        gamma_init=float(gamma_init),
                        shortcut=bool(shortcut),
                    )
                    for _ in range(int(num_blocks))
                )
            )

        self.rgb_private_path = make_path(private_channels)
        self.edge_private_path = make_path(private_channels)
        self.exchange_path = make_path(2 * exchange_channels)

        # Width before delayed mixing is always 2*hidden, independent of the
        # private/exchange split, which keeps ablations directly comparable.
        self.delayed_mix = Conv(2 * hidden, ouc, 1, 1)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("IDMFusion expects [RGB_feature, Edge_feature]")
        rgb, edge = x
        if not all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in x):
            raise ValueError("IDMFusion inputs must be 4D torch tensors")
        if rgb.shape[0] != edge.shape[0] or rgb.shape[-2:] != edge.shape[-2:]:
            raise ValueError(f"IDMFusion requires matching batch/spatial shapes, got {rgb.shape} and {edge.shape}")
        if (rgb.shape[1], edge.shape[1]) != self.in_channels:
            raise ValueError(
                f"IDMFusion expected channels {self.in_channels}, got {(rgb.shape[1], edge.shape[1])}"
            )

        rgb_hidden = self.rgb_stem(rgb)
        edge_hidden = self.edge_stem(edge)
        rgb_private, rgb_exchange = torch.split(
            rgb_hidden, (self.private_channels, self.exchange_channels), dim=1
        )
        edge_private, edge_exchange = torch.split(
            edge_hidden, (self.private_channels, self.exchange_channels), dim=1
        )

        rgb_private = self.rgb_private_path(rgb_private)
        edge_private = self.edge_private_path(edge_private)
        exchange = self.exchange_path(torch.cat((rgb_exchange, edge_exchange), dim=1))
        return self.delayed_mix(torch.cat((rgb_private, edge_private, exchange), dim=1))
