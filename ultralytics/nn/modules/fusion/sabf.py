"""Shared-basis asymmetric RGB+Edge encoder."""

from __future__ import annotations

from copy import deepcopy
from typing import Sequence

import torch
import torch.nn as nn

from ultralytics.nn.extraction.c3k2_variants import CSP_MSDWRes
from ultralytics.nn.modules.conv import Conv

__all__ = ("SABFEncoder",)


def _tie_convolution_parameters(rgb_module: nn.Module, edge_module: nn.Module) -> int:
    """Tie matching convolution parameters while leaving normalization independent."""
    rgb_convs = {name: module for name, module in rgb_module.named_modules() if isinstance(module, nn.Conv2d)}
    edge_convs = {name: module for name, module in edge_module.named_modules() if isinstance(module, nn.Conv2d)}
    if rgb_convs.keys() != edge_convs.keys():
        raise RuntimeError("SABF branch structures differ; convolution parameters cannot be tied safely")

    tied = 0
    for name, rgb_conv in rgb_convs.items():
        edge_conv = edge_convs[name]
        if rgb_conv.weight.shape != edge_conv.weight.shape:
            raise RuntimeError(
                f"SABF convolution shape mismatch at {name}: {rgb_conv.weight.shape} vs {edge_conv.weight.shape}"
            )
        edge_conv.weight = rgb_conv.weight
        if rgb_conv.bias is not None:
            edge_conv.bias = rgb_conv.bias
        tied += 1
    return tied


class _SharedBasisPair(nn.Module):
    """Run two modality branches with tied convolutions and independent state."""

    def __init__(self, rgb_module: nn.Module) -> None:
        super().__init__()
        edge_module = deepcopy(rgb_module)
        self.rgb = rgb_module
        self.edge = edge_module
        self.tied_convolutions = _tie_convolution_parameters(self.rgb, self.edge)

    def forward(self, rgb: torch.Tensor, edge: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.rgb(rgb), self.edge(edge)


class SABFEncoder(nn.Module):
    """Encode RGB and Edge to P3 in a shared convolutional feature basis.

    Every RGB convolution parameter is reused by the Edge branch. BatchNorm
    modules, running statistics, residual scales, and other modality-dependent
    state remain separate. Consequently, corresponding output channels share a
    filter basis without forcing RGB and Edge to have the same distribution.

    The module consumes a channel-concatenated ``FUSED`` tensor and returns
    ``[rgb_p3, edge_p3]`` for selection by standard ``Index`` layers.

    Args:
        in_channels: Total FUSED input channels. RGB and Edge widths must match.
        stem1: Output channels of the stride-2 first stem convolution.
        stem2: Output channels of the stride-4 second stem convolution.
        p2_channels: Output channels of the stride-4 MSDWRes stage and P3 downsample.
        p3_channels: Output channels of the stride-8 MSDWRes stage.
        p2_blocks: Number of MSDWRes blocks in the P2 stage.
        p3_blocks: Number of MSDWRes blocks in the P3 stage.
        expansion: CSP hidden-channel expansion used by both MSDWRes stages.
    """

    def __init__(
        self,
        in_channels: int,
        stem1: int,
        stem2: int,
        p2_channels: int,
        p3_channels: int,
        p2_blocks: int = 1,
        p3_blocks: int = 1,
        expansion: float = 0.25,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or in_channels % 2:
            raise ValueError(f"SABFEncoder requires equal RGB/Edge widths in an even FUSED input, got {in_channels}")
        if min(stem1, stem2, p2_channels, p3_channels) <= 0:
            raise ValueError("SABFEncoder output channel values must be positive")
        if p2_blocks <= 0 or p3_blocks <= 0:
            raise ValueError("SABFEncoder stage repeat counts must be positive")
        if not 0.0 < expansion <= 1.0:
            raise ValueError(f"SABFEncoder expansion must be in (0, 1], got {expansion}")

        self.input_channels = int(in_channels)
        self.modality_channels = self.input_channels // 2
        self.output_channels = int(p3_channels)

        self.stem1 = _SharedBasisPair(Conv(self.modality_channels, stem1, 3, 2))
        self.stem2 = _SharedBasisPair(Conv(stem1, stem2, 3, 2))
        self.p2 = _SharedBasisPair(
            CSP_MSDWRes(stem2, p2_channels, n=p2_blocks, c3k=False, e=expansion)
        )
        self.p3_down = _SharedBasisPair(Conv(p2_channels, p2_channels, 3, 2))
        self.p3 = _SharedBasisPair(
            CSP_MSDWRes(p2_channels, p3_channels, n=p3_blocks, c3k=False, e=expansion)
        )

        self.tied_convolutions = sum(
            pair.tied_convolutions for pair in (self.stem1, self.stem2, self.p2, self.p3_down, self.p3)
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        if not isinstance(x, torch.Tensor) or x.ndim != 4:
            raise ValueError(f"SABFEncoder expects a 4D FUSED tensor, got {type(x).__name__}")
        if x.shape[1] != self.input_channels:
            raise ValueError(f"SABFEncoder expected {self.input_channels} input channels, got {x.shape[1]}")

        rgb, edge = x.split(self.modality_channels, dim=1)
        rgb, edge = self.stem1(rgb, edge)
        rgb, edge = self.stem2(rgb, edge)
        rgb, edge = self.p2(rgb, edge)
        rgb, edge = self.p3_down(rgb, edge)
        rgb, edge = self.p3(rgb, edge)
        return [rgb, edge]
