"""Modality-preserving cross-stage partial fusion for RGB and edge features."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv


class _JointInteractionBlock(nn.Module):
    """Learn residual corrections jointly without assuming channel correspondence."""

    def __init__(self, channels, expansion=0.5):
        super().__init__()
        joint_channels = 2 * channels
        hidden = max(int(joint_channels * expansion), 16)
        self.body = nn.Sequential(
            Conv(joint_channels, hidden, 1),
            Conv(hidden, hidden, 3),
            Conv(hidden, joint_channels, 1, act=False),
        )
        # Keep both streams directly visible at initialization while allowing
        # the joint branch to start learning immediately.
        nn.init.constant_(self.body[-1].bn.weight, 0.5)
        nn.init.zeros_(self.body[-1].bn.bias)

    def forward(self, rgb, edge):
        rgb_delta, edge_delta = self.body(torch.cat((rgb, edge), dim=1)).chunk(2, dim=1)
        return rgb + rgb_delta, edge + edge_delta


class _OutputResidual(nn.Module):
    """Full-convolution residual reconstruction after cross-stage aggregation."""

    def __init__(self, channels, expansion=0.5):
        super().__init__()
        hidden = max(int(channels * expansion), 16)
        self.body = nn.Sequential(
            Conv(channels, hidden, 1),
            Conv(hidden, hidden, 3),
            Conv(hidden, channels, 1, act=False),
        )

    def forward(self, x):
        return x + self.body(x)


class MCSPFusion(nn.Module):
    """Modality-preserving Cross-Stage Partial fusion.

    The module is a two-input, one-output replacement for ``Concat + C3k2``.
    Each aligned modality is divided into a preservation path and an interaction
    path. Preservation channels bypass all cross-modal operations. Interaction
    channels are updated by full-convolution joint residual blocks, and every
    intermediate RGB/edge state is retained for CSP-style dense aggregation.
    Compression to the requested output width occurs only after aggregation.

    Unlike gate- or difference-based fusion, MCSPFusion never performs modality
    competition and never deletes one stream before joint feature extraction.

    Args:
        inc (Sequence[int]): RGB and edge input channels.
        ouc (int): Output channels.
        num_blocks (int): Number of joint interaction blocks.
        interaction_ratio (float): Per-modality channel fraction used for interaction.
        expansion (float): Hidden ratio in interaction and output residual blocks.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        num_blocks=1,
        interaction_ratio=0.5,
        expansion=0.5,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"MCSPFusion expects two input channel values, got {inc}.")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}.")
        if not 0.0 < interaction_ratio < 1.0:
            raise ValueError(f"interaction_ratio must be in (0, 1), got {interaction_ratio}.")
        if expansion <= 0:
            raise ValueError(f"expansion must be positive, got {expansion}.")

        c_rgb, c_edge = inc
        ouc = int(ouc or c_rgb)
        if ouc < 2:
            raise ValueError(f"ouc must be at least 2, got {ouc}.")

        interaction_channels = int(round(ouc * interaction_ratio))
        interaction_channels = min(max(interaction_channels, 1), ouc - 1)
        preserve_channels = ouc - interaction_channels

        self.rgb_align = nn.Identity() if c_rgb == ouc else Conv(c_rgb, ouc, 1)
        self.edge_align = nn.Identity() if c_edge == ouc else Conv(c_edge, ouc, 1)
        self.preserve_channels = preserve_channels
        self.interaction_channels = interaction_channels

        self.interactions = nn.ModuleList(
            _JointInteractionBlock(interaction_channels, expansion) for _ in range(num_blocks)
        )

        # Two preservation paths plus the initial and every updated state from
        # both modalities. This is the cross-modal counterpart of CSP/C2f dense
        # aggregation and provides direct gradients to all stages.
        aggregate_channels = 2 * preserve_channels + 2 * (num_blocks + 1) * interaction_channels
        self.merge = Conv(aggregate_channels, ouc, 1)
        self.refine = _OutputResidual(ouc, expansion)

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("MCSPFusion expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)
        rgb_keep, rgb_interact = torch.split(
            rgb, (self.preserve_channels, self.interaction_channels), dim=1
        )
        edge_keep, edge_interact = torch.split(
            edge, (self.preserve_channels, self.interaction_channels), dim=1
        )

        states = [rgb_keep, edge_keep, rgb_interact, edge_interact]
        for block in self.interactions:
            rgb_interact, edge_interact = block(rgb_interact, edge_interact)
            states.extend((rgb_interact, edge_interact))

        return self.refine(self.merge(torch.cat(states, dim=1)))


__all__ = ("MCSPFusion",)
