"""Dual-path partial-channel cross-coupling fusion for RGB and edge features."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv


class _LightTransform(nn.Module):
    """Pointwise-depthwise-pointwise transform with bounded initial strength."""

    def __init__(self, channels, expansion=0.5, init_scale=0.25):
        super().__init__()
        hidden = max(int(channels * expansion), 16)
        self.body = nn.Sequential(
            Conv(channels, hidden, 1),
            Conv(hidden, hidden, 3, g=hidden),
            Conv(hidden, channels, 1, act=False),
        )
        nn.init.constant_(self.body[-1].bn.weight, init_scale)
        nn.init.zeros_(self.body[-1].bn.bias)

    def forward(self, x):
        return self.body(x)


class _AdditiveCrossCoupling(nn.Module):
    """Bidirectional additive coupling that preserves both stream states."""

    def __init__(self, channels, expansion=0.5):
        super().__init__()
        self.edge_to_rgb = _LightTransform(channels, expansion)
        self.rgb_to_edge = _LightTransform(channels, expansion)

    def forward(self, rgb, edge):
        rgb_next = rgb + self.edge_to_rgb(edge)
        edge_next = edge + self.rgb_to_edge(rgb_next)
        return rgb_next, edge_next


class _LightResidual(nn.Module):
    """Low-cost residual refinement."""

    def __init__(self, channels, expansion=0.5):
        super().__init__()
        self.body = _LightTransform(channels, expansion)

    def forward(self, x):
        return x + self.body(x)


class _ModalReconstruction(nn.Module):
    """Aggregate one modality's states without widening the feature tensor."""

    def __init__(self, preserve_channels, interaction_channels, num_states, expansion=0.5):
        super().__init__()
        channels = preserve_channels + interaction_channels
        # Channel-wise stage weights retain progressive states without the
        # expensive [(K+1) * C] history concatenation used by the first DPCF.
        self.state_logits = nn.Parameter(torch.zeros(num_states, interaction_channels))
        self.reconstruct = _LightTransform(channels, expansion)

    def forward(self, preserve, states):
        weights = torch.softmax(self.state_logits, dim=0).unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
        interaction = (torch.stack(states, dim=0) * weights).sum(dim=0)
        return self.reconstruct(torch.cat((preserve, interaction), dim=1))


class DPCF(nn.Module):
    """Dual-Path Partial-channel Cross-coupling Fusion.

    DPCF replaces modality ``Concat + C3k2`` without competitive attention or
    differential feature subtraction. Each modality is divided into an
    untouched preservation path and an interaction path. Only the interaction
    channels participate in progressive bidirectional additive couplings:

        R_(k+1) = R_k + F_k(E_k)
        E_(k+1) = E_k + G_k(R_(k+1))

    The coupling is reversible before reconstruction. Progressive states are
    aggregated with channel-wise stage weights, so history width does not grow
    with the number of blocks. All spatial transforms are bottleneck depthwise
    separable convolutions. RGB remains an explicit output anchor.

    Args:
        inc (Sequence[int]): RGB and edge input channels.
        ouc (int): Output channels.
        num_blocks (int): Number of progressive cross-coupling blocks.
        partial_ratio (float): Fraction of channels used for interaction.
        expansion (float): Hidden ratio of dense reconstruction blocks.
        edge_gain (float): Base contribution of the reconstructed edge state.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        num_blocks=2,
        partial_ratio=0.5,
        expansion=0.5,
        edge_gain=0.5,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"DPCF expects two input channel values, got {inc}.")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}.")
        if not 0.0 < partial_ratio < 1.0:
            raise ValueError(f"partial_ratio must be in (0, 1), got {partial_ratio}.")
        if expansion <= 0:
            raise ValueError(f"expansion must be positive, got {expansion}.")
        if edge_gain <= 0:
            raise ValueError(f"edge_gain must be positive, got {edge_gain}.")

        c_rgb, c_edge = inc
        ouc = ouc or c_rgb
        interaction_channels = int(round(ouc * partial_ratio))
        interaction_channels = min(max(interaction_channels, 1), ouc - 1)
        preserve_channels = ouc - interaction_channels

        self.rgb_align = nn.Identity() if c_rgb == ouc else Conv(c_rgb, ouc, 1)
        self.edge_align = nn.Identity() if c_edge == ouc else Conv(c_edge, ouc, 1)
        self.preserve_channels = preserve_channels
        self.interaction_channels = interaction_channels

        self.couplings = nn.ModuleList(
            _AdditiveCrossCoupling(interaction_channels, expansion) for _ in range(num_blocks)
        )

        num_states = num_blocks + 1
        self.rgb_reconstruct = _ModalReconstruction(
            preserve_channels, interaction_channels, num_states, expansion
        )
        self.edge_reconstruct = _ModalReconstruction(
            preserve_channels, interaction_channels, num_states, expansion
        )

        self.edge_gain_base = float(edge_gain)
        self.edge_gain_param = nn.Parameter(torch.zeros(1))
        self.output_reconstruct = _LightResidual(ouc, expansion)
        self.output_norm = nn.BatchNorm2d(ouc)
        self.output_act = nn.SiLU(inplace=True)

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("DPCF expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)
        rgb_anchor = rgb

        rgb_keep, rgb_interact = torch.split(
            rgb, (self.preserve_channels, self.interaction_channels), dim=1
        )
        edge_keep, edge_interact = torch.split(
            edge, (self.preserve_channels, self.interaction_channels), dim=1
        )

        rgb_states = [rgb_interact]
        edge_states = [edge_interact]
        for coupling in self.couplings:
            rgb_interact, edge_interact = coupling(rgb_interact, edge_interact)
            rgb_states.append(rgb_interact)
            edge_states.append(edge_interact)

        rgb_delta = self.rgb_reconstruct(rgb_keep, rgb_states)
        edge_delta = self.edge_reconstruct(edge_keep, edge_states)

        # Bounded scale remains in [0.5, 1.5] times the configured base.
        edge_gain = self.edge_gain_base * (0.5 + torch.sigmoid(self.edge_gain_param))
        fused = rgb_anchor + rgb_delta + edge_gain * edge_delta
        fused = self.output_reconstruct(fused)
        return self.output_act(self.output_norm(fused))
