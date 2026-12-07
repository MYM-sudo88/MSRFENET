"""Edge-topology conditional feature transport fusion."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv


_NEIGHBOR_OFFSETS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),             (0, 1),
    (1, -1),  (1, 0),   (1, 1),
)


class _EdgeTopologyRouter(nn.Module):
    """Predict normalized eight-neighbor transport weights from edge features."""

    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.encoder = nn.Sequential(
            Conv(in_channels, hidden_channels, 1),
            Conv(hidden_channels, hidden_channels, 3, g=hidden_channels),
            Conv(hidden_channels, hidden_channels, 3, g=hidden_channels, d=2),
        )
        self.direction_logits = nn.Conv2d(hidden_channels, 8, 1, bias=True)
        # Uniform topology is a neutral starting point; detection gradients
        # subsequently specialize the eight directions using edge structure.
        nn.init.zeros_(self.direction_logits.weight)
        nn.init.zeros_(self.direction_logits.bias)

    def forward(self, edge):
        return torch.softmax(self.direction_logits(self.encoder(edge)), dim=1)


class _TopologyTransportBlock(nn.Module):
    """Edge-conditioned anisotropic transport on partial RGB channels."""

    def __init__(self, channels, expansion=0.5, max_gain=0.25, gain_init=0.10):
        super().__init__()
        if max_gain <= 0:
            raise ValueError(f"max_gain must be positive, got {max_gain}.")
        if not 0.0 <= gain_init < max_gain:
            raise ValueError(f"gain_init must be in [0, max_gain), got {gain_init}.")

        hidden = max(int(channels * expansion), 16)
        self.channel_project = nn.Sequential(
            Conv(channels, hidden, 1),
            Conv(hidden, channels, 1, act=False),
        )
        nn.init.constant_(self.channel_project[-1].bn.weight, 0.5)
        nn.init.zeros_(self.channel_project[-1].bn.bias)

        ratio = float(gain_init) / float(max_gain)
        self.gain_param = nn.Parameter(torch.tensor(math.atanh(ratio), dtype=torch.float32))
        self.max_gain = float(max_gain)

    @staticmethod
    def _transport_message(x, topology):
        """Aggregate directional spatial differences without materializing unfold tensors."""
        _, _, h, w = x.shape
        padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
        message = torch.zeros_like(x)
        for index, (dy, dx) in enumerate(_NEIGHBOR_OFFSETS):
            neighbor = padded[:, :, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            message = message + topology[:, index:index + 1] * (neighbor - x)
        return message

    def forward(self, x, topology):
        message = self._transport_message(x, topology)
        gain = self.max_gain * torch.tanh(self.gain_param)
        return x + gain * self.channel_project(message)


class _ResidualReconstruction(nn.Module):
    """Recover spatial-channel capacity after topology-guided CSP aggregation."""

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


class ETCFusion(nn.Module):
    """Edge-Topology Conditional Fusion.

    ETCFusion treats edge features as a local topology rather than a second
    semantic tensor. The edge stream predicts eight-neighbor direction weights.
    Only a configurable fraction of RGB channels undergo anisotropic transport:

        M(p) = sum_q A_edge(p, q) * (R(q) - R(p))
        R_(k+1) = R_k + gamma_k * P_k(M)

    Untouched RGB channels and every transported state are aggregated in a
    CSP-style reconstruction. No cross-modal concatenation, feature difference,
    modality competition, or C3k2 baseline path is used.

    Args:
        inc (Sequence[int]): RGB and edge input channels.
        ouc (int): Output channels.
        num_blocks (int): Number of topology transport stages.
        transport_ratio (float): Fraction of RGB channels transported by edge topology.
        route_reduction (int): Edge-router channel reduction.
        max_gain (float): Maximum magnitude of each transport residual.
        gain_init (float): Initial transport residual magnitude.
        expansion (float): Hidden ratio of channel projection/reconstruction.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        num_blocks=1,
        transport_ratio=0.5,
        route_reduction=4,
        max_gain=0.25,
        gain_init=0.10,
        expansion=0.5,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"ETCFusion expects two input channel values, got {inc}.")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}.")
        if not 0.0 < transport_ratio < 1.0:
            raise ValueError(f"transport_ratio must be in (0, 1), got {transport_ratio}.")
        if route_reduction < 1:
            raise ValueError(f"route_reduction must be positive, got {route_reduction}.")
        if not 0.0 < expansion <= 1.0:
            raise ValueError(f"expansion must be in (0, 1], got {expansion}.")

        c_rgb, c_edge = inc
        ouc = int(ouc or c_rgb)
        if ouc < 2:
            raise ValueError(f"ouc must be at least 2, got {ouc}.")

        transport_channels = int(round(ouc * transport_ratio))
        transport_channels = min(max(transport_channels, 1), ouc - 1)
        preserve_channels = ouc - transport_channels
        route_hidden = max(ouc // route_reduction, 16)

        self.rgb_align = nn.Identity() if c_rgb == ouc else Conv(c_rgb, ouc, 1)
        self.topology_router = _EdgeTopologyRouter(c_edge, route_hidden)
        self.preserve_channels = preserve_channels
        self.transport_channels = transport_channels

        self.transport_blocks = nn.ModuleList(
            _TopologyTransportBlock(
                transport_channels,
                expansion=expansion,
                max_gain=max_gain,
                gain_init=gain_init,
            )
            for _ in range(num_blocks)
        )

        aggregate_channels = preserve_channels + (num_blocks + 1) * transport_channels
        self.merge = Conv(aggregate_channels, ouc, 1, act=False)
        nn.init.constant_(self.merge.bn.weight, 0.5)
        nn.init.zeros_(self.merge.bn.bias)
        self.reconstruct = _ResidualReconstruction(ouc, expansion)
        self.output_norm = nn.BatchNorm2d(ouc)
        self.output_act = nn.SiLU(inplace=True)

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("ETCFusion expects [rgb_feature, edge_feature].")
        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_align(rgb)
        topology = self.topology_router(edge)
        rgb_keep, rgb_transport = torch.split(
            rgb,
            (self.preserve_channels, self.transport_channels),
            dim=1,
        )

        states = [rgb_keep, rgb_transport]
        for block in self.transport_blocks:
            rgb_transport = block(rgb_transport, topology)
            states.append(rgb_transport)

        fused = self.merge(torch.cat(states, dim=1))
        fused = self.reconstruct(fused)
        return self.output_act(self.output_norm(fused))


__all__ = ("ETCFusion",)
