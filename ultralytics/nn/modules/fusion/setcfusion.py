"""Semantic-enhanced edge-topology conditional fusion."""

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


class _CrossModalChannelGate(nn.Module):
    """Predict a bounded channel gate for one modality from the other modality."""

    def __init__(self, channels, reduction=8, gate_floor=0.5):
        super().__init__()
        if reduction < 1:
            raise ValueError(f"reduction must be positive, got {reduction}.")
        if not 0.0 <= gate_floor < 1.0:
            raise ValueError(f"gate_floor must be in [0, 1), got {gate_floor}.")
        hidden = max(channels // reduction, 16)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.gate_floor = float(gate_floor)

    def forward(self, condition):
        # Range [floor, 2-floor], initialized at exactly 1.0. Unlike a
        # two-way softmax, one modality is not strengthened by suppressing the other.
        gate = torch.sigmoid(self.mlp(self.pool(condition)))
        return self.gate_floor + 2.0 * (1.0 - self.gate_floor) * gate


class _SemanticTopologyRouter(nn.Module):
    """Predict local direction probabilities and topology confidence from Edge."""

    def __init__(self, channels, hidden_channels):
        super().__init__()
        self.encoder = nn.Sequential(
            Conv(channels, hidden_channels, 1),
            Conv(hidden_channels, hidden_channels, 3, g=hidden_channels),
            Conv(hidden_channels, hidden_channels, 3, g=hidden_channels, d=2),
        )
        self.direction_logits = nn.Conv2d(hidden_channels, 8, 1, bias=True)
        self.confidence_logits = nn.Conv2d(hidden_channels, 1, 1, bias=True)
        nn.init.zeros_(self.direction_logits.weight)
        nn.init.zeros_(self.direction_logits.bias)
        nn.init.zeros_(self.confidence_logits.weight)
        nn.init.zeros_(self.confidence_logits.bias)

    def forward(self, edge):
        encoded = self.encoder(edge)
        directions = torch.softmax(self.direction_logits(encoded), dim=1)
        confidence = torch.sigmoid(self.confidence_logits(encoded))
        return directions, confidence


class _PartialTopologyResidual(nn.Module):
    """Apply an Edge-conditioned eight-neighbor residual to partial semantic channels."""

    def __init__(self, channels, expansion=0.5, max_gain=0.15, gain_init=0.01):
        super().__init__()
        if max_gain <= 0:
            raise ValueError(f"max_gain must be positive, got {max_gain}.")
        if not 0.0 <= gain_init < max_gain:
            raise ValueError(f"gain_init must be in [0, max_gain), got {gain_init}.")
        hidden = max(int(channels * expansion), 16)
        self.project = nn.Sequential(
            Conv(channels, hidden, 1),
            Conv(hidden, channels, 1, act=False),
        )
        nn.init.constant_(self.project[-1].bn.weight, 0.25)
        nn.init.zeros_(self.project[-1].bn.bias)

        ratio = float(gain_init) / float(max_gain)
        self.gain_param = nn.Parameter(torch.tensor(math.atanh(ratio), dtype=torch.float32))
        self.max_gain = float(max_gain)

    @staticmethod
    def _message(x, directions, confidence):
        _, _, height, width = x.shape
        padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
        message = torch.zeros_like(x)
        for index, (dy, dx) in enumerate(_NEIGHBOR_OFFSETS):
            neighbor = padded[:, :, 1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
            message = message + directions[:, index:index + 1] * (neighbor - x)
        return confidence * message

    def forward(self, x, directions, confidence):
        message = self._message(x, directions, confidence)
        gain = self.max_gain * torch.tanh(self.gain_param)
        return x + gain * self.project(message)


class SETCFusion(nn.Module):
    """Semantic-Enhanced Edge-Topology Conditional Fusion.

    Edge has two non-competing roles: it contributes directly to the semantic
    carrier and predicts an eight-neighbor topology residual. RGB and Edge are
    first projected into a shared latent space, then independently gated by the
    other modality. A protected channel subset bypasses topology transport.

    No cross-modal concatenation, modality softmax, or C3k2 path is used.

    Args:
        inc (Sequence[int]): RGB and Edge input channels.
        ouc (int): Output channels.
        transport_ratio (float): Fraction of semantic channels receiving topology transport.
        route_reduction (int): Edge topology router channel reduction.
        gate_reduction (int): Cross-modal channel gate reduction.
        max_gain (float): Maximum topology residual magnitude.
        gain_init (float): Initial topology residual magnitude.
        expansion (float): Hidden expansion used in residual projections.
        gate_floor (float): Minimum independent modality gate.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        transport_ratio=0.5,
        route_reduction=4,
        gate_reduction=8,
        max_gain=0.15,
        gain_init=0.01,
        expansion=0.5,
        gate_floor=0.5,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"SETCFusion expects two input channel values, got {inc}.")
        if not 0.0 < transport_ratio < 1.0:
            raise ValueError(f"transport_ratio must be in (0, 1), got {transport_ratio}.")
        if route_reduction < 1:
            raise ValueError(f"route_reduction must be positive, got {route_reduction}.")
        if not 0.0 < expansion <= 1.0:
            raise ValueError(f"expansion must be in (0, 1], got {expansion}.")

        c_rgb, c_edge = (int(inc[0]), int(inc[1]))
        ouc = int(ouc or c_rgb)
        if ouc < 2:
            raise ValueError(f"ouc must be at least 2, got {ouc}.")

        transport_channels = int(round(ouc * transport_ratio))
        transport_channels = min(max(transport_channels, 1), ouc - 1)
        self.preserve_channels = ouc - transport_channels
        self.transport_channels = transport_channels

        # Always learn separate projections. The independent backbones do not
        # guarantee channel-wise RGB/Edge correspondence before this point.
        self.rgb_project = Conv(c_rgb, ouc, 1)
        self.edge_project = Conv(c_edge, ouc, 1)
        self.rgb_gate = _CrossModalChannelGate(ouc, gate_reduction, gate_floor)
        self.edge_gate = _CrossModalChannelGate(ouc, gate_reduction, gate_floor)

        self.semantic_refine = nn.Sequential(
            Conv(ouc, ouc, 3, g=ouc),
            Conv(ouc, ouc, 1, act=False),
        )
        nn.init.constant_(self.semantic_refine[-1].bn.weight, 0.10)
        nn.init.zeros_(self.semantic_refine[-1].bn.bias)

        route_hidden = max(ouc // route_reduction, 16)
        self.topology_router = _SemanticTopologyRouter(ouc, route_hidden)
        self.topology_residual = _PartialTopologyResidual(
            transport_channels,
            expansion=expansion,
            max_gain=max_gain,
            gain_init=gain_init,
        )

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("SETCFusion expects [rgb_feature, edge_feature].")
        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_project(rgb)
        edge = self.edge_project(edge)

        # Independent gates preserve both modalities; Edge remains direct
        # semantic evidence instead of being reduced to direction weights.
        semantic = 0.5 * (self.rgb_gate(edge) * rgb + self.edge_gate(rgb) * edge)
        semantic = semantic + self.semantic_refine(semantic)

        directions, confidence = self.topology_router(edge)
        preserved, transported = torch.split(
            semantic,
            (self.preserve_channels, self.transport_channels),
            dim=1,
        )
        transported = self.topology_residual(transported, directions, confidence)
        return torch.cat((preserved, transported), dim=1)


__all__ = ("SETCFusion",)
