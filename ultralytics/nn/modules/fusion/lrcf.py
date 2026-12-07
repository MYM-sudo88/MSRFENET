"""Lifting-reconstruction complementary fusion for RGB and edge features."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv


class _LiftingOperator(nn.Module):
    """Learn a local cross-channel prediction/update without global pooling."""

    def __init__(self, channels, reduction=2):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.block = nn.Sequential(
            Conv(channels, hidden, 1),
            Conv(hidden, hidden, 3, g=hidden),
            Conv(hidden, channels, 1, act=False),
        )

        # Keep the initial lifting perturbation small while retaining gradients.
        nn.init.constant_(self.block[-1].bn.weight, 0.1)
        nn.init.zeros_(self.block[-1].bn.bias)

    def forward(self, x):
        return self.block(x)


class _FullResidualReconstruction(nn.Module):
    """Dense residual reconstruction comparable to a standard bottleneck."""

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


class _LocalCrossCorrelation(nn.Module):
    """Align detail to semantic structure with memory-efficient local attention."""

    def __init__(self, channels, reduction=4, kernel_size=3, strength=0.5):
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size}.")
        if not 0.0 <= strength <= 1.0:
            raise ValueError(f"strength must be in [0, 1], got {strength}.")

        hidden = max(channels // reduction, 16)
        # Shared embedding gives both states a common correlation basis from
        # the first iteration; independent random Q/K projections do not.
        self.embedding = nn.Conv2d(channels, hidden, 1, bias=False)
        self.kernel_size = int(kernel_size)
        self.strength = float(strength)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(2.0), dtype=torch.float32))

    def forward(self, semantic, detail):
        b, _, h, w = semantic.shape
        radius = self.kernel_size // 2
        num_positions = self.kernel_size * self.kernel_size

        query = F.normalize(self.embedding(semantic), dim=1, eps=1e-6)
        key = F.normalize(self.embedding(detail), dim=1, eps=1e-6)
        key_pad = F.pad(key, (radius, radius, radius, radius), mode="replicate")

        # Build only K scalar similarity maps. Full-channel value patches are
        # accumulated after softmax to avoid the memory cost of unfold(9 * C).
        scale = self.logit_scale.clamp(max=math.log(20.0)).exp()
        logits = []
        for iy in range(self.kernel_size):
            for ix in range(self.kernel_size):
                shifted_key = key_pad[:, :, iy : iy + h, ix : ix + w]
                logits.append((query * shifted_key).sum(dim=1) * scale)
        attention = torch.softmax(torch.stack(logits, dim=1), dim=1)

        detail_pad = F.pad(detail, (radius, radius, radius, radius), mode="replicate")
        attended = torch.zeros_like(detail)
        index = 0
        for iy in range(self.kernel_size):
            for ix in range(self.kernel_size):
                shifted_detail = detail_pad[:, :, iy : iy + h, ix : ix + w]
                attended = attended + attention[:, index : index + 1] * shifted_detail
                index += 1

        # Uniform attention gives confidence 0; a one-hot local match gives 1.
        confidence = attention.amax(dim=1, keepdim=True)
        confidence = ((confidence * num_positions - 1.0) / (num_positions - 1.0)).clamp(0.0, 1.0)
        aligned = detail + self.strength * confidence * (attended - detail)
        return aligned, confidence


class LRCF(nn.Module):
    """Lifting-Reconstruction Complementary Fusion.

    The block replaces modality ``Concat + C3k2`` with three stages:

    1. A learned lifting transform predicts the edge state from RGB and keeps
       the unexplained residual as complementary information. The paired
       predict/update equations retain both modality states before compression.
    2. RGB is retained as an explicit semantic anchor. Only the complementary
       state is reconstructed and projected into the RGB semantic basis.
    3. Local cross-correlation aligns complementary responses to nearby RGB
       structures. A centered router then modulates the aligned complement
       before anchored residual reconstruction. No global pooling or
       competitive modality softmax is used.

    Args:
        inc (Sequence[int]): RGB and edge input channels.
        ouc (int): Output channels.
        expansion (float): Hidden ratio of dense reconstruction blocks.
        route_reduction (int): Channel reduction of the local router.
        route_range (float): Maximum relative modulation around unit detail gain.
        detail_gain (float): Base contribution of the complementary state.
        corr_kernel (int): Odd local cross-correlation window size.
        corr_strength (float): Strength of correlation-based local alignment.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        expansion=0.5,
        route_reduction=4,
        route_range=0.25,
        detail_gain=1.0,
        corr_kernel=3,
        corr_strength=0.5,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"LRCF expects two input channel values, got {inc}.")
        if expansion <= 0:
            raise ValueError(f"expansion must be positive, got {expansion}.")
        if route_reduction < 1:
            raise ValueError(f"route_reduction must be positive, got {route_reduction}.")
        if not 0.0 <= route_range < 1.0:
            raise ValueError(f"route_range must be in [0, 1), got {route_range}.")
        if detail_gain <= 0:
            raise ValueError(f"detail_gain must be positive, got {detail_gain}.")

        c_rgb, c_edge = inc
        ouc = ouc or c_rgb
        route_hidden = max(ouc // route_reduction, 16)

        self.rgb_align = nn.Identity() if c_rgb == ouc else Conv(c_rgb, ouc, 1)
        self.edge_align = nn.Identity() if c_edge == ouc else Conv(c_edge, ouc, 1)

        # Learned lifting: detail = edge - P(rgb), semantic = rgb + U(detail).
        # Given both states, the transform is reversible before final fusion.
        self.predict_edge = _LiftingOperator(ouc)
        self.update_rgb = _LiftingOperator(ouc)

        self.detail_reconstruct = _FullResidualReconstruction(ouc, expansion)
        # A signed lifting residual must be mapped to the RGB channel basis
        # before addition; directly adding it can cancel weak RGB responses.
        self.detail_project = Conv(ouc, ouc, 1, act=False)
        self.local_correlation = _LocalCrossCorrelation(
            ouc,
            reduction=route_reduction,
            kernel_size=corr_kernel,
            strength=corr_strength,
        )

        # Additive two-stream router avoids concatenation and destructive softmax.
        self.route_semantic = Conv(ouc, route_hidden, 1)
        self.route_detail = Conv(ouc, route_hidden, 1)
        self.route_local = Conv(route_hidden, route_hidden, 3, g=route_hidden)
        self.route_out = nn.Conv2d(route_hidden, ouc, 1, bias=True)
        nn.init.zeros_(self.route_out.weight)
        nn.init.zeros_(self.route_out.bias)

        self.route_range = float(route_range)
        self.detail_gain_base = float(detail_gain)
        self.detail_gain_param = nn.Parameter(torch.zeros(1))

        self.output_reconstruct = _FullResidualReconstruction(ouc, expansion)
        self.output_norm = nn.BatchNorm2d(ouc)
        self.output_act = nn.SiLU(inplace=True)

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("LRCF expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)

        detail = edge - self.predict_edge(rgb)
        semantic_delta = self.update_rgb(detail)
        semantic = rgb + semantic_delta
        detail = self.detail_project(self.detail_reconstruct(detail))
        detail, correlation_confidence = self.local_correlation(semantic, detail)

        route = self.route_semantic(semantic) + self.route_detail(detail)
        route = torch.tanh(self.route_out(self.route_local(route)))
        local_gain = 1.0 + self.route_range * route
        # Confidence is non-destructive: uncertain regions retain a 0.75 floor,
        # while a clear local RGB-edge match can receive up to 1.25 gain.
        local_gain = local_gain * (0.75 + 0.50 * correlation_confidence)

        # The learnable scalar remains in [0.5, 1.5] times the configured base,
        # so the complementary state cannot collapse to zero.
        detail_gain = self.detail_gain_base * (0.5 + torch.sigmoid(self.detail_gain_param))
        # Explicit RGB anchoring preserves weak semantic responses. Both
        # cross-modal terms are learned residuals in the RGB feature basis.
        fused = rgb + semantic_delta + detail_gain * local_gain * detail
        fused = self.output_reconstruct(fused)
        return self.output_act(self.output_norm(fused))
