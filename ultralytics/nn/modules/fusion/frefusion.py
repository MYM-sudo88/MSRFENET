"""Frequency-aware RGB-Edge fusion blocks."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.block import C3k2
from ultralytics.nn.modules.conv import Conv


class _FrequencyDecoupler(nn.Module):
    """Split a feature map into low- and high-frequency components with FFT."""

    def __init__(self, cutoff_ratio=0.25):
        super().__init__()
        if not 0.0 < cutoff_ratio < 1.0:
            raise ValueError(f"cutoff_ratio must be in (0, 1), got {cutoff_ratio}.")
        self.cutoff_ratio = float(cutoff_ratio)
        self._mask_cache = {}

    def _low_mask(self, h, w, reference):
        device = reference.device
        key = (h, w, device.type, device.index)
        cached = self._mask_cache.get(key)
        if cached is not None and cached.device == device:
            return cached

        fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32).view(h, 1)
        fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32).view(1, w // 2 + 1)
        radius = torch.sqrt(fy.square() + fx.square())
        cutoff = self.cutoff_ratio * 0.5
        mask = (radius <= cutoff).to(device=device, dtype=torch.float32).view(1, 1, h, w // 2 + 1)
        self._mask_cache[key] = mask
        return mask

    def forward(self, x):
        dtype = x.dtype
        h, w = x.shape[-2:]
        x_float = x.float()
        spectrum = torch.fft.rfft2(x_float, norm="ortho")
        low_mask = self._low_mask(h, w, x_float)
        low = torch.fft.irfft2(spectrum * low_mask, s=(h, w), norm="ortho")
        low = low.to(dtype=dtype)
        high = x - low
        return low, high


class _MidFrequencyExtractor(nn.Module):
    """Extract a middle-frequency band and suppress very low/high components."""

    def __init__(self, low_cutoff=0.10, high_cutoff=0.35):
        super().__init__()
        if not 0.0 < low_cutoff < high_cutoff < 1.0:
            raise ValueError(
                f"Expected 0 < low_cutoff < high_cutoff < 1, got {low_cutoff}, {high_cutoff}."
            )
        self.low_cutoff = float(low_cutoff)
        self.high_cutoff = float(high_cutoff)
        self._mask_cache = {}

    def _mid_mask(self, h, w, reference):
        device = reference.device
        key = (h, w, device.type, device.index, self.low_cutoff, self.high_cutoff)
        cached = self._mask_cache.get(key)
        if cached is not None and cached.device == device:
            return cached

        fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32).view(h, 1)
        fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32).view(1, w // 2 + 1)
        radius = torch.sqrt(fy.square() + fx.square())
        low = self.low_cutoff * 0.5
        high = self.high_cutoff * 0.5
        mask = ((radius > low) & (radius <= high)).to(device=device, dtype=torch.float32)
        mask = mask.view(1, 1, h, w // 2 + 1)
        self._mask_cache[key] = mask
        return mask

    def forward(self, x):
        dtype = x.dtype
        h, w = x.shape[-2:]
        x_float = x.float()
        spectrum = torch.fft.rfft2(x_float, norm="ortho")
        mid = torch.fft.irfft2(spectrum * self._mid_mask(h, w, x_float), s=(h, w), norm="ortho")
        return mid.to(dtype=dtype)


class _DualFrequencyGate(nn.Module):
    """Generate low/high modal weights for RGB and Edge features."""

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 3, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels * 4, 1, bias=True),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, rgb, edge):
        logits = self.gate(torch.cat((rgb, edge, (rgb - edge).abs()), dim=1))
        b, _, _, _ = logits.shape
        logits = logits.view(b, 4, -1, 1, 1)

        # Low-frequency pair starts slightly RGB-biased; high-frequency pair starts Edge-biased.
        bias = logits.new_tensor([0.20, -0.20, -0.20, 0.20]).view(1, 4, 1, 1, 1)
        logits = logits + bias
        low_weights = torch.softmax(logits[:, 0:2], dim=1)
        high_weights = torch.softmax(logits[:, 2:4], dim=1)
        return low_weights[:, 0], low_weights[:, 1], high_weights[:, 0], high_weights[:, 1]


class _HighFrequencyReliability(nn.Module):
    """Estimate where Edge high-frequency details agree with RGB structure."""

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.net = nn.Sequential(
            Conv(channels * 3, hidden, 1),
            Conv(hidden, hidden, 3),
            nn.Conv2d(hidden, 1, 1, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, rgb_high, edge_high):
        mismatch = (rgb_high - edge_high).abs()
        agreement = rgb_high * edge_high
        edge_energy = edge_high.abs()
        return torch.sigmoid(self.net(torch.cat((mismatch, agreement, edge_energy), dim=1)))


class _DynamicResidualScale(nn.Module):
    """Produce channel- and spatial-wise residual scales for low/high branches."""

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels * 2, 1, bias=True),
        )
        self.spatial = nn.Sequential(
            Conv(channels, hidden, 1),
            nn.Conv2d(hidden, 2, 3, padding=1, bias=True),
        )
        nn.init.zeros_(self.channel[-1].weight)
        nn.init.zeros_(self.channel[-1].bias)
        nn.init.zeros_(self.spatial[-1].weight)
        nn.init.zeros_(self.spatial[-1].bias)

    def forward(self, x):
        c_low, c_high = self.channel(x).chunk(2, dim=1)
        s_low, s_high = self.spatial(x).chunk(2, dim=1)
        low = (0.5 + torch.sigmoid(c_low)) * (0.5 + torch.sigmoid(s_low))
        high = (0.5 + torch.sigmoid(c_high)) * (0.5 + torch.sigmoid(s_high))
        return low, high


class FreFusion(nn.Module):
    """FreFusion for RGB+Edge detection.

    The block keeps the native ``Concat + C3k2`` reconstruction as a baseline
    path and adds a bounded frequency residual. RGB is initialized to contribute
    more to low frequencies, while Edge is initialized to contribute more to
    high frequencies.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        num_blocks=2,
        c3k=False,
        expansion=0.5,
        reduction=8,
        cutoff_ratio=0.25,
        max_scale=0.15,
        scale_init=0.0,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"FreFusion expects two input channel values, got {inc}.")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}.")
        if max_scale <= 0:
            raise ValueError(f"max_scale must be positive, got {max_scale}.")
        if not 0.0 <= scale_init < max_scale:
            raise ValueError(f"scale_init must be in [0, max_scale), got {scale_init}.")

        c_rgb, c_edge = inc
        ouc = int(ouc or c_rgb)
        self.base = C3k2(c_rgb + c_edge, ouc, n=num_blocks, c3k=c3k, e=expansion)
        self.rgb_align = Conv(c_rgb, ouc, 1)
        self.edge_align = Conv(c_edge, ouc, 1)
        self.decouple = _FrequencyDecoupler(cutoff_ratio)
        self.gate = _DualFrequencyGate(ouc, reduction)
        self.freq_refine = nn.Sequential(
            Conv(ouc, ouc, 3, g=ouc),
            Conv(ouc, ouc, 1, act=False),
        )

        self.max_scale = float(max_scale)
        scale_ratio = float(scale_init) / self.max_scale
        self.scale_param = nn.Parameter(torch.tensor(math.atanh(scale_ratio), dtype=torch.float32))

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("FreFusion expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        base = self.base(torch.cat((rgb, edge), dim=1))

        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)
        rgb_low, rgb_high = self.decouple(rgb)
        edge_low, edge_high = self.decouple(edge)
        w_rgb_low, w_edge_low, w_rgb_high, w_edge_high = self.gate(rgb, edge)
        freq = (
            w_rgb_low * rgb_low
            + w_edge_low * edge_low
            + w_rgb_high * rgb_high
            + w_edge_high * edge_high
        )
        freq = self.freq_refine(freq)
        scale = self.max_scale * torch.tanh(self.scale_param)
        return base + scale * freq


class DBFreFusion(nn.Module):
    """Dual-band FreFusion with independent low/high residual branches."""

    def __init__(
        self,
        inc,
        ouc=None,
        num_blocks=2,
        c3k=False,
        expansion=0.5,
        reduction=8,
        cutoff_ratio=0.25,
        low_max_scale=0.10,
        low_scale_init=0.01,
        high_max_scale=0.10,
        high_scale_init=0.01,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"DBFreFusion expects two input channel values, got {inc}.")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}.")
        for name, max_scale, scale_init in (
            ("low", low_max_scale, low_scale_init),
            ("high", high_max_scale, high_scale_init),
        ):
            if max_scale <= 0:
                raise ValueError(f"{name}_max_scale must be positive, got {max_scale}.")
            if not 0.0 <= scale_init < max_scale:
                raise ValueError(f"{name}_scale_init must be in [0, max_scale), got {scale_init}.")

        c_rgb, c_edge = inc
        ouc = int(ouc or c_rgb)
        self.base = C3k2(c_rgb + c_edge, ouc, n=num_blocks, c3k=c3k, e=expansion)
        self.rgb_align = Conv(c_rgb, ouc, 1)
        self.edge_align = Conv(c_edge, ouc, 1)
        self.decouple = _FrequencyDecoupler(cutoff_ratio)
        self.modal_gate = _DualFrequencyGate(ouc, reduction)
        self.low_refine = nn.Sequential(
            Conv(ouc, ouc, 3, g=ouc),
            Conv(ouc, ouc, 1, act=False),
        )
        self.high_refine = nn.Sequential(
            Conv(ouc, ouc, 3, g=ouc),
            Conv(ouc, ouc, 1, act=False),
        )

        self.low_max_scale = float(low_max_scale)
        self.high_max_scale = float(high_max_scale)
        self.low_scale_param = nn.Parameter(
            torch.tensor(math.atanh(float(low_scale_init) / self.low_max_scale), dtype=torch.float32)
        )
        self.high_scale_param = nn.Parameter(
            torch.tensor(math.atanh(float(high_scale_init) / self.high_max_scale), dtype=torch.float32)
        )

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("DBFreFusion expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        base = self.base(torch.cat((rgb, edge), dim=1))
        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)

        rgb_low, rgb_high = self.decouple(rgb)
        edge_low, edge_high = self.decouple(edge)
        w_rgb_low, w_edge_low, w_rgb_high, w_edge_high = self.modal_gate(rgb, edge)

        low = self.low_refine(w_rgb_low * rgb_low + w_edge_low * edge_low)
        high = self.high_refine(w_rgb_high * rgb_high + w_edge_high * edge_high)
        low_scale = self.low_max_scale * torch.tanh(self.low_scale_param)
        high_scale = self.high_max_scale * torch.tanh(self.high_scale_param)
        return base + low_scale * low + high_scale * high


class MFDFFusion(nn.Module):
    """Middle-frequency differential fusion for RGB+Edge feature interaction.

    The module keeps the native ``Concat + C3k2`` path and adds a weak residual
    derived from middle-frequency RGB/Edge agreement and difference features.
    Very high-frequency components are intentionally removed to reduce background
    edge noise.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        num_blocks=2,
        c3k=False,
        expansion=0.5,
        low_cutoff=0.10,
        high_cutoff=0.35,
        max_scale=0.12,
        scale_init=0.01,
        mid_ratio=0.5,
        projection_groups=4,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"MFDFFusion expects two input channel values, got {inc}.")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}.")
        if max_scale <= 0:
            raise ValueError(f"max_scale must be positive, got {max_scale}.")
        if not 0.0 <= scale_init < max_scale:
            raise ValueError(f"scale_init must be in [0, max_scale), got {scale_init}.")
        if not 0.0 < mid_ratio <= 1.0:
            raise ValueError(f"mid_ratio must be in (0, 1], got {mid_ratio}.")

        c_rgb, c_edge = inc
        ouc = int(ouc or c_rgb)
        hidden = max(int(ouc * mid_ratio), 16)
        if projection_groups < 1 or hidden % projection_groups != 0 or ouc % projection_groups != 0:
            raise ValueError(
                f"hidden ({hidden}) and ouc ({ouc}) must be divisible by projection_groups ({projection_groups})."
            )

        self.base = C3k2(c_rgb + c_edge, ouc, n=num_blocks, c3k=c3k, e=expansion)
        self.rgb_align = Conv(c_rgb, ouc, 1)
        self.edge_align = Conv(c_edge, ouc, 1)
        self.mid_extract = _MidFrequencyExtractor(low_cutoff, high_cutoff)
        self.mid_project = nn.Sequential(
            Conv(ouc * 4, hidden, 1, g=projection_groups),
            Conv(hidden, hidden, 3, g=hidden),
            Conv(hidden, ouc, 1, g=projection_groups, act=False),
        )
        self.max_scale = float(max_scale)
        scale_ratio = float(scale_init) / self.max_scale
        self.scale_param = nn.Parameter(torch.tensor(math.atanh(scale_ratio), dtype=torch.float32))

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("MFDFFusion expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        base = self.base(torch.cat((rgb, edge), dim=1))
        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)
        rgb_mid = self.mid_extract(rgb)
        edge_mid = self.mid_extract(edge)
        diff = (rgb_mid - edge_mid).abs()
        agree = torch.tanh(rgb_mid * edge_mid)
        residual = self.mid_project(torch.cat((rgb_mid, edge_mid, diff, agree), dim=1))
        scale = self.max_scale * torch.tanh(self.scale_param)
        return base + scale * residual


class RGFreFusion(nn.Module):
    """Reliability-guided FreFusion for RGB+Edge feature fusion.

    Compared with ``FreFusion``, this version separates low-frequency semantic
    compensation and high-frequency boundary compensation, gates high-frequency
    details by RGB-Edge agreement, and uses dynamic channel/spatial residual
    scaling.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        num_blocks=2,
        c3k=False,
        expansion=0.5,
        reduction=8,
        cutoff_ratio=0.25,
        low_max_scale=0.10,
        low_scale_init=0.01,
        high_max_scale=0.12,
        high_scale_init=0.01,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"RGFreFusion expects two input channel values, got {inc}.")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}.")
        for name, max_scale, scale_init in (
            ("low", low_max_scale, low_scale_init),
            ("high", high_max_scale, high_scale_init),
        ):
            if max_scale <= 0:
                raise ValueError(f"{name}_max_scale must be positive, got {max_scale}.")
            if not 0.0 <= scale_init < max_scale:
                raise ValueError(f"{name}_scale_init must be in [0, max_scale), got {scale_init}.")

        c_rgb, c_edge = inc
        ouc = int(ouc or c_rgb)
        self.base = C3k2(c_rgb + c_edge, ouc, n=num_blocks, c3k=c3k, e=expansion)
        self.rgb_align = Conv(c_rgb, ouc, 1)
        self.edge_align = Conv(c_edge, ouc, 1)
        self.decouple = _FrequencyDecoupler(cutoff_ratio)
        self.modal_gate = _DualFrequencyGate(ouc, reduction)
        self.high_reliability = _HighFrequencyReliability(ouc, reduction)
        self.low_refine = nn.Sequential(
            Conv(ouc, ouc, 3, g=ouc),
            Conv(ouc, ouc, 1, act=False),
        )
        self.high_refine = nn.Sequential(
            Conv(ouc, ouc, 3, g=ouc),
            Conv(ouc, ouc, 1, act=False),
        )
        self.dynamic_scale = _DynamicResidualScale(ouc, reduction)

        self.low_max_scale = float(low_max_scale)
        self.high_max_scale = float(high_max_scale)
        self.low_scale_param = nn.Parameter(
            torch.tensor(math.atanh(float(low_scale_init) / self.low_max_scale), dtype=torch.float32)
        )
        self.high_scale_param = nn.Parameter(
            torch.tensor(math.atanh(float(high_scale_init) / self.high_max_scale), dtype=torch.float32)
        )

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("RGFreFusion expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        base = self.base(torch.cat((rgb, edge), dim=1))
        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)

        rgb_low, rgb_high = self.decouple(rgb)
        edge_low, edge_high = self.decouple(edge)
        w_rgb_low, w_edge_low, w_rgb_high, w_edge_high = self.modal_gate(rgb, edge)

        low = self.low_refine(w_rgb_low * rgb_low + w_edge_low * edge_low)
        high_raw = w_rgb_high * rgb_high + w_edge_high * edge_high
        reliability = self.high_reliability(rgb_high, edge_high)
        high = self.high_refine(reliability * high_raw)

        low_dynamic, high_dynamic = self.dynamic_scale(base)
        low_scale = self.low_max_scale * torch.tanh(self.low_scale_param)
        high_scale = self.high_max_scale * torch.tanh(self.high_scale_param)
        return base + low_scale * low_dynamic * low + high_scale * high_dynamic * high


__all__ = ("FreFusion", "DBFreFusion", "MFDFFusion", "RGFreFusion")
