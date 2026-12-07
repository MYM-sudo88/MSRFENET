"""Quality-aware complementary multi-branch residual fusion."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv


class _DifferentialEnhance(nn.Module):
    """Use normalized cross-modal differences to recalibrate both modalities."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.eps = float(eps)
        self.rgb_gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.rgb_beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.x_gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.x_beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, rgb, x_modal):
        difference = (rgb - x_modal).abs()
        energy = torch.sqrt(difference.square().sum(dim=(2, 3), keepdim=True) + self.eps)
        energy = energy / torch.sqrt(energy.square().mean(dim=1, keepdim=True) + self.eps)

        rgb_gate = torch.tanh(self.rgb_gamma * energy + self.rgb_beta)
        x_gate = torch.tanh(self.x_gamma * energy + self.x_beta)
        return rgb * (1.0 + rgb_gate), x_modal * (1.0 + x_gate)


class _GlobalLocalQuality(nn.Module):
    """Estimate channel-spatial feature quality from local and global context."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.local = nn.Sequential(
            nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.context = nn.Sequential(
            nn.Conv2d(channels, channels, 7, padding=9, dilation=3, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.local_reduce = Conv(channels, hidden, 1)
        self.context_reduce = Conv(channels, hidden, 1)
        self.avg_selector = nn.Conv2d(1, 2, 7, padding=3, bias=True)
        self.max_selector = nn.Conv2d(1, 2, 7, padding=3, bias=False)
        self.spatial_quality = nn.Conv2d(hidden, 1, 7, padding=3, bias=True)
        self.channel_reduce = nn.Conv2d(channels, hidden, 1, bias=True)
        self.channel_expand = nn.Conv2d(hidden, channels, 1, bias=True)
        self.act = nn.SiLU(inplace=True)

        nn.init.zeros_(self.avg_selector.weight)
        nn.init.zeros_(self.avg_selector.bias)
        nn.init.zeros_(self.max_selector.weight)
        nn.init.zeros_(self.spatial_quality.weight)
        nn.init.zeros_(self.spatial_quality.bias)
        nn.init.zeros_(self.channel_expand.weight)
        nn.init.zeros_(self.channel_expand.bias)

    def forward(self, x):
        local = self.local(x)
        context = self.context(local)
        local = self.local_reduce(local)
        context = self.context_reduce(context)

        joint = local + context
        selector = self.avg_selector(joint.mean(dim=1, keepdim=True))
        selector = selector + self.max_selector(joint.amax(dim=1, keepdim=True))
        selector = torch.softmax(selector, dim=1)
        selected = selector[:, 0:1] * local + selector[:, 1:2] * context

        spatial = self.spatial_quality(selected)
        channel = F.adaptive_avg_pool2d(x, 1)
        channel = self.channel_expand(self.act(self.channel_reduce(channel)))
        return torch.sigmoid(spatial + channel)


class _ResidualReconstruction(nn.Module):
    """Inverted residual block used to replace dense C3k2 reconstruction."""

    def __init__(self, channels, expansion=0.5, dilation=1):
        super().__init__()
        hidden = max(int(channels * expansion), 16)
        self.body = nn.Sequential(
            Conv(channels, hidden, 1),
            Conv(hidden, hidden, 3, g=hidden, d=dilation),
            Conv(hidden, channels, 1, act=False),
        )

    def forward(self, x):
        return x + self.body(x)


class _GlobalContext(nn.Module):
    """Query-independent global context aggregation from MJR-style fusion."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.mask = nn.Conv2d(channels, 1, 1, bias=True)
        self.transform = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.GroupNorm(1, hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
        )
        nn.init.zeros_(self.transform[-1].weight)
        nn.init.zeros_(self.transform[-1].bias)

    def forward(self, x):
        b, c, h, w = x.shape
        mask = self.mask(x).reshape(b, 1, h * w)
        mask = torch.softmax(mask, dim=-1)
        values = x.reshape(b, c, h * w)
        context = torch.bmm(values, mask.transpose(1, 2)).reshape(b, c, 1, 1)
        return x + self.transform(context)


class QCMRF(nn.Module):
    """Quality-aware complementary multi-branch residual fusion.

    The module directly replaces modality ``Concat + C3k2``. It combines
    DEGF-style differential enhancement and quality gating with ADMPF-style
    complete/complementary branches, then performs residual reconstruction and
    global-context calibration. Neither modality is treated as a fixed main path.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        reduction=4,
        num_blocks=2,
        expansion=0.5,
        temperature=1.0,
        complement_scale=2.0,
        projection_groups=4,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"QCMRF expects two input channel values, got {inc}.")
        if reduction < 1:
            raise ValueError(f"reduction must be positive, got {reduction}.")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}.")
        if expansion <= 0:
            raise ValueError(f"expansion must be positive, got {expansion}.")
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}.")

        c_rgb, c_x = inc
        ouc = ouc or c_rgb
        if projection_groups < 1 or ouc % projection_groups != 0:
            raise ValueError(
                f"ouc ({ouc}) must be divisible by projection_groups ({projection_groups})."
            )
        self.temperature = float(temperature)
        self.complement_scale = float(complement_scale)

        self.rgb_align = Conv(c_rgb, ouc, 1)
        self.x_align = Conv(c_x, ouc, 1)
        self.differential_enhance = _DifferentialEnhance(ouc)
        self.rgb_quality = _GlobalLocalQuality(ouc, reduction)
        self.x_quality = _GlobalLocalQuality(ouc, reduction)

        self.normal_rgb = Conv(ouc, ouc, 1, g=projection_groups, act=False)
        self.normal_x = Conv(ouc, ouc, 1, g=projection_groups, act=False)
        self.agreement = Conv(ouc, ouc, 1, g=projection_groups, act=False)
        self.normal_refine = _ResidualReconstruction(ouc, expansion, dilation=1)

        self.complement_rgb = Conv(ouc, ouc, 1, g=projection_groups, act=False)
        self.complement_x = Conv(ouc, ouc, 1, g=projection_groups, act=False)
        self.difference = nn.Sequential(
            Conv(ouc, ouc, 3, g=ouc),
            Conv(ouc, ouc, 1, g=projection_groups, act=False),
        )
        self.complement_refine = _ResidualReconstruction(ouc, expansion, dilation=1)

        self.branch_logits = nn.Parameter(torch.zeros(2))
        self.base_scale = nn.Parameter(torch.tensor(1.0))
        self.merge = Conv(ouc, ouc, 1)
        self.reconstruction = nn.ModuleList(
            _ResidualReconstruction(ouc, expansion, dilation=1 if index % 2 == 0 else 2)
            for index in range(num_blocks)
        )
        self.global_context = _GlobalContext(ouc, reduction)
        self.out = Conv(ouc, ouc, 1, act=False)

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("QCMRF expects two inputs: [rgb_feature, x_feature].")

        rgb, x_modal = x
        if rgb.shape[-2:] != x_modal.shape[-2:]:
            x_modal = F.interpolate(x_modal, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_align(rgb)
        x_modal = self.x_align(x_modal)
        rgb, x_modal = self.differential_enhance(rgb, x_modal)

        rgb_quality = self.rgb_quality(rgb)
        x_quality = self.x_quality(x_modal)
        modal_logits = torch.stack((rgb_quality, x_quality), dim=1) / self.temperature
        modal_weights = torch.softmax(modal_logits, dim=1)
        base = modal_weights[:, 0] * rgb + modal_weights[:, 1] * x_modal

        normal = self.normal_rgb(rgb * rgb_quality) + self.normal_x(x_modal * x_quality)
        normal = normal + self.agreement(rgb * x_modal) + base
        normal = self.normal_refine(normal)

        rgb_complement = torch.tanh(self.complement_scale * rgb_quality * (1.0 - x_quality))
        x_complement = torch.tanh(self.complement_scale * x_quality * (1.0 - rgb_quality))
        complementary = self.complement_rgb(rgb * rgb_complement)
        complementary = complementary + self.complement_x(x_modal * x_complement)
        complementary = complementary + self.difference((rgb - x_modal).abs())
        complementary = self.complement_refine(complementary)

        branch_weights = torch.softmax(self.branch_logits, dim=0)
        fused = self.base_scale * base
        fused = fused + branch_weights[0] * normal + branch_weights[1] * complementary
        fused = self.merge(fused)
        for block in self.reconstruction:
            fused = block(fused)
        fused = self.global_context(fused)
        return self.out(fused)
