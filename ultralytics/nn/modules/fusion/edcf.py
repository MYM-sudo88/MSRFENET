"""Edge-aware dynamic complementary fusion for RGB + edge detection."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv


class _DynamicDepthwiseExperts(nn.Module):
    """Input-conditioned mixture of depthwise convolution experts.

    Mixing expert responses is equivalent to mixing their kernels before a
    linear depthwise convolution, but avoids constructing per-sample kernels.
    """

    def __init__(self, channels, reduction=8, num_experts=4, temperature=1.0):
        super().__init__()
        if num_experts < 1:
            raise ValueError(f"num_experts must be positive, got {num_experts}.")
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}.")

        hidden = max(channels // reduction, 8)
        dilations = (1, 2, 3, 4)
        self.temperature = float(temperature)
        self.experts = nn.ModuleList(
            nn.Conv2d(
                channels,
                channels,
                3,
                padding=dilations[i % len(dilations)],
                dilation=dilations[i % len(dilations)],
                groups=channels,
                bias=False,
            )
            for i in range(num_experts)
        )
        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, num_experts, 1, bias=True),
        )
        self.norm = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

        # Start from an unbiased expert mixture.
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)

    def forward(self, x, condition):
        weights = torch.softmax(self.router(condition) / self.temperature, dim=1)
        output = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            output = output + expert(x) * weights[:, i : i + 1]
        return self.act(self.norm(output))


class EDCF(nn.Module):
    """Edge-aware Dynamic Complementary Fusion for aligned RGB + edge features.

    This is a two-input, drop-in fusion block rather than the paper's recursive
    three-input CDCF. It adapts the useful parts of dynamic convolution to the
    asymmetric RGB/edge setting:

    1. RGB remains the semantic residual path.
    2. An edge reliability gate rejects blank or inconsistent edge responses.
    3. Input-conditioned depthwise experts use different receptive fields.
    4. Edge information is injected as a bounded complementary residual.

    Args:
        inc (Sequence[int]): RGB and edge input channels.
        ouc (int): Output channels.
        reduction (int): Router and gate channel reduction.
        num_experts (int): Dynamic depthwise expert count.
        temperature (float): Softmax temperature of expert routing.
        boundary_gain (float): Strength of reliable boundary emphasis.
        edge_scale_init (float): Initial edge complementary residual scale.
        refine_scale_init (float): Initial joint refinement residual scale.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        reduction=8,
        num_experts=4,
        temperature=1.0,
        boundary_gain=0.5,
        edge_scale_init=0.1,
        refine_scale_init=0.1,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"EDCF expects two input channel values, got {inc}.")
        if reduction < 1:
            raise ValueError(f"reduction must be positive, got {reduction}.")

        c_rgb, c_edge = inc
        ouc = ouc or c_rgb
        hidden = max(ouc // reduction, 8)
        refine_hidden = max(ouc // 2, 16)

        self.boundary_gain = float(boundary_gain)
        self.rgb_align = nn.Identity() if c_rgb == ouc else Conv(c_rgb, ouc, 1)
        self.edge_align = nn.Identity() if c_edge == ouc else Conv(c_edge, ouc, 1)

        # Spatial quality compares edge activity with RGB high-frequency
        # activity. It suppresses both blank edges and edge-only noise.
        self.spatial_quality = nn.Sequential(
            nn.Conv2d(5, hidden, 3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 3, padding=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_quality = nn.Sequential(
            nn.Conv2d(ouc * 3, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, ouc, 1, bias=True),
            nn.Sigmoid(),
        )
        self.boundary_prior = nn.Sequential(
            nn.Conv2d(3, 1, 7, padding=3, bias=True),
            nn.Sigmoid(),
        )

        self.rgb_dynamic = _DynamicDepthwiseExperts(
            ouc, reduction=reduction, num_experts=num_experts, temperature=temperature
        )
        self.edge_dynamic = _DynamicDepthwiseExperts(
            ouc, reduction=reduction, num_experts=num_experts, temperature=temperature
        )

        # Compact reconstruction replaces the modality Concat fusion block.
        self.refine = nn.Sequential(
            Conv(ouc * 3, refine_hidden, 1),
            Conv(refine_hidden, refine_hidden, 3, g=refine_hidden),
            Conv(refine_hidden, ouc, 1, act=False),
        )
        self.edge_scale = nn.Parameter(torch.tensor(float(edge_scale_init)))
        self.refine_scale = nn.Parameter(torch.tensor(float(refine_scale_init)))

    @staticmethod
    def _detail(x):
        return x - F.avg_pool2d(x, 3, stride=1, padding=1)

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("EDCF expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)
        rgb_detail = self._detail(rgb)
        edge_detail = self._detail(edge)

        rgb_activity = rgb_detail.abs().mean(dim=1, keepdim=True)
        edge_activity = edge_detail.abs().mean(dim=1, keepdim=True)
        edge_peak = edge_detail.abs().amax(dim=1, keepdim=True)
        disagreement = (rgb_detail - edge_detail).abs().mean(dim=1, keepdim=True)
        agreement = (rgb_detail * edge_detail).abs().mean(dim=1, keepdim=True)

        spatial_quality = self.spatial_quality(
            torch.cat((rgb_activity, edge_activity, edge_peak, disagreement, agreement), dim=1)
        )
        channel_quality = self.channel_quality(
            torch.cat(
                (
                    F.adaptive_avg_pool2d(rgb.abs(), 1),
                    F.adaptive_avg_pool2d(edge.abs(), 1),
                    F.adaptive_avg_pool2d((rgb_detail - edge_detail).abs(), 1),
                ),
                dim=1,
            )
        )
        quality = spatial_quality * channel_quality
        boundary = self.boundary_prior(torch.cat((edge_activity, edge_peak, agreement), dim=1))
        boundary = boundary * spatial_quality

        # Edge only conditions the RGB path where it is reliable; it never
        # replaces the semantic residual path.
        rgb_condition = rgb + quality * edge
        edge_condition = edge + rgb_detail
        rgb_dynamic = self.rgb_dynamic(rgb * (1.0 + self.boundary_gain * boundary), rgb_condition)
        edge_dynamic = self.edge_dynamic(edge, edge_condition)

        complement = quality * (edge_dynamic - rgb_dynamic)
        refined = self.refine(torch.cat((rgb_dynamic, quality * edge_dynamic, (rgb_dynamic - edge_dynamic).abs()), dim=1))
        return rgb + self.edge_scale * complement + self.refine_scale * refined

