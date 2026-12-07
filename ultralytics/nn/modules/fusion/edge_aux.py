"""Edge-assisted feature enhancement fusion."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv


class _DWPointwise(nn.Module):
    """Lightweight depthwise-pointwise refinement."""

    def __init__(self, channels, groups=4, dilation=1):
        super().__init__()
        groups = groups if channels % groups == 0 else 1
        self.block = nn.Sequential(
            Conv(channels, channels, 3, g=channels, d=dilation),
            Conv(channels, channels, 1, g=groups),
        )

    def forward(self, x):
        return self.block(x)


class EdgeAuxFusion(nn.Module):
    """Asymmetric RGB + edge fusion for plug-and-play mid-level enhancement.

    The first input is treated as the semantic/main feature, while the second
    input is treated as an edge cue. The edge branch produces spatial boundary
    attention, channel calibration, and detail injection instead of being fused
    as an equal detection feature.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        reduction=8,
        edge_gain=0.75,
        detail_gain=0.50,
        projection_groups=4,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"EdgeAuxFusion expects two input channel values, got {inc}.")
        if reduction < 1:
            raise ValueError(f"reduction must be positive, got {reduction}.")
        if projection_groups < 1:
            raise ValueError(f"projection_groups must be positive, got {projection_groups}.")

        c_main, c_edge = inc
        ouc = ouc or c_main
        hidden = max(ouc // reduction, 16)
        groups = projection_groups if ouc % projection_groups == 0 else 1

        self.edge_gain = float(edge_gain)
        self.detail_gain = float(detail_gain)

        self.main_align = Conv(c_main, ouc, 1)
        self.edge_align = Conv(c_edge, ouc, 1)

        self.edge_context = nn.Sequential(
            Conv(ouc, hidden, 1),
            Conv(hidden, hidden, 3, g=hidden),
            Conv(hidden, hidden, 3, g=hidden, d=2),
        )
        self.boundary_map = nn.Conv2d(hidden, 1, 3, padding=1, bias=True)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(3, 1, 7, padding=3, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ouc + hidden, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, ouc, 1, bias=True),
            nn.Sigmoid(),
        )

        self.detail_proj = Conv(ouc, ouc, 1, g=groups)
        self.mix = Conv(ouc * 3, ouc, 1, g=groups)
        self.refine = nn.Sequential(
            _DWPointwise(ouc, groups=groups, dilation=1),
            _DWPointwise(ouc, groups=groups, dilation=2),
        )
        self.out = Conv(ouc, ouc, 1, act=False)

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("EdgeAuxFusion expects two inputs: [main_feature, edge_feature].")

        main, edge = x
        if main.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=main.shape[-2:], mode="bilinear", align_corners=False)

        main = self.main_align(main)
        edge = self.edge_align(edge)

        edge_ctx = self.edge_context(edge)
        boundary = torch.sigmoid(self.boundary_map(edge_ctx))

        main_avg = main.mean(dim=1, keepdim=True)
        main_max = main.amax(dim=1, keepdim=True)
        spatial = self.spatial_gate(torch.cat((main_avg, main_max, boundary), dim=1))
        channel = self.channel_gate(torch.cat((main, edge_ctx), dim=1))

        main_enhanced = main * (1.0 + self.edge_gain * (spatial - 0.5))
        main_enhanced = main_enhanced * (1.0 + self.edge_gain * (channel - 0.5))

        edge_detail = self.detail_proj(edge * boundary) * self.detail_gain
        boundary_main = main * boundary
        fused = self.mix(torch.cat((main_enhanced, edge_detail, boundary_main), dim=1))
        fused = self.refine(fused)
        return self.out(fused)
