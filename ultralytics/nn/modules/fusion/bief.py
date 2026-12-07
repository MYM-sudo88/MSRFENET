"""Boundary-interior edge-guided fusion."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv


class _DepthwiseFFN(nn.Module):
    """Compact spatial-channel refinement block."""

    def __init__(self, channels, expansion=0.5, groups=4):
        super().__init__()
        hidden = max(int(channels * expansion), 16)
        groups = groups if channels % groups == 0 else 1
        self.block = nn.Sequential(
            Conv(channels, hidden, 1),
            Conv(hidden, hidden, 3, g=hidden),
            Conv(hidden, channels, 1, g=groups, act=False),
        )

    def forward(self, x):
        return self.block(x)


class BIEF(nn.Module):
    """Boundary-Interior Edge-guided Fusion.

    This module is designed for RGB + edge inputs. The edge branch is not used
    as a semantic feature source. Instead, it provides a structural prior that
    decouples the main feature into boundary, interior, and background regions.
    The three regions are processed by dedicated branches and reconstructed into
    a detection feature.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        reduction=8,
        boundary_gain=1.0,
        bg_suppress=0.5,
        expansion=0.5,
        projection_groups=4,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"BIEF expects two input channel values, got {inc}.")
        if reduction < 1:
            raise ValueError(f"reduction must be positive, got {reduction}.")
        if expansion <= 0:
            raise ValueError(f"expansion must be positive, got {expansion}.")

        c_main, c_edge = inc
        ouc = ouc or c_main
        hidden = max(ouc // reduction, 16)
        groups = projection_groups if ouc % projection_groups == 0 else 1

        self.boundary_gain = float(boundary_gain)
        self.bg_suppress = float(bg_suppress)

        self.main_align = Conv(c_main, ouc, 1)
        self.edge_align = Conv(c_edge, ouc, 1)

        self.edge_encoder = nn.Sequential(
            Conv(ouc, hidden, 1),
            Conv(hidden, hidden, 3, g=hidden),
            Conv(hidden, hidden, 3, g=hidden, d=2),
        )
        self.boundary_pred = nn.Conv2d(hidden, 1, 3, padding=1, bias=True)

        # Reliability is estimated from edge activity, main-feature activity,
        # and their high-frequency consistency. It suppresses noisy edges.
        self.reliability = nn.Sequential(
            nn.Conv2d(5, hidden, 3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 3, padding=1, bias=True),
            nn.Sigmoid(),
        )
        self.interior_pred = nn.Sequential(
            nn.Conv2d(3, hidden, 3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 3, padding=1, bias=True),
            nn.Sigmoid(),
        )

        self.boundary_branch = nn.Sequential(
            Conv(ouc, ouc, 3, g=ouc),
            Conv(ouc, ouc, 1, g=groups),
        )
        self.interior_branch = _DepthwiseFFN(ouc, expansion=expansion, groups=groups)
        self.background_branch = nn.Sequential(
            Conv(ouc, ouc, 3, g=ouc),
            Conv(ouc, ouc, 1, g=groups, act=False),
        )
        self.region_mix = Conv(ouc * 3, ouc, 1, g=groups)
        self.reconstruct = nn.Sequential(
            _DepthwiseFFN(ouc, expansion=expansion, groups=groups),
            _DepthwiseFFN(ouc, expansion=expansion, groups=groups),
        )
        self.out = Conv(ouc, ouc, 1, act=False)

    @staticmethod
    def _activity(x):
        local = F.avg_pool2d(x, 3, stride=1, padding=1)
        high = (x - local).abs().mean(dim=1, keepdim=True)
        avg = x.mean(dim=1, keepdim=True)
        maxv = x.amax(dim=1, keepdim=True)
        return avg, maxv, high

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("BIEF expects two inputs: [main_feature, edge_feature].")

        main, edge = x
        if main.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=main.shape[-2:], mode="bilinear", align_corners=False)

        main = self.main_align(main)
        edge = self.edge_align(edge)

        main_avg, main_max, main_high = self._activity(main)
        edge_avg, edge_max, edge_high = self._activity(edge)
        consistency = (main_high - edge_high).abs()

        edge_ctx = self.edge_encoder(edge)
        boundary = torch.sigmoid(self.boundary_pred(edge_ctx))
        reliability = self.reliability(torch.cat((edge_avg, edge_max, main_high, edge_high, consistency), dim=1))
        boundary = boundary * reliability
        boundary_area = F.max_pool2d(boundary, 3, stride=1, padding=1)

        interior_seed = self.interior_pred(torch.cat((main_avg, main_max, 1.0 - boundary_area), dim=1))
        interior = interior_seed * (1.0 - boundary_area)
        background = (1.0 - torch.maximum(boundary_area, interior)).clamp_(0.0, 1.0)

        boundary_feat = self.boundary_branch(main * (1.0 + self.boundary_gain * boundary_area))
        interior_feat = self.interior_branch(main * interior)
        background_feat = self.background_branch(main * (1.0 - self.bg_suppress * background))

        fused = self.region_mix(torch.cat((boundary_feat, interior_feat, background_feat), dim=1))
        fused = fused + self.reconstruct(fused)
        return self.out(fused)
