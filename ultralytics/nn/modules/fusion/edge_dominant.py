"""Edge-dominant RGB-assisted fusion blocks.

These modules are designed for RGB+Edge UAV detection where the Edge branch is
the stronger detection modality and RGB is used as auxiliary context.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.block import C3k2
from ultralytics.nn.extraction.c3k2_variants import CSP_MSDWResV2, MSDWResUnitV2


class _ResidualReconstruct(nn.Module):
    """Small C3k2-like residual reconstruction without changing width."""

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


class EdgeAnchoredRGBFusion(nn.Module):
    """Edge-anchored RGB-assisted residual fusion.

    The second input is treated as the Edge/X main feature. Edge has a direct
    identity path and RGB can only add a gated residual correction, so unreliable
    RGB evidence cannot suppress the stronger edge feature.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        reduction=8,
        aux_max_scale=0.25,
        aux_scale_init=0.05,
        refine_scale_init=0.10,
        expansion=0.5,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"EdgeAnchoredRGBFusion expects two input channel values, got {inc}.")
        if reduction < 1:
            raise ValueError(f"reduction must be positive, got {reduction}.")
        if aux_max_scale <= 0:
            raise ValueError(f"aux_max_scale must be positive, got {aux_max_scale}.")
        if not 0.0 <= aux_scale_init < aux_max_scale:
            raise ValueError(f"aux_scale_init must be in [0, aux_max_scale), got {aux_scale_init}.")

        c_rgb, c_edge = inc
        ouc = int(ouc or c_edge)
        hidden = max(ouc // reduction, 16)
        refine_hidden = max(int(ouc * expansion), 16)

        self.rgb_align = Conv(c_rgb, ouc, 1)
        self.edge_align = nn.Identity() if c_edge == ouc else Conv(c_edge, ouc, 1)

        self.channel_gate = nn.Sequential(
            nn.Conv2d(ouc * 4, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, ouc, 1, bias=True),
        )
        self.spatial_gate = nn.Conv2d(4, 1, 7, padding=3, bias=True)
        nn.init.zeros_(self.channel_gate[-1].weight)
        nn.init.zeros_(self.channel_gate[-1].bias)
        nn.init.zeros_(self.spatial_gate.weight)
        nn.init.zeros_(self.spatial_gate.bias)

        self.rgb_residual = nn.Sequential(
            Conv(ouc * 3, refine_hidden, 1),
            Conv(refine_hidden, refine_hidden, 3),
            Conv(refine_hidden, ouc, 1, act=False),
        )
        self.reconstruct = _ResidualReconstruct(ouc, expansion)

        self.aux_max_scale = float(aux_max_scale)
        aux_ratio = float(aux_scale_init) / self.aux_max_scale
        self.aux_scale_param = nn.Parameter(torch.tensor(math.atanh(aux_ratio), dtype=torch.float32))
        self.refine_scale = nn.Parameter(torch.tensor(float(refine_scale_init), dtype=torch.float32))

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("EdgeAnchoredRGBFusion expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            rgb = F.interpolate(rgb, size=edge.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)
        diff = (edge - rgb).abs()
        prod = edge * rgb

        channel_context = torch.cat(
            (
                F.adaptive_avg_pool2d(edge, 1),
                F.adaptive_avg_pool2d(rgb, 1),
                F.adaptive_avg_pool2d(diff, 1),
                F.adaptive_avg_pool2d(prod, 1),
            ),
            dim=1,
        )
        channel_gate = torch.sigmoid(self.channel_gate(channel_context))
        spatial_gate = torch.sigmoid(
            self.spatial_gate(
                torch.cat(
                    (
                        edge.mean(dim=1, keepdim=True),
                        rgb.mean(dim=1, keepdim=True),
                        diff.mean(dim=1, keepdim=True),
                        prod.mean(dim=1, keepdim=True),
                    ),
                    dim=1,
                )
            )
        )
        rgb_delta = self.rgb_residual(torch.cat((edge, rgb, diff), dim=1))
        aux_scale = self.aux_max_scale * torch.tanh(self.aux_scale_param)
        fused = edge + aux_scale * channel_gate * spatial_gate * rgb_delta
        return fused + self.refine_scale * (self.reconstruct(fused) - fused)


class _EdgeDominantInteraction(nn.Module):
    """Joint residual interaction on partial edge/RGB channels."""

    def __init__(self, channels, expansion=0.5):
        super().__init__()
        hidden = max(int(channels * 2 * expansion), 16)
        self.body = nn.Sequential(
            Conv(channels * 2, hidden, 1),
            Conv(hidden, hidden, 3),
            Conv(hidden, channels * 2, 1, act=False),
        )
        nn.init.constant_(self.body[-1].bn.weight, 0.25)
        nn.init.zeros_(self.body[-1].bn.bias)

    def forward(self, edge, rgb):
        edge_delta, rgb_delta = self.body(torch.cat((edge, rgb), dim=1)).chunk(2, dim=1)
        return edge + edge_delta, rgb + rgb_delta


class EdgeDominantCSPFusion(nn.Module):
    """Edge-dominant CSP-style RGB-assisted fusion.

    Edge is aligned to the output width and kept as the explicit output anchor.
    Only a configurable channel subset interacts with RGB. The preserved Edge
    channels and all interaction states are aggregated as a residual correction
    to the full Edge anchor.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        edge_preserve_ratio=0.65,
        num_blocks=1,
        expansion=0.5,
        mix_max_scale=0.75,
        mix_scale_init=0.25,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"EdgeDominantCSPFusion expects two input channel values, got {inc}.")
        if not 0.0 < edge_preserve_ratio < 1.0:
            raise ValueError(f"edge_preserve_ratio must be in (0, 1), got {edge_preserve_ratio}.")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}.")
        if mix_max_scale <= 0:
            raise ValueError(f"mix_max_scale must be positive, got {mix_max_scale}.")
        if not 0.0 <= mix_scale_init < mix_max_scale:
            raise ValueError(f"mix_scale_init must be in [0, mix_max_scale), got {mix_scale_init}.")

        c_rgb, c_edge = inc
        ouc = int(ouc or c_edge)
        preserve_channels = int(round(ouc * edge_preserve_ratio))
        preserve_channels = min(max(preserve_channels, 1), ouc - 1)
        interact_channels = ouc - preserve_channels

        self.rgb_align = Conv(c_rgb, ouc, 1)
        self.edge_align = nn.Identity() if c_edge == ouc else Conv(c_edge, ouc, 1)
        self.preserve_channels = preserve_channels
        self.interact_channels = interact_channels

        self.interactions = nn.ModuleList(
            _EdgeDominantInteraction(interact_channels, expansion) for _ in range(num_blocks)
        )

        aggregate_channels = preserve_channels + 2 * (num_blocks + 1) * interact_channels
        self.merge = Conv(aggregate_channels, ouc, 1, act=False)
        self.reconstruct = _ResidualReconstruct(ouc, expansion)

        self.mix_max_scale = float(mix_max_scale)
        mix_ratio = float(mix_scale_init) / self.mix_max_scale
        self.mix_scale_param = nn.Parameter(torch.tensor(math.atanh(mix_ratio), dtype=torch.float32))

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("EdgeDominantCSPFusion expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            rgb = F.interpolate(rgb, size=edge.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)
        edge_anchor = edge

        edge_keep, edge_mix = torch.split(edge, (self.preserve_channels, self.interact_channels), dim=1)
        _, rgb_mix = torch.split(rgb, (self.preserve_channels, self.interact_channels), dim=1)

        states = [edge_keep, edge_mix, rgb_mix]
        for block in self.interactions:
            edge_mix, rgb_mix = block(edge_mix, rgb_mix)
            states.extend((edge_mix, rgb_mix))

        correction = self.merge(torch.cat(states, dim=1))
        mix_scale = self.mix_max_scale * torch.tanh(self.mix_scale_param)
        fused = edge_anchor + mix_scale * correction
        return self.reconstruct(fused)


class DCCRFusion(nn.Module):
    """Dual-complementary concat reconstruction fusion.

    DCCR keeps the strongest part of the baseline, full RGB+Edge concatenation,
    but replaces C3k2 with a lightweight CSP_MSDWResV2 reconstruction path. A
    narrow complement branch models inter-modal difference and agreement, while
    the Edge branch remains a direct additive anchor.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        shared_blocks=1,
        comp_blocks=0,
        expansion=0.5,
        partial_ratio=0.5,
        reduction=8,
        edge_max_scale=0.35,
        edge_scale_init=0.10,
        comp_max_scale=0.20,
        comp_scale_init=0.05,
        gamma_init=0.10,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"DCCRFusion expects two input channel values, got {inc}.")
        if shared_blocks < 1 or comp_blocks < 0:
            raise ValueError("shared_blocks must be positive and comp_blocks must be non-negative.")
        if not 0.0 < expansion <= 1.0:
            raise ValueError(f"expansion must be in (0, 1], got {expansion}.")
        if not 0.0 < partial_ratio <= 1.0:
            raise ValueError(f"partial_ratio must be in (0, 1], got {partial_ratio}.")
        if edge_max_scale <= 0 or comp_max_scale <= 0:
            raise ValueError("edge_max_scale and comp_max_scale must be positive.")
        if not 0.0 <= edge_scale_init < edge_max_scale:
            raise ValueError(f"edge_scale_init must be in [0, edge_max_scale), got {edge_scale_init}.")
        if not 0.0 <= comp_scale_init < comp_max_scale:
            raise ValueError(f"comp_scale_init must be in [0, comp_max_scale), got {comp_scale_init}.")

        c_rgb, c_edge = inc
        ouc = int(ouc or c_edge)
        comp_channels = max(int(ouc * min(float(partial_ratio), 0.5)), 16)
        gate_hidden = max(ouc // reduction, 16)

        self.rgb_align = Conv(c_rgb, ouc, 1)
        self.edge_align = nn.Identity() if c_edge == ouc else Conv(c_edge, ouc, 1)

        self.concat_reduce = Conv(ouc * 2, ouc, 1)
        self.shared_reconstruct = CSP_MSDWResV2(
            ouc,
            ouc,
            n=shared_blocks,
            shortcut=True,
            e=expansion,
            partial_ratio=partial_ratio,
            reduction=reduction,
            gamma_init=gamma_init,
        )

        self.comp_reduce = Conv(ouc * 2, comp_channels, 1)
        self.comp_blocks = (
            nn.Sequential(
                *(
                    MSDWResUnitV2(
                        comp_channels,
                        partial_ratio=min(partial_ratio, 0.5),
                        reduction=reduction,
                        gamma_init=gamma_init,
                        shortcut=True,
                    )
                    for _ in range(comp_blocks)
                )
            )
            if comp_blocks > 0
            else nn.Identity()
        )
        self.comp_out = Conv(comp_channels, ouc, 1, act=False)

        self.comp_gate = nn.Sequential(
            Conv(ouc * 3, gate_hidden, 1),
            Conv(gate_hidden, gate_hidden, 3, g=gate_hidden),
            nn.Conv2d(gate_hidden, ouc, 1, bias=True),
        )
        nn.init.zeros_(self.comp_gate[-1].weight)
        nn.init.zeros_(self.comp_gate[-1].bias)

        self.edge_max_scale = float(edge_max_scale)
        self.comp_max_scale = float(comp_max_scale)
        edge_ratio = float(edge_scale_init) / self.edge_max_scale
        comp_ratio = float(comp_scale_init) / self.comp_max_scale
        self.edge_scale_param = nn.Parameter(torch.tensor(math.atanh(edge_ratio), dtype=torch.float32))
        self.comp_scale_param = nn.Parameter(torch.tensor(math.atanh(comp_ratio), dtype=torch.float32))

        self.out_norm = nn.BatchNorm2d(ouc)
        self.out_act = nn.SiLU(inplace=True)

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("DCCRFusion expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            rgb = F.interpolate(rgb, size=edge.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)

        shared = self.concat_reduce(torch.cat((edge, rgb), dim=1))
        shared = self.shared_reconstruct(shared)

        diff = (edge - rgb).abs()
        prod = edge * rgb
        comp = self.comp_reduce(torch.cat((diff, prod), dim=1))
        comp = self.comp_out(self.comp_blocks(comp))

        gate = torch.sigmoid(self.comp_gate(torch.cat((shared, comp, edge), dim=1)))
        edge_scale = self.edge_max_scale * torch.tanh(self.edge_scale_param)
        comp_scale = self.comp_max_scale * torch.tanh(self.comp_scale_param)
        out = shared + edge_scale * edge + comp_scale * gate * comp
        return self.out_act(self.out_norm(out))


class ERCFusion(nn.Module):
    """Edge residual calibrated C3k2 fusion.

    ERC keeps the baseline fusion path intact: raw Edge and RGB features are
    concatenated and reconstructed by the native C3k2 block. A bounded Edge
    residual is added after reconstruction so the stronger Edge modality keeps a
    direct path without introducing modality competition.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        num_blocks=2,
        c3k=False,
        expansion=0.5,
        edge_max_scale=0.25,
        edge_scale_init=0.10,
        gate_reduction=8,
        use_confidence=True,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"ERCFusion expects two input channel values, got {inc}.")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}.")
        if not 0.0 < expansion <= 1.0:
            raise ValueError(f"expansion must be in (0, 1], got {expansion}.")
        if edge_max_scale <= 0:
            raise ValueError(f"edge_max_scale must be positive, got {edge_max_scale}.")
        if not 0.0 <= edge_scale_init < edge_max_scale:
            raise ValueError(f"edge_scale_init must be in [0, edge_max_scale), got {edge_scale_init}.")

        c_rgb, c_edge = inc
        ouc = int(ouc or c_edge)
        self.fuse = C3k2(c_rgb + c_edge, ouc, n=num_blocks, c3k=c3k, e=expansion)
        self.edge_proj = nn.Identity() if c_edge == ouc else Conv(c_edge, ouc, 1)
        self.use_confidence = bool(use_confidence)

        if self.use_confidence:
            hidden = max(ouc // gate_reduction, 16)
            self.edge_confidence = nn.Sequential(
                Conv(ouc, hidden, 1),
                nn.Conv2d(hidden, 1, 1, bias=True),
            )
            nn.init.zeros_(self.edge_confidence[-1].weight)
            nn.init.zeros_(self.edge_confidence[-1].bias)
        else:
            self.edge_confidence = None

        self.edge_max_scale = float(edge_max_scale)
        edge_ratio = float(edge_scale_init) / self.edge_max_scale
        self.edge_scale_param = nn.Parameter(torch.tensor(math.atanh(edge_ratio), dtype=torch.float32))

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("ERCFusion expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            rgb = F.interpolate(rgb, size=edge.shape[-2:], mode="bilinear", align_corners=False)

        fused = self.fuse(torch.cat((edge, rgb), dim=1))
        edge_anchor = self.edge_proj(edge)
        if self.edge_confidence is not None:
            confidence = 0.5 + torch.sigmoid(self.edge_confidence(edge_anchor))
            edge_anchor = confidence * edge_anchor

        edge_scale = self.edge_max_scale * torch.tanh(self.edge_scale_param)
        return fused + edge_scale * edge_anchor


__all__ = ("EdgeAnchoredRGBFusion", "EdgeDominantCSPFusion", "DCCRFusion", "ERCFusion")
