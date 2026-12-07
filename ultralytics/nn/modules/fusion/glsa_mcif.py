"""GLSA + MCIF-style fusion blocks for RGB-Edge feature filtering.

The original MCIF idea was designed for RGB-IR, where both modalities carry
semantic image content. For RGB-Edge, edge features are treated as structural
guidance: RGB provides semantic constraints, while edge contributes reliable
object-boundary cues.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv

__all__ = (
    "GLSA",
    "MCIF",
    "EdgeResidualCalibratedConcat",
    "EdgeGuidedMCIFConcat",
    "GLSAMCIFConcat",
    "RGBEdgeGLSAMCIFFusion",
)


def _unpack_pair(x1: torch.Tensor | Sequence[torch.Tensor], x2: torch.Tensor | None = None):
    if x2 is not None:
        return x1, x2
    if isinstance(x1, (list, tuple)) and len(x1) == 2:
        return x1[0], x1[1]
    raise ValueError("EdgeGuidedMCIFConcat expects two feature maps")


class GLSA(nn.Module):
    """Global-local synergistic attention for one feature map.

    Returns:
        enhanced feature and attention map, both shaped [B, C, H, W].
    """

    def __init__(self, channels: int, reduction: int = 4, local_kernel: int = 3):
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        if reduction <= 0:
            raise ValueError(f"reduction must be positive, got {reduction}")
        if local_kernel % 2 == 0:
            raise ValueError(f"local_kernel must be odd, got {local_kernel}")

        hidden = max(channels // reduction, 1)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
        )
        # Lightweight local branch: DSC = depthwise 3x3 + pointwise 1x1.
        self.local_gate = nn.Sequential(
            nn.Conv2d(channels, channels, local_kernel, padding=local_kernel // 2, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=True),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, 3, padding=1, bias=False),
            nn.BatchNorm2d(1),
        )
        self.mix = nn.Conv2d(channels, channels, 1, bias=True)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(x, torch.Tensor) or x.ndim != 4:
            raise ValueError(f"GLSA expects a 4D tensor [B,C,H,W], got {type(x)} ndim={getattr(x, 'ndim', None)}")

        channel_att = self.channel_gate(x)
        local_att = self.local_gate(x)
        spatial_seed = torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), dim=1)
        spatial_att = self.spatial_gate(spatial_seed)
        att = self.act(self.mix(channel_att + local_att + spatial_att))
        return x * att + x, att


class MCIF(nn.Module):
    """Multimodal complementary information filter.

    The complementary weights follow:
        P_ir = tanh(lambda * Att_ir * (1 - Att_rgb))
        P_rgb = tanh(lambda * Att_rgb * (1 - Att_ir))
    """

    def __init__(self, lambda_scale: float = 2.0):
        super().__init__()
        if lambda_scale <= 0:
            raise ValueError(f"lambda_scale must be positive, got {lambda_scale}")
        self.lambda_scale = float(lambda_scale)

    def forward(
        self,
        rgb: torch.Tensor,
        ir: torch.Tensor,
        att_rgb: torch.Tensor,
        att_ir: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if rgb.shape != ir.shape:
            raise ValueError(f"MCIF expects aligned feature shapes, got rgb={rgb.shape}, ir={ir.shape}")
        if att_rgb.shape != rgb.shape or att_ir.shape != ir.shape:
            raise ValueError(
                f"MCIF attention shapes must match features, got rgb={rgb.shape}, ir={ir.shape}, "
                f"att_rgb={att_rgb.shape}, att_ir={att_ir.shape}"
            )

        pc_ir = torch.tanh(self.lambda_scale * att_ir * (1.0 - att_rgb))
        pc_rgb = torch.tanh(self.lambda_scale * att_rgb * (1.0 - att_ir))
        ir_ci = ir * pc_ir
        rgb_ci = rgb * pc_rgb
        return rgb_ci, ir_ci, pc_rgb, pc_ir


class EdgeResidualCalibratedConcat(nn.Module):
    """Baseline-preserving residual calibration for RGB+Edge concatenation.

    The raw RGB and Edge features keep an identity path. Cross-modal difference
    and agreement are computed only after two learned projections map the
    modalities into a shared low-dimensional latent space. A bounded residual
    then calibrates the Edge feature before the usual 2C concatenation.

    With ``scale_init=0`` the module is exactly equivalent to a plain
    ``torch.cat((rgb, edge), dim=1)`` at initialization, allowing the following
    CSP block to retain the behavior of the strong concat baseline.

    Args:
        inc: Input channels as [c_rgb, c_edge].
        latent_ratio: Width of the shared interaction space relative to the
            smaller input width.
        max_scale: Maximum absolute residual strength.
        scale_init: Initial residual strength; must satisfy
            ``abs(scale_init) < max_scale``.
        kernel_size: Depthwise kernel used by the correction branch.
        reduction: Reduction ratio of the channel-quality gate.

    Output:
        cat([rgb, calibrated_edge], dim=1), shaped [B, c_rgb+c_edge, H, W].
    """

    def __init__(
        self,
        inc: Sequence[int] | int,
        latent_ratio: float = 0.25,
        max_scale: float = 0.15,
        scale_init: float = 0.0,
        kernel_size: int = 3,
        reduction: int = 8,
    ):
        super().__init__()
        if isinstance(inc, int):
            c_rgb = c_edge = int(inc)
        else:
            if len(inc) != 2:
                raise ValueError(f"inc must be int or [c_rgb, c_edge], got {inc}")
            c_rgb, c_edge = int(inc[0]), int(inc[1])
        if c_rgb <= 0 or c_edge <= 0:
            raise ValueError(f"input channels must be positive, got inc={inc}")
        if not 0.0 < latent_ratio <= 1.0:
            raise ValueError(f"latent_ratio must be in (0, 1], got {latent_ratio}")
        if max_scale <= 0.0:
            raise ValueError(f"max_scale must be positive, got {max_scale}")
        if abs(scale_init) >= max_scale:
            raise ValueError(f"abs(scale_init) must be smaller than max_scale, got {scale_init} vs {max_scale}")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd number, got {kernel_size}")
        if reduction <= 0:
            raise ValueError(f"reduction must be positive, got {reduction}")

        latent = max(int(min(c_rgb, c_edge) * latent_ratio), 8)
        gate_hidden = max(c_edge // reduction, 8)

        # Separate projections learn a common channel basis before any
        # element-wise cross-modal operation is performed.
        self.rgb_proj = Conv(c_rgb, latent, 1, 1)
        self.edge_proj = Conv(c_edge, latent, 1, 1)

        self.correction = nn.Sequential(
            Conv(latent * 3, latent, 1, 1),
            nn.Conv2d(
                latent,
                latent,
                kernel_size,
                padding=kernel_size // 2,
                groups=latent,
                bias=False,
            ),
            nn.BatchNorm2d(latent),
            nn.SiLU(inplace=True),
            nn.Conv2d(latent, c_edge, 1, bias=False),
        )
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(latent * 3, gate_hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_hidden, c_edge, 1, bias=True),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(4, 1, 7, padding=3, bias=True),
            nn.Sigmoid(),
        )

        self.max_scale = float(max_scale)
        scale_ratio = float(scale_init) / self.max_scale
        self.scale_param = nn.Parameter(torch.tensor(math.atanh(scale_ratio), dtype=torch.float32))

    def forward(self, x1: torch.Tensor | Sequence[torch.Tensor], x2: torch.Tensor | None = None) -> torch.Tensor:
        rgb, edge = _unpack_pair(x1, x2)
        if not isinstance(rgb, torch.Tensor) or not isinstance(edge, torch.Tensor):
            raise ValueError("EdgeResidualCalibratedConcat inputs must be torch tensors")
        if rgb.ndim != 4 or edge.ndim != 4:
            raise ValueError(
                f"EdgeResidualCalibratedConcat expects 4D inputs, got rgb={rgb.shape}, edge={edge.shape}"
            )
        if rgb.shape[0] != edge.shape[0] or rgb.shape[-2:] != edge.shape[-2:]:
            raise ValueError(f"RGB/Edge batch and spatial shapes must match, got rgb={rgb.shape}, edge={edge.shape}")

        rgb_latent = self.rgb_proj(rgb)
        edge_latent = self.edge_proj(edge)
        difference = torch.abs(rgb_latent - edge_latent)
        agreement = rgb_latent * edge_latent
        interaction = torch.cat((edge_latent, difference, agreement), dim=1)

        correction = self.correction(interaction)
        channel_gate = self.channel_gate(interaction)
        spatial_seed = torch.cat(
            (
                edge_latent.mean(1, keepdim=True),
                edge_latent.amax(1, keepdim=True),
                difference.mean(1, keepdim=True),
                difference.amax(1, keepdim=True),
            ),
            dim=1,
        )
        quality_gate = channel_gate * self.spatial_gate(spatial_seed)
        residual_scale = self.max_scale * torch.tanh(self.scale_param)
        calibrated_edge = edge + residual_scale * quality_gate * correction

        return torch.cat((rgb, calibrated_edge), dim=1)


class EdgeGuidedMCIFConcat(nn.Module):
    """RGB-guided MCIF variant for RGB+Edge fusion.

    Args:
        inc: Input channels as [c_rgb, c_edge].
        reduction: Channel reduction ratio used in GLSA.
        lambda_scale: MCIF scale factor, lambda in the complementary formula.
        local_kernel: Local-context kernel for GLSA depthwise convolution.
        edge_gain: Strength of the learned semantic enhancement applied to
            the edge branch.

    Output:
        cat([rgb_att, edge_ci, edge_diff], dim=1), shaped [B, 3*C, H, W].

    The three output groups represent RGB semantics, gated edge structure, and
    inter-modal discrepancy. This avoids duplicating the RGB branch while
    preserving the existing 3*C interface.
    """

    def __init__(
        self,
        inc: Sequence[int] | int,
        reduction: int = 4,
        lambda_scale: float = 2.0,
        local_kernel: int = 3,
        edge_gain: float = 0.5,
    ):
        super().__init__()
        if isinstance(inc, int):
            c_rgb = c_edge = int(inc)
        else:
            if len(inc) != 2:
                raise ValueError(f"inc must be int or [c_rgb, c_edge], got {inc}")
            c_rgb, c_edge = int(inc[0]), int(inc[1])
        if c_rgb <= 0 or c_edge <= 0:
            raise ValueError(f"input channels must be positive, got inc={inc}")
        if edge_gain < 0:
            raise ValueError(f"edge_gain must be non-negative, got {edge_gain}")

        self.channels = c_rgb
        # Keep the gain on the edge stream only; it must not create a second
        # RGB copy as in the previous implementation.
        self.edge_gain = float(edge_gain)
        self.rgb_align = nn.Identity()
        self.edge_align = nn.Identity() if c_edge == c_rgb else Conv(c_edge, c_rgb, 1, 1)
        self.glsa_rgb = GLSA(c_rgb, reduction=reduction, local_kernel=local_kernel)
        self.glsa_edge = GLSA(c_rgb, reduction=reduction, local_kernel=local_kernel)
        self.lambda_scale = float(lambda_scale)
        self.edge_semantic_gate = nn.Sequential(
            Conv(c_rgb * 3, c_rgb, 3, 1),
            nn.Conv2d(c_rgb, c_rgb, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x1: torch.Tensor | Sequence[torch.Tensor], x2: torch.Tensor | None = None) -> torch.Tensor:
        rgb, edge = _unpack_pair(x1, x2)
        if not isinstance(rgb, torch.Tensor) or not isinstance(edge, torch.Tensor):
            raise ValueError("EdgeGuidedMCIFConcat inputs must be torch tensors")
        if rgb.ndim != 4 or edge.ndim != 4:
            raise ValueError(f"EdgeGuidedMCIFConcat expects 4D inputs, got rgb={rgb.shape}, edge={edge.shape}")
        if rgb.shape[0] != edge.shape[0] or rgb.shape[-2:] != edge.shape[-2:]:
            raise ValueError(f"RGB/Edge batch and spatial shapes must match, got rgb={rgb.shape}, edge={edge.shape}")

        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)
        rgb_att, att_rgb = self.glsa_rgb(rgb)
        edge_att, att_edge = self.glsa_edge(edge)

        edge_context = self.edge_semantic_gate(torch.cat((rgb_att, att_rgb, att_edge), dim=1))
        # att_edge and edge_context are already bounded to [0, 1]. A sigmoid
        # gate avoids the excessive suppression caused by applying tanh here.
        edge_weight = torch.sigmoid(self.lambda_scale * att_edge * edge_context)
        edge_ci = edge_att * (1.0 + self.edge_gain * edge_weight)
        edge_diff = torch.abs(edge_att - rgb_att)

        return torch.cat((rgb_att, edge_ci, edge_diff), dim=1)


class _AxisGlobalLocalAttention(nn.Module):
    """GLSA implementation following Eqs. (1)-(6) of the ADMPF paper."""

    def __init__(self, channels: int):
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        self.height_context = nn.Sequential(
            nn.Conv2d(channels, channels, (1, 3), padding=(0, 1), groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.width_context = nn.Sequential(
            nn.Conv2d(channels, channels, (3, 1), padding=(1, 0), groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.channel_spatial = nn.Sequential(
            nn.Conv2d(2, 1, 3, padding=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        # DSC(3x3, 1x1) in Eq. (5).
        self.context_mix = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(x, torch.Tensor) or x.ndim != 4:
            raise ValueError(f"GLSA expects BCHW input, got {getattr(x, 'shape', None)}")
        # Average aggregation along H and W, followed by the orthogonal
        # 1x3/3x1 local kernels and broadcasting from the paper.
        context_h = self.height_context(x.mean(dim=2, keepdim=True)).expand_as(x)
        context_w = self.width_context(x.mean(dim=3, keepdim=True)).expand_as(x)
        spatial_seed = torch.cat((x.amax(dim=1, keepdim=True), x.mean(dim=1, keepdim=True)), dim=1)
        spatial = self.channel_spatial(spatial_seed).expand_as(x)
        attention = self.context_mix(context_h * context_w * spatial)
        return x * attention, attention


class _ProgressiveFusionBlock(nn.Module):
    """Lightweight dual-residual fusion block corresponding to Eqs. (9)-(10)."""

    def __init__(self, channels: int):
        super().__init__()
        self.merge = Conv(2 * channels, channels, 1, 1, act=False)
        # The paper uses a residual 3x3 convolution. A depthwise-separable
        # implementation retains that local residual role for YOLO11n.
        self.local = nn.Sequential(
            Conv(channels, channels, 3, 1, g=channels),
            Conv(channels, channels, 1, 1, act=False),
        )

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if left.shape != right.shape:
            raise ValueError(f"progressive fusion inputs must match, got {left.shape} and {right.shape}")
        preliminary = self.merge(torch.cat((left, right), dim=1)) + left + right
        return preliminary + self.local(preliminary)


class RGBEdgeGLSAMCIFFusion(nn.Module):
    """RGB+Edge adaptation of the paper's GLSA+MCIF+MPFN fusion.

    The original RGB-IR MCIF regards high IR attention with low RGB attention
    as useful complementary information. That assumption is unsafe for an Edge
    modality because background contours often have exactly that pattern. Here
    Edge information must be supported by RGB semantic attention, while RGB
    complementary information retains the original ``Att_rgb*(1-Att_edge)``
    form. The paper's two-branch progressive fusion topology is preserved.

    Inputs:
        ``[rgb_feature, edge_feature]`` at the same P4 or P5 scale.
    Output:
        One fused feature map with ``ouc`` channels, replacing
        ``Concat + CSP_MSDWResV2`` at that scale.
    """

    is_rgb_edge_glsa_mcif = True

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        level: str = "p4",
        lambda_scale: float = 2.0,
        edge_support_floor: float | None = None,
    ):
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 2:
            raise ValueError(f"RGBEdgeGLSAMCIFFusion expects [RGB, Edge] channels, got {inc}")
        c_rgb, c_edge = (int(c) for c in inc)
        ouc = int(ouc)
        level = str(level).lower()
        if min(c_rgb, c_edge, ouc) <= 0:
            raise ValueError(f"channels must be positive, got inc={inc}, ouc={ouc}")
        if level not in {"p4", "p5"}:
            raise ValueError(f"level must be 'p4' or 'p5', got {level}")
        if lambda_scale <= 0.0:
            raise ValueError(f"lambda_scale must be positive, got {lambda_scale}")
        if edge_support_floor is None:
            edge_support_floor = 0.25 if level == "p4" else 0.10
        if not 0.0 <= edge_support_floor <= 1.0:
            raise ValueError(f"edge_support_floor must be in [0,1], got {edge_support_floor}")

        self.level = level
        self.lambda_scale = float(lambda_scale)
        self.edge_support_floor = float(edge_support_floor)
        self.rgb_align = nn.Identity() if c_rgb == ouc else Conv(c_rgb, ouc, 1, 1)
        self.edge_align = nn.Identity() if c_edge == ouc else Conv(c_edge, ouc, 1, 1)
        self.glsa_rgb = _AxisGlobalLocalAttention(ouc)
        self.glsa_edge = _AxisGlobalLocalAttention(ouc)

        # Normal-information branch, complementary-information branch, then
        # the second-stage binary-tree fusion from Eqs. (17)-(19).
        self.normal_fusion = _ProgressiveFusionBlock(ouc)
        self.complement_fusion = _ProgressiveFusionBlock(ouc)
        self.progressive_fusion = _ProgressiveFusionBlock(ouc)
        self.final_refine = nn.Sequential(
            Conv(ouc, ouc, 3, 1, g=ouc),
            Conv(ouc, ouc, 1, 1, act=False),
        )

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("RGBEdgeGLSAMCIFFusion expects [rgb_feature, edge_feature]")
        rgb, edge = x
        if any(not isinstance(t, torch.Tensor) or t.ndim != 4 for t in x):
            raise ValueError(f"RGBEdgeGLSAMCIFFusion expects two BCHW tensors, got {[getattr(t, 'shape', None) for t in x]}")
        if rgb.shape[0] != edge.shape[0] or rgb.shape[-2:] != edge.shape[-2:]:
            raise ValueError(f"RGB/Edge batch and spatial shapes must match, got {rgb.shape} and {edge.shape}")

        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)
        rgb_attended, att_rgb = self.glsa_rgb(rgb)
        edge_attended, att_edge = self.glsa_edge(edge)

        # RGB-supported Edge filtering: unlike IR, an Edge response in an RGB
        # low-attention region is more likely clutter than useful complement.
        edge_support = self.edge_support_floor + (1.0 - self.edge_support_floor) * att_rgb
        edge_attended = edge_attended * edge_support

        pc_rgb = torch.tanh(self.lambda_scale * att_rgb * (1.0 - att_edge))
        pc_edge = torch.tanh(self.lambda_scale * att_edge * edge_support)
        rgb_complement = rgb * pc_rgb
        edge_complement = edge * pc_edge

        normal = self.normal_fusion(rgb_attended, edge_attended)
        complement = self.complement_fusion(rgb_complement, edge_complement)
        fused = self.progressive_fusion(normal, complement)
        return fused + self.final_refine(fused)


class GLSAMCIFConcat(EdgeGuidedMCIFConcat):
    """Backward-compatible name for the RGB+Edge guided MCIF concat block."""
