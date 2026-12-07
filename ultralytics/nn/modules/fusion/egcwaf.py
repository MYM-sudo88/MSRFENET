import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv


class EGCWAF(nn.Module):
    """Edge-guided cross-modal weighted attention fusion.

    The RGB branch keeps the semantic main path, while the edge branch provides
    gated residual corrections. A compact refinement block is included so this
    module can be used directly before the neck without an extra C3k2/C2PSA.
    """

    def __init__(self, inc, ouc=None, reduction=8, refine_ratio=0.375):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]

        c_rgb, c_edge = inc
        ouc = ouc or c_rgb
        hidden = max(ouc // reduction, 8)
        refine_hidden = max(int(ouc * refine_ratio), 16)

        self.rgb_align = Conv(c_rgb, ouc, 1)
        self.edge_align = Conv(c_edge, ouc, 1)

        # Edge is an auxiliary correction, not a competitor to RGB semantics.
        self.channel_gate = nn.Sequential(
            nn.Conv2d(ouc * 3, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, ouc, 1, bias=True),
            nn.Sigmoid(),
        )

        self.spatial_gate = nn.Sequential(
            nn.Conv2d(4, 1, 7, padding=3, bias=True),
            nn.Sigmoid(),
        )

        self.edge_prior = nn.Sequential(
            nn.Conv2d(3, 1, 7, padding=3, bias=True),
            nn.Sigmoid(),
        )

        # Compact post-fusion refinement replaces the removed C3k2/C2PSA.
        self.refine = nn.Sequential(
            Conv(ouc * 4, refine_hidden, 1),
            Conv(refine_hidden, refine_hidden, 3),
            Conv(refine_hidden, ouc, 1, act=False),
        )
        self.out_proj = Conv(ouc, ouc, 1)

        self.edge_scale = nn.Parameter(torch.tensor(0.1))
        self.refine_scale = nn.Parameter(torch.tensor(0.1))
        self.comp_scale = nn.Parameter(torch.tensor(0.05))

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("EGCWAF expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)

        diff = torch.abs(rgb - edge)
        prod = rgb * edge
        delta = edge - rgb

        ch = torch.cat(
            [
                F.adaptive_avg_pool2d(rgb, 1),
                F.adaptive_avg_pool2d(edge, 1),
                F.adaptive_avg_pool2d(diff, 1),
            ],
            dim=1,
        )
        ch_gate = self.channel_gate(ch)

        rgb_avg = rgb.mean(dim=1, keepdim=True)
        edge_avg = edge.mean(dim=1, keepdim=True)
        edge_max = edge.amax(dim=1, keepdim=True)
        diff_avg = diff.mean(dim=1, keepdim=True)

        sp_gate = self.spatial_gate(torch.cat([rgb_avg, edge_avg, edge_max, diff_avg], dim=1))
        edge_prior = self.edge_prior(torch.cat([edge_avg, edge_max, diff_avg], dim=1))

        edge_gate = ch_gate * sp_gate
        base = rgb + self.edge_scale * edge_gate * delta

        mix = torch.cat([rgb, edge_gate * edge, diff, prod], dim=1)
        refined = self.refine(mix)
        out = base + self.refine_scale * refined + self.comp_scale * edge_prior * diff
        return self.out_proj(out)


class EGCWAF_Lite(nn.Module):
    """Light edge-guided residual fusion for use with enhanced backbones.

    This variant is intentionally weaker than EGCWAF. It keeps the RGB feature
    as the semantic main path and lets the edge branch provide only a gated
    residual correction. There is no post-fusion refinement block, so it is less
    likely to duplicate multi-scale feature extraction modules such as
    CSP_MSDWResV2.
    """

    def __init__(self, inc, ouc=None, reduction=8, edge_scale_init=0.03, comp_scale_init=0.0):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]

        c_rgb, c_edge = inc
        ouc = ouc or c_rgb
        hidden = max(ouc // reduction, 8)

        self.rgb_align = nn.Identity() if c_rgb == ouc else Conv(c_rgb, ouc, 1)
        self.edge_align = nn.Identity() if c_edge == ouc else Conv(c_edge, ouc, 1)

        self.channel_gate = nn.Sequential(
            nn.Conv2d(ouc * 3, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, ouc, 1, bias=True),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(4, 1, 7, padding=3, bias=True),
            nn.Sigmoid(),
        )
        self.edge_prior = nn.Sequential(
            nn.Conv2d(3, 1, 7, padding=3, bias=True),
            nn.Sigmoid(),
        )

        self.edge_scale = nn.Parameter(torch.tensor(float(edge_scale_init)))
        self.comp_scale = nn.Parameter(torch.tensor(float(comp_scale_init)))

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("EGCWAF_Lite expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)

        diff = torch.abs(rgb - edge)
        delta = edge - rgb

        ch = torch.cat(
            [
                F.adaptive_avg_pool2d(rgb, 1),
                F.adaptive_avg_pool2d(edge, 1),
                F.adaptive_avg_pool2d(diff, 1),
            ],
            dim=1,
        )
        ch_gate = self.channel_gate(ch)

        rgb_avg = rgb.mean(dim=1, keepdim=True)
        edge_avg = edge.mean(dim=1, keepdim=True)
        edge_max = edge.amax(dim=1, keepdim=True)
        diff_avg = diff.mean(dim=1, keepdim=True)

        sp_gate = self.spatial_gate(torch.cat([rgb_avg, edge_avg, edge_max, diff_avg], dim=1))
        edge_prior = self.edge_prior(torch.cat([edge_avg, edge_max, diff_avg], dim=1))

        edge_gate = ch_gate * sp_gate
        correction = edge_gate * delta
        return rgb + self.edge_scale * correction + self.comp_scale * edge_prior * diff


class _DifferentialFeatureEnhance(nn.Module):
    """Channel-level differential enhancement inspired by DEGF-style DFE."""

    def __init__(self, channels, init=0.0, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gamma_rgb = nn.Parameter(torch.full((1, channels, 1, 1), float(init)))
        self.beta_rgb = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma_edge = nn.Parameter(torch.full((1, channels, 1, 1), float(init)))
        self.beta_edge = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, rgb, edge):
        diff = torch.abs(rgb - edge)
        embed = torch.sqrt(torch.sum(diff * diff, dim=(2, 3), keepdim=True) + self.eps)
        norm = embed / torch.sqrt(torch.mean(embed * embed, dim=1, keepdim=True) + self.eps)

        rgb_gate = torch.tanh(self.gamma_rgb * norm + self.beta_rgb)
        edge_gate = torch.tanh(self.gamma_edge * norm + self.beta_edge)
        return rgb + rgb * rgb_gate, edge + edge * edge_gate


class _QualityAwareGate(nn.Module):
    """Self-supervised spatial quality gate with local/global context selection."""

    def __init__(self, channels, reduction=2):
        super().__init__()
        hidden = max(channels // reduction, 8)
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
        self.selector = nn.Sequential(
            nn.Conv2d(2, 2, 7, padding=3, bias=True),
            nn.Sigmoid(),
        )
        self.quality = nn.Sequential(
            Conv(hidden, hidden, 1),
            nn.Conv2d(hidden, 1, 7, padding=3, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        local = self.local(x)
        context = self.context(local)
        f1 = self.local_reduce(local)
        f2 = self.context_reduce(context)

        cat = torch.cat((f1, f2), dim=1)
        avg = cat.mean(dim=1, keepdim=True)
        max_v = cat.amax(dim=1, keepdim=True)
        mask = self.selector(torch.cat((avg, max_v), dim=1))

        selected = mask[:, 0:1] * f1 + mask[:, 1:2] * f2
        quality = self.quality(selected)
        return quality


class EGCWAF_GDFF(nn.Module):
    """EGCWAF variant with differential enhancement and quality-gated fusion.

    This module borrows the practical fusion strategy from DEGF-style designs:
    use inter-modal differences for feature enhancement, then use spatial
    quality gates to select reliable modality/common features. It is intended
    for cases where enhanced backbones such as CSP_MSDWRes change feature
    distributions and a fixed RGB-main fusion path becomes unstable.
    """

    def __init__(self, inc, ouc=None, reduction=8, fuse_scale_init=0.2, dfe_init=0.0):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]

        c_rgb, c_edge = inc
        ouc = ouc or c_rgb
        half = max(ouc // 2, 8)

        self.rgb_align = Conv(c_rgb, ouc, 1)
        self.edge_align = Conv(c_edge, ouc, 1)
        self.dfe = _DifferentialFeatureEnhance(ouc, init=dfe_init)

        self.rgb_reduce = Conv(ouc, half, 1)
        self.edge_reduce = Conv(ouc, half, 1)
        self.shared_refine = nn.Sequential(
            Conv(half * 2, ouc, 1),
            Conv(ouc, ouc, 3),
        )
        self.shared_split = Conv(ouc, half * 2, 1)

        q_reduction = max(reduction // 2, 2)
        self.rgb_quality = _QualityAwareGate(ouc, reduction=q_reduction)
        self.edge_quality = _QualityAwareGate(ouc, reduction=q_reduction)

        self.rgb_branch = Conv(half * 2, ouc, 1)
        self.edge_branch = Conv(half * 2, ouc, 1)
        self.common_branch = Conv(ouc, ouc, 1)
        self.out_proj = Conv(ouc * 3, ouc, 1, act=False)

        self.fuse_scale = nn.Parameter(torch.tensor(float(fuse_scale_init)))

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("EGCWAF_GDFF expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)
        rgb_enh, edge_enh = self.dfe(rgb, edge)

        rgb_half = self.rgb_reduce(rgb_enh)
        edge_half = self.edge_reduce(edge_enh)
        shared = self.shared_refine(torch.cat((rgb_half, edge_half), dim=1))
        shared_rgb, shared_edge = self.shared_split(shared).chunk(2, dim=1)

        rgb_q = self.rgb_quality(rgb_enh)
        edge_q = self.edge_quality(edge_enh)

        rgb_guided = self.rgb_branch(torch.cat((edge_q * shared_edge, (1.0 - edge_q) * rgb_half), dim=1))
        edge_guided = self.edge_branch(torch.cat((rgb_q * shared_rgb, (1.0 - rgb_q) * edge_half), dim=1))
        common = self.common_branch(shared)

        fused = self.out_proj(torch.cat((rgb_guided, edge_guided, common), dim=1))
        return rgb + self.fuse_scale * (fused - rgb)


class EGCWAF_BCR(nn.Module):
    """Boundary-calibrated residual fusion for RGB and edge features.

    The edge branch only predicts where RGB details should be emphasized. The
    injected content is extracted from the RGB high-frequency residual itself,
    so noisy edge responses cannot directly replace RGB semantic features.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        reduction=8,
        max_scale=0.2,
        scale_init=0.0,
        kernel_size=3,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"EGCWAF_BCR expects two input channel values, got {inc}.")
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size}.")
        if max_scale <= 0:
            raise ValueError(f"max_scale must be positive, got {max_scale}.")

        c_rgb, c_edge = inc
        ouc = ouc or c_rgb
        hidden = max(ouc // reduction, 8)

        # Keeping the RGB path unmodified is important for true identity initialization.
        self.rgb_align = nn.Identity() if c_rgb == ouc else Conv(c_rgb, ouc, 1)
        self.edge_align = Conv(c_edge, ouc, 1)
        self.kernel_size = int(kernel_size)
        self.max_scale = float(max_scale)

        self.channel_gate = nn.Sequential(
            nn.Conv2d(ouc * 3, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, ouc, 1, bias=True),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(5, 1, 7, padding=3, bias=True),
            nn.Sigmoid(),
        )

        # Neutral gates plus a zero residual scale make the initial module an identity map.
        nn.init.zeros_(self.channel_gate[2].weight)
        nn.init.zeros_(self.channel_gate[2].bias)
        nn.init.zeros_(self.spatial_gate[0].weight)
        nn.init.zeros_(self.spatial_gate[0].bias)

        ratio = max(min(float(scale_init) / self.max_scale, 0.999), -0.999)
        self.scale_param = nn.Parameter(torch.atanh(torch.tensor(ratio, dtype=torch.float32)))

    @staticmethod
    def _normalize_map(x, eps=1e-6):
        return x / (x.mean(dim=(2, 3), keepdim=True) + eps)

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("EGCWAF_BCR expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)

        rgb_low = F.avg_pool2d(rgb, self.kernel_size, stride=1, padding=self.kernel_size // 2)
        rgb_high = rgb - rgb_low

        edge_mag = edge.abs()
        high_mag = rgb_high.abs()
        edge_avg = self._normalize_map(edge_mag.mean(dim=1, keepdim=True))
        edge_max = self._normalize_map(edge_mag.amax(dim=1, keepdim=True))
        high_avg = self._normalize_map(high_mag.mean(dim=1, keepdim=True))
        high_max = self._normalize_map(high_mag.amax(dim=1, keepdim=True))
        agreement = edge_avg * high_avg

        spatial_gate = self.spatial_gate(
            torch.cat((edge_avg, edge_max, high_avg, high_max, agreement), dim=1)
        )
        channel_context = torch.cat(
            (
                F.adaptive_avg_pool2d(rgb.abs(), 1),
                F.adaptive_avg_pool2d(edge_mag, 1),
                F.adaptive_avg_pool2d(high_mag, 1),
            ),
            dim=1,
        )
        channel_gate = self.channel_gate(channel_context)

        scale = self.max_scale * torch.tanh(self.scale_param)
        return rgb + scale * spatial_gate * channel_gate * rgb_high


class _WindowCrossAttention(nn.Module):
    """Non-overlapping window cross-attention with relative position bias."""

    def __init__(self, channels, num_heads, window_size):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads}).")

        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.window_size = int(window_size)
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.k_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.v_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.out_proj = nn.Conv2d(channels, channels, 1, bias=False)

        table_size = (2 * self.window_size - 1) ** 2
        self.relative_position_bias_table = nn.Parameter(torch.zeros(table_size, num_heads))

        coords = torch.arange(self.window_size)
        coords = torch.stack(torch.meshgrid(coords, coords, indexing="ij"))
        coords_flat = torch.flatten(coords, 1)
        relative_coords = coords_flat[:, :, None] - coords_flat[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size - 1
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index, persistent=False)

    def _partition(self, x):
        b, c, h, w = x.shape
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        x = F.pad(x, (0, pad_w, 0, pad_h))
        hp, wp = h + pad_h, w + pad_w
        x = x.view(b, c, hp // ws, ws, wp // ws, ws)
        x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
        return x.view(-1, ws * ws, c), (b, h, w, hp, wp)

    def _reverse(self, x, shape):
        b, h, w, hp, wp = shape
        ws = self.window_size
        x = x.view(b, hp // ws, wp // ws, ws, ws, self.channels)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.view(b, self.channels, hp, wp)[:, :, :h, :w]

    def _valid_key_mask(self, shape, device):
        b, h, w, hp, wp = shape
        ws = self.window_size
        valid = torch.ones((b, 1, h, w), device=device)
        valid = F.pad(valid, (0, wp - w, 0, hp - h), value=0.0)
        valid = valid.view(b, 1, hp // ws, ws, wp // ws, ws)
        valid = valid.permute(0, 2, 4, 3, 5, 1).reshape(-1, ws * ws)
        return valid > 0.5

    def forward(self, query, context):
        q, shape = self._partition(self.q_proj(query))
        k, _ = self._partition(self.k_proj(context))
        v, _ = self._partition(self.v_proj(context))

        batch_windows, tokens, _ = q.shape
        q = q.view(batch_windows, tokens, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_windows, tokens, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_windows, tokens, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q * self.scale, k.transpose(-2, -1))
        bias = self.relative_position_bias_table[self.relative_position_index.reshape(-1)]
        bias = bias.view(tokens, tokens, self.num_heads).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0).to(attn.dtype)

        valid = self._valid_key_mask(shape, query.device)
        attn = attn.masked_fill(~valid[:, None, None, :], torch.finfo(attn.dtype).min)
        attn = torch.softmax(attn.float(), dim=-1).to(q.dtype)

        out = torch.matmul(attn, v).transpose(1, 2).reshape(batch_windows, tokens, self.channels)
        out = self._reverse(out, shape)
        return self.out_proj(out)


class _AdditiveFusionGate(nn.Module):
    """Estimate a cheap channel-spatial gate from additive modal statistics."""

    def __init__(self, channels, hidden, groups):
        super().__init__()
        self.stat_weights = nn.Parameter(torch.tensor([1.0, -1.0, 1.0, 1.0]))
        self.channel_reduce = nn.Conv2d(channels, hidden, 1, groups=groups, bias=True)
        self.channel_expand = nn.Conv2d(hidden, channels, 1, groups=groups, bias=True)
        self.spatial = nn.Conv2d(1, 1, 3, padding=1, bias=True)
        self.act = nn.SiLU(inplace=True)
        nn.init.zeros_(self.channel_expand.weight)
        nn.init.zeros_(self.channel_expand.bias)
        nn.init.zeros_(self.spatial.weight)
        nn.init.zeros_(self.spatial.bias)

    def forward(self, target, source):
        difference = (target - source).abs()
        product = target * source
        weights = self.stat_weights
        interaction = (
            weights[0] * target
            + weights[1] * source
            + weights[2] * difference
            + weights[3] * product
        )
        channel = F.adaptive_avg_pool2d(interaction, 1)
        channel = self.channel_expand(self.act(self.channel_reduce(channel)))
        spatial = self.spatial(interaction.mean(dim=1, keepdim=True))
        return torch.sigmoid(channel + spatial)


class _WaveletBandFusion(nn.Module):
    """Shared lightweight expert for bidirectional concat-free band fusion."""

    def __init__(self, channels, groups, refine_ratio=0.25):
        super().__init__()
        hidden = max(int(channels * refine_ratio), 16)
        hidden = ((hidden + groups - 1) // groups) * groups
        self.local_refine = nn.Sequential(
            Conv(channels, hidden, 1, g=groups),
            Conv(hidden, hidden, 3, g=hidden),
            Conv(hidden, channels, 1, g=groups, act=False),
        )
        self.correction_gate = _AdditiveFusionGate(channels, hidden, groups)
        self.competition_gate = _AdditiveFusionGate(channels, hidden, groups)

    def _cross_correction(self, target, source_unique):
        local = self.local_refine(source_unique)
        reliability = self.correction_gate(target, source_unique)
        return reliability * local

    def forward(
        self,
        rgb_raw,
        x_raw,
        rgb_context,
        x_context,
        rgb_unique,
        x_unique,
        cross_scale,
    ):
        x_to_rgb = self._cross_correction(rgb_context, x_unique)
        rgb_to_x = self._cross_correction(x_context, rgb_unique)
        rgb_enhanced = rgb_raw + cross_scale * x_to_rgb
        x_enhanced = x_raw + cross_scale * rgb_to_x

        # The gate starts at 0.5, so both modalities receive a direct gradient path.
        rgb_weight = self.competition_gate(rgb_context, x_context)
        return rgb_weight * rgb_enhanced + (1.0 - rgb_weight) * x_enhanced


class EGCWAF_WOCF(nn.Module):
    """Concat-free bidirectional wavelet orthogonal complementary fusion.

    Shared modal content is retained by direct competitive fusion. Locally
    orthogonal components drive symmetric X-to-RGB and RGB-to-X corrections,
    followed by spatial-channel output refinement. The legacy ``num_heads``
    argument controls grouped projections in this lightweight implementation.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        num_heads=4,
        window_size=8,
        max_scale=0.2,
        scale_init=0.0,
        low_max_scale=None,
        low_scale_init=None,
        refine_ratio=0.25,
        eps=1e-6,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"EGCWAF_WOCF expects two input channel values, got {inc}.")
        if window_size < 1:
            raise ValueError(f"window_size must be positive, got {window_size}.")
        if max_scale <= 0:
            raise ValueError(f"max_scale must be positive, got {max_scale}.")

        if refine_ratio <= 0:
            raise ValueError(f"refine_ratio must be positive, got {refine_ratio}.")

        c_rgb, c_x = inc
        ouc = ouc or c_rgb
        if any(channels % num_heads != 0 for channels in (c_rgb, c_x, ouc)):
            raise ValueError(
                f"input/output channels ({c_rgb}, {c_x}, {ouc}) must be divisible by num_heads ({num_heads})."
            )

        # Grouped projections cheaply align independently trained modal channels.
        self.rgb_align = Conv(c_rgb, ouc, 1, g=num_heads)
        self.x_align = Conv(c_x, ouc, 1, g=num_heads)
        self.window_size = int(window_size)
        self.max_scale = float(max_scale)
        self.low_max_scale = float(max_scale if low_max_scale is None else low_max_scale)
        if self.low_max_scale <= 0:
            raise ValueError(f"low_max_scale must be positive, got {self.low_max_scale}.")
        self.eps = float(eps)

        groups = min(32, ouc)
        while ouc % groups != 0:
            groups -= 1
        self.rgb_norm = nn.GroupNorm(groups, ouc)
        self.x_norm = nn.GroupNorm(groups, ouc)

        # One expert is reused for LL/LH/HL/HH to avoid four redundant parameter sets.
        self.band_fusion = _WaveletBandFusion(ouc, num_heads, refine_ratio)
        self.output_refine = nn.Sequential(
            Conv(ouc, ouc, 3, g=ouc),
            Conv(ouc, ouc, 1, act=False),
        )

        ratio = max(min(float(scale_init) / self.max_scale, 0.999), -0.999)
        init_param = torch.atanh(torch.tensor(ratio, dtype=torch.float32))
        self.scale_params = nn.Parameter(init_param.repeat(3))
        low_scale_init = scale_init if low_scale_init is None else low_scale_init
        low_ratio = max(min(float(low_scale_init) / self.low_max_scale, 0.999), -0.999)
        self.low_scale_param = nn.Parameter(torch.atanh(torch.tensor(low_ratio, dtype=torch.float32)))
        self.out_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    @staticmethod
    def _haar_dwt(x):
        h, w = x.shape[-2:]
        pad_h, pad_w = h % 2, w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (-x00 - x01 + x10 + x11) * 0.5
        hl = (-x00 + x01 - x10 + x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        return (ll, lh, hl, hh), (h, w)

    @staticmethod
    def _haar_idwt(bands, output_size):
        ll, lh, hl, hh = bands
        x00 = (ll - lh - hl + hh) * 0.5
        x01 = (ll - lh + hl - hh) * 0.5
        x10 = (ll + lh - hl - hh) * 0.5
        x11 = (ll + lh + hl + hh) * 0.5

        b, c, h, w = ll.shape
        x = torch.stack((x00, x01, x10, x11), dim=-1)
        x = x.reshape(b, c, h, w, 2, 2).permute(0, 1, 2, 4, 3, 5)
        x = x.reshape(b, c, h * 2, w * 2)
        return x[:, :, : output_size[0], : output_size[1]]

    def _local_orthogonal_complement(self, reference, source):
        b, c, h, w = reference.shape
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        reference = F.pad(reference, (0, pad_w, 0, pad_h))
        source = F.pad(source, (0, pad_w, 0, pad_h))
        hp, wp = h + pad_h, w + pad_w

        reference = reference.view(b, c, hp // ws, ws, wp // ws, ws).permute(0, 2, 4, 1, 3, 5)
        source = source.view(b, c, hp // ws, ws, wp // ws, ws).permute(0, 2, 4, 1, 3, 5)

        coefficient = (source * reference).sum(dim=(-2, -1), keepdim=True)
        coefficient = coefficient / (reference.square().sum(dim=(-2, -1), keepdim=True) + self.eps)
        complement = source - coefficient.clamp(-2.0, 2.0) * reference

        complement = complement.permute(0, 3, 1, 4, 2, 5).contiguous()
        complement = complement.view(b, c, hp, wp)
        return complement[:, :, :h, :w]

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("EGCWAF_WOCF expects two inputs: [rgb_feature, x_feature].")

        rgb, x_modal = x
        if rgb.shape[-2:] != x_modal.shape[-2:]:
            x_modal = F.interpolate(x_modal, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_align(rgb)
        x_modal = self.x_align(x_modal)

        rgb_bands, output_size = self._haar_dwt(rgb)
        x_bands, _ = self._haar_dwt(x_modal)
        rgb_context, _ = self._haar_dwt(self.rgb_norm(rgb))
        x_context, _ = self._haar_dwt(self.x_norm(x_modal))

        low_rgb_unique = self._local_orthogonal_complement(x_context[0], rgb_context[0])
        low_x_unique = self._local_orthogonal_complement(rgb_context[0], x_context[0])
        low_scale = self.low_max_scale * torch.tanh(self.low_scale_param)
        fused_low = self.band_fusion(
            rgb_bands[0],
            x_bands[0],
            rgb_context[0],
            x_context[0],
            low_rgb_unique,
            low_x_unique,
            low_scale,
        )

        fused_high = []
        for index, (rgb_raw, x_raw, rgb_band, x_band) in enumerate(
            zip(rgb_bands[1:], x_bands[1:], rgb_context[1:], x_context[1:])
        ):
            rgb_unique = self._local_orthogonal_complement(x_band, rgb_band)
            x_unique = self._local_orthogonal_complement(rgb_band, x_band)
            scale = self.max_scale * torch.tanh(self.scale_params[index])
            fused_high.append(
                self.band_fusion(rgb_raw, x_raw, rgb_band, x_band, rgb_unique, x_unique, scale)
            )

        fused = self._haar_idwt((fused_low, *fused_high), output_size)
        return fused + self.out_scale * self.output_refine(fused)


class _EdgeConditionedDeformableExpert(nn.Module):
    """Use edge features to control deformable sampling of RGB content."""

    def __init__(self, channels, max_scale=0.2):
        super().__init__()
        try:
            from torchvision.ops import DeformConv2d
        except ImportError as exc:
            raise ImportError("EGCWAF_CAMoE requires torchvision.ops.DeformConv2d.") from exc

        hidden = max(channels // 4, 16)
        self.offset_mask = nn.Sequential(
            Conv(channels, hidden, 3),
            nn.Conv2d(hidden, 27, 3, padding=1, bias=True),
        )
        self.deform = DeformConv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=channels,
            bias=False,
        )
        self.project = Conv(channels, channels, 1, act=False)
        self.max_scale = float(max_scale)

        nn.init.zeros_(self.offset_mask[1].weight)
        nn.init.zeros_(self.offset_mask[1].bias)
        init_scale = 0.25 * self.max_scale
        ratio = max(min(init_scale / self.max_scale, 0.999), -0.999)
        self.scale_param = nn.Parameter(torch.atanh(torch.tensor(ratio, dtype=torch.float32)))

    def forward(self, rgb, edge):
        offset_mask = self.offset_mask(edge)
        offset, mask = offset_mask[:, :18], offset_mask[:, 18:]
        sampled = self.deform(rgb, offset, torch.sigmoid(mask))
        sampled = self.project(sampled)
        scale = self.max_scale * torch.tanh(self.scale_param)
        return rgb + scale * sampled


class _ComplementaryCrossAttentionExpert(nn.Module):
    """Inject edge residuals selected by RGB-query window cross-attention."""

    def __init__(self, channels, num_heads, window_size, max_scale=0.2):
        super().__init__()
        self.attn = _WindowCrossAttention(channels, num_heads, window_size)
        self.max_scale = float(max_scale)
        init_scale = 0.25 * self.max_scale
        ratio = max(min(init_scale / self.max_scale, 0.999), -0.999)
        self.scale_param = nn.Parameter(torch.atanh(torch.tensor(ratio, dtype=torch.float32)))

    def forward(self, rgb, rgb_context, edge_context):
        edge_complement = edge_context - rgb_context
        correction = self.attn(rgb_context, edge_complement)
        scale = self.max_scale * torch.tanh(self.scale_param)
        return rgb + scale * correction


class EGCWAF_CAMoE(nn.Module):
    """Conflict-aware mixture-of-fusion-experts for RGB and edge features.

    Three experts compete at every channel and spatial location: an RGB identity
    expert, an edge-conditioned deformable RGB sampler, and a complementary
    cross-attention expert. A configurable RGB floor prevents destructive
    cross-modal replacement when edge evidence is unreliable.
    """

    def __init__(
        self,
        inc,
        ouc=None,
        num_heads=4,
        window_size=8,
        rgb_floor=0.5,
        temperature=1.0,
        dcn_max_scale=0.2,
        attn_max_scale=0.2,
    ):
        super().__init__()
        if isinstance(inc, int):
            inc = [inc, inc]
        if len(inc) != 2:
            raise ValueError(f"EGCWAF_CAMoE expects two input channel values, got {inc}.")
        if not 0.0 <= rgb_floor < 1.0:
            raise ValueError(f"rgb_floor must be in [0, 1), got {rgb_floor}.")
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}.")
        if dcn_max_scale <= 0 or attn_max_scale <= 0:
            raise ValueError("Expert maximum scales must be positive.")

        c_rgb, c_edge = inc
        ouc = ouc or c_rgb
        if ouc % num_heads != 0:
            raise ValueError(f"ouc ({ouc}) must be divisible by num_heads ({num_heads}).")

        self.rgb_align = nn.Identity() if c_rgb == ouc else Conv(c_rgb, ouc, 1)
        self.edge_align = Conv(c_edge, ouc, 1)
        self.rgb_floor = float(rgb_floor)
        self.temperature = float(temperature)

        groups = min(32, ouc)
        while ouc % groups != 0:
            groups -= 1
        self.rgb_norm = nn.GroupNorm(groups, ouc)
        self.edge_norm = nn.GroupNorm(groups, ouc)

        self.deform_expert = _EdgeConditionedDeformableExpert(ouc, dcn_max_scale)
        self.attn_expert = _ComplementaryCrossAttentionExpert(
            ouc,
            num_heads,
            window_size,
            attn_max_scale,
        )

        router_in = ouc * 4 + 1
        router_hidden = max(ouc // 4, 16)
        self.spatial_router = nn.Sequential(
            Conv(router_in, router_hidden, 1),
            Conv(router_hidden, router_hidden, 3, g=router_hidden),
            nn.Conv2d(router_hidden, 3, 1, bias=True),
        )
        self.channel_router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(router_in, router_hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(router_hidden, ouc * 3, 1, bias=True),
        )

        nn.init.zeros_(self.spatial_router[2].weight)
        nn.init.zeros_(self.spatial_router[2].bias)
        nn.init.zeros_(self.channel_router[3].weight)
        nn.init.zeros_(self.channel_router[3].bias)
        self.register_buffer(
            "router_prior",
            torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("EGCWAF_CAMoE expects two inputs: [rgb_feature, edge_feature].")

        rgb, edge = x
        if rgb.shape[-2:] != edge.shape[-2:]:
            edge = F.interpolate(edge, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        rgb = self.rgb_align(rgb)
        edge = self.edge_align(edge)
        rgb_context = self.rgb_norm(rgb)
        edge_context = self.edge_norm(edge)

        difference = (rgb_context - edge_context).abs()
        product = rgb_context * edge_context
        cosine = F.cosine_similarity(rgb_context, edge_context, dim=1, eps=1e-6).unsqueeze(1)
        router_input = torch.cat((rgb_context, edge_context, difference, product, cosine), dim=1)

        b, c, h, w = rgb.shape
        spatial_logits = self.spatial_router(router_input).view(b, 3, 1, h, w)
        channel_logits = self.channel_router(router_input).view(b, 3, c, 1, 1)
        logits = (spatial_logits + channel_logits + self.router_prior) / self.temperature
        weights = torch.softmax(logits.float(), dim=1).to(rgb.dtype)

        rgb_weight = self.rgb_floor + (1.0 - self.rgb_floor) * weights[:, 0]
        deform_weight = (1.0 - self.rgb_floor) * weights[:, 1]
        attn_weight = (1.0 - self.rgb_floor) * weights[:, 2]

        deform_feature = self.deform_expert(rgb, edge_context)
        attn_feature = self.attn_expert(rgb, rgb_context, edge_context)
        return rgb_weight * rgb + deform_weight * deform_feature + attn_weight * attn_feature
