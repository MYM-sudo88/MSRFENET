"""Edge-guided bilateral content reassembly for multimodal feature pyramids."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv

__all__ = ("EBCR",)


class EBCR(nn.Module):
    """Upsample semantic features with content kernels constrained by Edge affinity.

    EBCR performs normalized neighborhood transport rather than adding a
    residual correction to nearest-neighbor interpolation. An optional semantic
    anchor subspace follows nearest-neighbor upsampling, while the complementary
    transport subspace is reassembled under Edge constraints. The two subspaces
    are concatenated without feature addition or a learned gate. Edge values
    affect only reassembly weights and never enter the output feature values.

    For every fine-grid location ``p`` and coarse-grid neighbor ``q``::

        weight(p, q) = softmax(content(p, q) - strength * edge_cost(p, q) + prior(q))
        output(p) = sum_q weight(p, q) * semantic(q)

    Args:
        inc: Input channels ``[semantic_channels, edge_channels]``.
        kernel_size: Odd coarse-neighborhood size used for reassembly.
        hidden_channels: Width of the content and Edge condition projections.
        edge_strength: Fixed multiplier of the bounded Edge bilateral cost.
        locality_bias: Quadratic penalty applied to coarse-grid displacement.
        scale_factor: Integer semantic upsampling factor. Currently expected to be 2.
        content_limit: Absolute tanh bound of the learned content logits.
        detach_edge: Use Edge as one-way guidance without changing its backbone.
        anchor_ratio: Fraction of semantic channels preserved by nearest upsampling.
        preserve_moments: Match transported per-channel moments to nearest upsampling.
    """

    def __init__(
        self,
        inc: list[int] | tuple[int, int],
        kernel_size: int = 3,
        hidden_channels: int = 32,
        edge_strength: float = 0.5,
        locality_bias: float = 3.0,
        scale_factor: int = 2,
        content_limit: float = 1.0,
        detach_edge: bool = True,
        anchor_ratio: float = 0.0,
        preserve_moments: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 2:
            raise ValueError(f"EBCR expects channels [semantic, Edge], got {inc}")

        semantic_channels, edge_channels = (int(c) for c in inc)
        kernel_size = int(kernel_size)
        hidden_channels = int(hidden_channels)
        scale_factor = int(scale_factor)
        if min(semantic_channels, edge_channels, hidden_channels) <= 0:
            raise ValueError(
                "EBCR channel widths must be positive, "
                f"got semantic={semantic_channels}, Edge={edge_channels}, hidden={hidden_channels}"
            )
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(f"EBCR kernel_size must be a positive odd integer, got {kernel_size}")
        if scale_factor <= 1:
            raise ValueError(f"EBCR scale_factor must be greater than 1, got {scale_factor}")
        if float(edge_strength) < 0.0:
            raise ValueError(f"EBCR edge_strength must be non-negative, got {edge_strength}")
        if float(locality_bias) < 0.0:
            raise ValueError(f"EBCR locality_bias must be non-negative, got {locality_bias}")
        if float(content_limit) <= 0.0:
            raise ValueError(f"EBCR content_limit must be positive, got {content_limit}")
        if not 0.0 <= float(anchor_ratio) < 1.0:
            raise ValueError(f"EBCR anchor_ratio must be in [0, 1), got {anchor_ratio}")
        if bool(preserve_moments) and float(anchor_ratio) > 0.0:
            raise ValueError(
                "EBCR semantic channel anchoring and moment preservation are alternative strategies; "
                f"got anchor_ratio={anchor_ratio} with preserve_moments=True"
            )

        self.in_channels = (semantic_channels, edge_channels)
        self.out_channels = semantic_channels
        self.kernel_size = kernel_size
        self.kernel_elements = kernel_size * kernel_size
        self.scale_factor = scale_factor
        self.edge_strength = float(edge_strength)
        self.content_limit = float(content_limit)
        self.detach_edge = bool(detach_edge)
        self.anchor_ratio = float(anchor_ratio)
        self.preserve_moments = bool(preserve_moments)
        self.anchor_channels = min(
            int(round(semantic_channels * self.anchor_ratio)), semantic_channels - 1
        )
        self.transport_channels = semantic_channels - self.anchor_channels

        # PixelShuffle makes the content kernels phase-aware: the four fine
        # locations generated from one coarse cell can learn different weights.
        self.content_encoder = Conv(semantic_channels, hidden_channels, 3, 1)
        self.content_logits = nn.Conv2d(
            hidden_channels,
            self.kernel_elements * scale_factor * scale_factor,
            kernel_size=1,
            bias=True,
        )

        # A shared projection creates the bilateral metric space used by both
        # target Edge samples and their coarse neighborhood candidates.
        self.edge_projection = Conv(edge_channels, hidden_channels, 1, 1)

        # Start from a stable locality-dominant normalized kernel without using
        # a feature residual path. A very small non-zero kernel initialization
        # preserves the prior while allowing the content encoder to receive
        # gradients on the first optimization step.
        nn.init.normal_(self.content_logits.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.content_logits.bias)

        radius = kernel_size // 2
        coordinates = torch.arange(-radius, radius + 1, dtype=torch.float32)
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        squared_displacement = (xx.square() + yy.square()).reshape(1, self.kernel_elements, 1, 1)
        locality_prior = -float(locality_bias) * squared_displacement
        self.register_buffer("locality_prior", locality_prior, persistent=True)

    def _unfold_neighbors(self, x: torch.Tensor) -> torch.Tensor:
        """Return replicated-border neighborhoods as ``[B, C, K², H, W]``."""
        padding = self.kernel_size // 2
        x = F.pad(x, (padding, padding, padding, padding), mode="replicate")
        patches = F.unfold(x, kernel_size=self.kernel_size)
        batch, channels = x.shape[:2]
        height = x.shape[-2] - 2 * padding
        width = x.shape[-1] - 2 * padding
        return patches.view(batch, channels, self.kernel_elements, height, width)

    def _interleave_phases(self, phases: list[torch.Tensor]) -> torch.Tensor:
        """Interleave ``scale²`` coarse-grid phase tensors onto the fine grid."""
        if len(phases) != self.scale_factor * self.scale_factor:
            raise RuntimeError(
                f"EBCR expected {self.scale_factor ** 2} subpixel phases, got {len(phases)}"
            )
        stacked = torch.stack(phases, dim=2)
        batch, channels, _, height, width = stacked.shape
        stacked = stacked.view(
            batch, channels, self.scale_factor, self.scale_factor, height, width
        )
        return stacked.permute(0, 1, 4, 2, 5, 3).contiguous().view(
            batch,
            channels,
            height * self.scale_factor,
            width * self.scale_factor,
        )

    def forward(self, x: list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Reassemble ``[coarse_semantic, fine_edge]`` onto the Edge grid."""
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("EBCR expects [coarse_semantic, fine_Edge]")
        semantic, edge = x
        if not all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in x):
            raise ValueError("EBCR inputs must be 4D torch tensors")
        if semantic.shape[0] != edge.shape[0]:
            raise ValueError(f"EBCR inputs must share batch size, got {semantic.shape} and {edge.shape}")
        if (semantic.shape[1], edge.shape[1]) != self.in_channels:
            raise ValueError(
                f"EBCR expected channels {self.in_channels}, "
                f"got {(semantic.shape[1], edge.shape[1])}"
            )

        target_size = (semantic.shape[-2] * self.scale_factor, semantic.shape[-1] * self.scale_factor)
        if edge.shape[-2:] != target_size:
            raise ValueError(
                "EBCR Edge input must match the target semantic resolution, "
                f"expected {target_size}, got {edge.shape[-2:]}"
            )

        # Phase-aware semantic compatibility logits at the fine resolution.
        content = self.content_logits(self.content_encoder(semantic))
        content = F.pixel_shuffle(content, self.scale_factor)
        # Bounded logits prevent the learned kernel from overwhelming the
        # geometric prior and collapsing to an arbitrary off-center sample.
        content = self.content_limit * torch.tanh(content / self.content_limit)

        # Bilateral Edge cost. The fine Edge descriptor is compared with the
        # replicated neighborhoods of its pooled coarse representation. Tanh
        # makes the L1 cost bounded; one-way guidance protects the Edge backbone
        # that is already optimized by DSEFusion from conflicting EBCR gradients.
        edge_source = edge.detach() if self.detach_edge else edge
        edge_fine = torch.tanh(self.edge_projection(edge_source))
        edge_coarse = F.avg_pool2d(edge_fine, self.scale_factor, self.scale_factor)
        edge_candidates = self._unfold_neighbors(edge_coarse)
        edge_cost_phases = []
        for row_phase in range(self.scale_factor):
            for col_phase in range(self.scale_factor):
                edge_target = edge_fine[
                    :, :, row_phase :: self.scale_factor, col_phase :: self.scale_factor
                ]
                edge_cost_phases.append(
                    (edge_candidates - edge_target.unsqueeze(2)).abs().mean(dim=1)
                )
        edge_cost = self._interleave_phases(edge_cost_phases)

        # Evaluate softmax in float32 under AMP, then restore the carrier dtype.
        logits = content.float() - self.edge_strength * edge_cost.float() + self.locality_prior
        weights = torch.softmax(logits, dim=1).to(dtype=semantic.dtype)

        # Preserve a fixed semantic subspace exactly through nearest upsampling.
        # The remaining channels learn boundary-aware transport. Keeping this
        # partition fixed lets the preceding backbone learn which information
        # should remain confidence-stable and which should be spatially refined.
        semantic_anchor = semantic[:, : self.anchor_channels] if self.anchor_channels else None
        semantic_transport = semantic[:, self.anchor_channels :]
        semantic_candidates = self._unfold_neighbors(semantic_transport)
        output_phases = []
        for row_phase in range(self.scale_factor):
            for col_phase in range(self.scale_factor):
                phase_weights = weights[
                    :, :, row_phase :: self.scale_factor, col_phase :: self.scale_factor
                ]
                output_phases.append(
                    torch.einsum("bkhw,bckhw->bchw", phase_weights, semantic_candidates)
                )
        transported = self._interleave_phases(output_phases)
        if semantic_anchor is None:
            output = transported
        else:
            anchored = F.interpolate(semantic_anchor, scale_factor=self.scale_factor, mode="nearest")
            output = torch.cat((anchored, transported), dim=1)

        if not self.preserve_moments:
            return output

        # Moment-preserving transport: all channels retain EBCR's spatial
        # rearrangement, while a statistics-only nearest reference restores the
        # per-channel activation distribution used by semantic prediction. This
        # is an affine calibration, not residual feature addition.
        reference = F.interpolate(semantic, scale_factor=self.scale_factor, mode="nearest")
        output32 = output.float()
        reference32 = reference.float()
        mean_output = output32.mean(dim=(-2, -1), keepdim=True)
        mean_reference = reference32.mean(dim=(-2, -1), keepdim=True)
        std_output = output32.var(dim=(-2, -1), keepdim=True, unbiased=False).add(1e-5).sqrt()
        std_reference = reference32.var(dim=(-2, -1), keepdim=True, unbiased=False).add(1e-5).sqrt()
        scale = (std_reference / std_output).clamp(0.75, 1.50)
        calibrated = (output32 - mean_output) * scale + mean_reference
        return calibrated.to(dtype=semantic.dtype)
