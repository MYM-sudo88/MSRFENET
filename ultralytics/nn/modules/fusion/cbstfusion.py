"""Contour-barrier semantic transport fusion for derived RGB Edge cues."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.extraction.c3k2_variants import CSP_MSDWResV2
from ultralytics.nn.modules.conv import Conv

__all__ = ("CBSTFusion", "CBSTFusionV2")


class CBSTFusion(nn.Module):
    """Transport fused P5 semantics inside boundaries defined by Edge-P4.

    Edge is treated as a structural derivative of RGB, not as a symmetric
    sensor modality.  The proven P4 ``Concat(RGB, Edge) + CSP_MSDWResV2`` path
    is retained exactly.  A parallel branch converts Edge-P4 into a contour
    barrier and performs a few explicit anisotropic diffusion steps on a P5
    semantic seed.  Only the transported change is injected as a bounded,
    zero-initialized residual.

    Args:
        inc: Input channels ``[fused_p5, rgb_p4, edge_p4]``.
        ouc: Output channels of the baseline P4 CSP reconstruction.
        num_blocks: Number of MSDWResV2 blocks in the baseline path.
        shortcut: Shortcut setting used by the baseline P4 CSP.
        transport_ratio: Width of the semantic transport state relative to ouc.
        transport_steps: Number of explicit four-neighbour diffusion steps.
        step_size: Stable diffusion step size in ``(0, 1]``.
        barrier_sharpness: Strength with which contours block propagation.
        max_gain: Maximum absolute transported-residual gain.
        gain_init: Initial gain; zero gives the exact Concat baseline.
        expansion: CSP hidden expansion ratio.
        partial_ratio: MSDWResV2 partial multi-scale ratio.
        reduction: MSDWResV2 channel-reduction factor.
        gamma_init: MSDWResV2 internal residual initialization.
    """

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        num_blocks: int = 1,
        shortcut: bool = True,
        transport_ratio: float = 0.25,
        transport_steps: int = 3,
        step_size: float = 0.20,
        barrier_sharpness: float = 4.0,
        max_gain: float = 0.10,
        gain_init: float = 0.0,
        expansion: float = 0.5,
        partial_ratio: float = 0.5,
        reduction: int = 8,
        gamma_init: float = 0.10,
    ) -> None:
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 3:
            raise ValueError(f"CBSTFusion expects [fused_p5, rgb_p4, edge_p4], got {inc}")
        c5, c_rgb4, c_edge4 = (int(c) for c in inc)
        ouc = int(ouc)
        if min(c5, c_rgb4, c_edge4, ouc, int(num_blocks)) <= 0:
            raise ValueError(f"CBSTFusion channels and num_blocks must be positive, got inc={inc}, ouc={ouc}")
        if c_rgb4 != c_edge4:
            raise ValueError(f"CBSTFusion requires equal RGB/Edge P4 widths, got {c_rgb4} and {c_edge4}")
        if not 0.0 < transport_ratio <= 1.0:
            raise ValueError(f"transport_ratio must be in (0, 1], got {transport_ratio}")
        if transport_steps < 1:
            raise ValueError(f"transport_steps must be positive, got {transport_steps}")
        if not 0.0 < step_size <= 1.0:
            raise ValueError(f"step_size must be in (0, 1], got {step_size}")
        if barrier_sharpness <= 0.0:
            raise ValueError(f"barrier_sharpness must be positive, got {barrier_sharpness}")
        if not 0.0 < max_gain < 1.0:
            raise ValueError(f"max_gain must be in (0, 1), got {max_gain}")
        if abs(gain_init) >= max_gain:
            raise ValueError(f"abs(gain_init) must be smaller than max_gain, got {gain_init} vs {max_gain}")

        transport_channels = max(16, int(round(ouc * float(transport_ratio))))
        self.in_channels = (c5, c_rgb4, c_edge4)
        self.out_channels = ouc
        self.transport_steps = int(transport_steps)
        self.step_size = float(step_size)
        self.barrier_sharpness = float(barrier_sharpness)
        self.max_gain = float(max_gain)

        # Exact baseline carrier at P4.
        self.reconstruct = CSP_MSDWResV2(
            c_rgb4 + c_edge4,
            ouc,
            n=int(num_blocks),
            shortcut=bool(shortcut),
            e=float(expansion),
            partial_ratio=float(partial_ratio),
            reduction=int(reduction),
            gamma_init=float(gamma_init),
        )

        # P5 supplies region semantics; Edge-P4 supplies propagation topology.
        self.seed_project = Conv(c5, transport_channels, 1, 1)
        self.barrier_head = nn.Conv2d(c_edge4, 1, 3, padding=1, bias=True)
        self.transport_project = nn.Sequential(
            Conv(transport_channels, transport_channels, 3, 1),
            nn.Conv2d(transport_channels, ouc, 1, bias=False),
            nn.BatchNorm2d(ouc),
        )
        # Start with a mostly open field. Detection gradients may close barriers
        # where Edge-P4 consistently marks object/background transitions.
        nn.init.constant_(self.barrier_head.bias, -2.0)

        ratio = float(gain_init) / self.max_gain
        self.gain_parameter = nn.Parameter(torch.tensor(math.atanh(ratio), dtype=torch.float32))

    @property
    def residual_gain(self) -> torch.Tensor:
        """Return the bounded signed semantic-transport strength."""
        return self.max_gain * torch.tanh(self.gain_parameter)

    @staticmethod
    def _neighbours(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return replicated up, down, left and right neighbours."""
        up = torch.cat((x[:, :, :1, :], x[:, :, :-1, :]), dim=2)
        down = torch.cat((x[:, :, 1:, :], x[:, :, -1:, :]), dim=2)
        left = torch.cat((x[:, :, :, :1], x[:, :, :, :-1]), dim=3)
        right = torch.cat((x[:, :, :, 1:], x[:, :, :, -1:]), dim=3)
        return up, down, left, right

    def _transport(self, seed: torch.Tensor, barrier: torch.Tensor) -> torch.Tensor:
        """Perform stable anisotropic diffusion without crossing strong contours."""
        state = seed
        barrier_neighbours = self._neighbours(barrier)
        conductances = tuple(
            torch.exp(-self.barrier_sharpness * torch.maximum(barrier.float(), neighbour.float())).to(seed.dtype)
            for neighbour in barrier_neighbours
        )
        for _ in range(self.transport_steps):
            update = torch.zeros_like(state)
            for neighbour, conductance in zip(self._neighbours(state), conductances):
                update = update + conductance * (neighbour - state)
            state = state + (self.step_size / 4.0) * update
        return state

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 3:
            raise ValueError("CBSTFusion expects [fused_P5, RGB_P4, Edge_P4]")
        fused_p5, rgb_p4, edge_p4 = x
        if not all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in x):
            raise ValueError("CBSTFusion inputs must be 4D torch tensors")
        if rgb_p4.shape != edge_p4.shape:
            raise ValueError(f"CBSTFusion requires matching RGB/Edge P4 shapes, got {rgb_p4.shape} and {edge_p4.shape}")
        if fused_p5.shape[0] != rgb_p4.shape[0]:
            raise ValueError(f"CBSTFusion batch sizes must match, got {fused_p5.shape} and {rgb_p4.shape}")
        expected = self.in_channels
        actual = (fused_p5.shape[1], rgb_p4.shape[1], edge_p4.shape[1])
        if actual != expected:
            raise ValueError(f"CBSTFusion expected channels {expected}, got {actual}")

        base = self.reconstruct(torch.cat((rgb_p4, edge_p4), dim=1))
        target_size = rgb_p4.shape[-2:]
        seed = F.interpolate(self.seed_project(fused_p5), size=target_size, mode="nearest")
        barrier_logits = self.barrier_head(edge_p4)
        barrier = torch.sigmoid(barrier_logits.float()).to(seed.dtype)
        transported_change = self._transport(seed, barrier) - seed
        residual = self.transport_project(transported_change)
        return base + self.residual_gain.to(base.dtype) * residual.to(base.dtype)


class CBSTFusionV2(nn.Module):
    """Apply contour-barrier transport once at the original F5-to-F4 FPN node.

    Unlike V1, V2 receives an explicitly upsampled fused P5, the baseline fused
    P4, and Edge-P4 at the same spatial resolution. Its main path is exactly the
    original ``Concat(P5_up, F4) + CSP_MSDWResV2`` block. Edge controls only a
    conservative semantic-transport residual, avoiding the duplicated P5
    injection created when V1 enhanced P4 before the ordinary FPN.
    """

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        num_blocks: int = 1,
        shortcut: bool = False,
        transport_ratio: float = 0.25,
        transport_steps: int = 2,
        step_size: float = 0.15,
        barrier_sharpness: float = 4.0,
        max_gain: float = 0.05,
        gain_init: float = 0.0,
        expansion: float = 0.5,
        partial_ratio: float = 0.5,
        reduction: int = 8,
        gamma_init: float = 0.10,
    ) -> None:
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 3:
            raise ValueError(f"CBSTFusionV2 expects [F5_up, fused_P4, Edge_P4], got {inc}")
        c5, c4, c_edge4 = (int(c) for c in inc)
        ouc = int(ouc)
        if min(c5, c4, c_edge4, ouc, int(num_blocks)) <= 0:
            raise ValueError(f"CBSTFusionV2 channels and num_blocks must be positive, got inc={inc}, ouc={ouc}")
        if not 0.0 < transport_ratio <= 1.0:
            raise ValueError(f"transport_ratio must be in (0, 1], got {transport_ratio}")
        if transport_steps < 1:
            raise ValueError(f"transport_steps must be positive, got {transport_steps}")
        if not 0.0 < step_size <= 1.0:
            raise ValueError(f"step_size must be in (0, 1], got {step_size}")
        if barrier_sharpness <= 0.0:
            raise ValueError(f"barrier_sharpness must be positive, got {barrier_sharpness}")
        if not 0.0 < max_gain < 1.0:
            raise ValueError(f"max_gain must be in (0, 1), got {max_gain}")
        if abs(gain_init) >= max_gain:
            raise ValueError(f"abs(gain_init) must be smaller than max_gain, got {gain_init} vs {max_gain}")

        transport_channels = max(16, int(round(ouc * float(transport_ratio))))
        self.in_channels = (c5, c4, c_edge4)
        self.out_channels = ouc
        self.transport_steps = int(transport_steps)
        self.step_size = float(step_size)
        self.barrier_sharpness = float(barrier_sharpness)
        self.max_gain = float(max_gain)

        # Exact original top-down FPN carrier.
        self.reconstruct = CSP_MSDWResV2(
            c5 + c4,
            ouc,
            n=int(num_blocks),
            shortcut=bool(shortcut),
            e=float(expansion),
            partial_ratio=float(partial_ratio),
            reduction=int(reduction),
            gamma_init=float(gamma_init),
        )
        self.seed_project = Conv(c5, transport_channels, 1, 1)
        self.barrier_head = nn.Conv2d(c_edge4, 1, 3, padding=1, bias=True)
        self.transport_project = nn.Sequential(
            Conv(transport_channels, transport_channels, 3, 1),
            nn.Conv2d(transport_channels, ouc, 1, bias=False),
            nn.BatchNorm2d(ouc),
        )
        nn.init.constant_(self.barrier_head.bias, -2.0)

        ratio = float(gain_init) / self.max_gain
        self.gain_parameter = nn.Parameter(torch.tensor(math.atanh(ratio), dtype=torch.float32))

    @property
    def residual_gain(self) -> torch.Tensor:
        """Return the bounded signed V2 transport strength."""
        return self.max_gain * torch.tanh(self.gain_parameter)

    def _transport(self, seed: torch.Tensor, barrier: torch.Tensor) -> torch.Tensor:
        """Perform the same explicit contour-constrained transport as V1."""
        state = seed
        barrier_neighbours = CBSTFusion._neighbours(barrier)
        conductances = tuple(
            torch.exp(-self.barrier_sharpness * torch.maximum(barrier.float(), neighbour.float())).to(seed.dtype)
            for neighbour in barrier_neighbours
        )
        for _ in range(self.transport_steps):
            update = torch.zeros_like(state)
            for neighbour, conductance in zip(CBSTFusion._neighbours(state), conductances):
                update = update + conductance * (neighbour - state)
            state = state + (self.step_size / 4.0) * update
        return state

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 3:
            raise ValueError("CBSTFusionV2 expects [Fused_P5_up, Fused_P4, Edge_P4]")
        fused_p5_up, fused_p4, edge_p4 = x
        if not all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in x):
            raise ValueError("CBSTFusionV2 inputs must be 4D torch tensors")
        reference_shape = fused_p4.shape[0], fused_p4.shape[-2], fused_p4.shape[-1]
        if any((t.shape[0], t.shape[-2], t.shape[-1]) != reference_shape for t in x):
            raise ValueError(
                f"CBSTFusionV2 inputs must share batch/spatial shape, got "
                f"{fused_p5_up.shape}, {fused_p4.shape}, {edge_p4.shape}"
            )
        expected = self.in_channels
        actual = (fused_p5_up.shape[1], fused_p4.shape[1], edge_p4.shape[1])
        if actual != expected:
            raise ValueError(f"CBSTFusionV2 expected channels {expected}, got {actual}")

        base = self.reconstruct(torch.cat((fused_p5_up, fused_p4), dim=1))
        seed = self.seed_project(fused_p5_up)
        barrier_logits = self.barrier_head(edge_p4)
        barrier = torch.sigmoid(barrier_logits.float()).to(seed.dtype)
        transported_change = self._transport(seed, barrier) - seed
        residual = self.transport_project(transported_change)
        return base + self.residual_gain.to(base.dtype) * residual.to(base.dtype)
