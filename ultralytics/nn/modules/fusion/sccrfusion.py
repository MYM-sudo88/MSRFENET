"""Shared-space consensus-complement residual fusion."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.extraction.c3k2_variants import CSP_MSDWResV2
from ultralytics.nn.modules.conv import Conv

__all__ = ("SCCRFusion",)


class SCCRFusion(nn.Module):
    """Refine the original F5-to-F4 FPN fusion in a learned shared space.

    The main path is exactly ``Upsample(F5) -> Concat(F5, F4) ->
    CSP_MSDWResV2``.  A parallel low-dimensional path compares the already
    fused P4/P5 features through channel-wise consensus and complement terms.
    Only this auxiliary residual is bounded and zero-initialized; neither raw
    RGB nor raw Edge features are aligned, filtered, or gated.

    Args:
        inc: Input channels ``[c_f5, c_f4]``.
        ouc: Output channels of the original FPN reconstruction block.
        num_blocks: Number of MSDWResV2 units in the main CSP path.
        shortcut: Shortcut setting of the original CSP reconstruction block.
        hidden_ratio: Shared-space width relative to the smaller input width.
        max_gain: Maximum absolute auxiliary residual strength.
        gain_init: Initial signed residual strength. ``0`` is exact baseline.
        expansion: CSP hidden expansion ratio.
        partial_ratio: MSDWResV2 partial multi-scale ratio.
        reduction: MSDWResV2 channel-reduction factor.
        gamma_init: MSDWResV2 internal residual initialization.
        eps: Numerical stability term for feature normalization.
    """

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        num_blocks: int = 1,
        shortcut: bool = False,
        hidden_ratio: float = 0.25,
        max_gain: float = 0.10,
        gain_init: float = 0.0,
        expansion: float = 0.5,
        partial_ratio: float = 0.5,
        reduction: int = 8,
        gamma_init: float = 0.10,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 2:
            raise ValueError(f"SCCRFusion expects channels [F5, F4], got {inc}")
        c5, c4 = (int(c) for c in inc)
        ouc = int(ouc)
        if min(c5, c4, ouc, int(num_blocks)) <= 0:
            raise ValueError(f"SCCRFusion channels and num_blocks must be positive, got inc={inc}, ouc={ouc}")
        if not 0.0 < hidden_ratio <= 1.0:
            raise ValueError(f"hidden_ratio must be in (0, 1], got {hidden_ratio}")
        if not 0.0 < max_gain < 1.0:
            raise ValueError(f"max_gain must be in (0, 1), got {max_gain}")
        if abs(gain_init) >= max_gain:
            raise ValueError(f"abs(gain_init) must be smaller than max_gain, got {gain_init} vs {max_gain}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        hidden = max(16, int(round(min(c5, c4) * float(hidden_ratio))))
        self.in_channels = (c5, c4)
        self.out_channels = ouc
        self.max_gain = float(max_gain)
        self.eps = float(eps)

        # Exact original FPN carrier: no projection or gating is introduced here.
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

        # Independent projections are necessary because F4 and F5 remain
        # different semantic levels even after multimodal fusion.
        self.p4_project = Conv(c4, hidden, 1, 1)
        self.p5_project = Conv(c5, hidden, 1, 1)
        self.residual = nn.Sequential(
            Conv(2 * hidden, hidden, 3, 1),
            nn.Conv2d(hidden, ouc, 1, bias=False),
            nn.BatchNorm2d(ouc),
        )

        ratio = float(gain_init) / self.max_gain
        self.gain_parameter = nn.Parameter(torch.tensor(math.atanh(ratio), dtype=torch.float32))

    @property
    def residual_gain(self) -> torch.Tensor:
        """Return the bounded signed residual strength."""
        return self.max_gain * torch.tanh(self.gain_parameter)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("SCCRFusion expects [fused_P5, fused_P4]")
        fused_p5, fused_p4 = x
        if not all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in x):
            raise ValueError("SCCRFusion inputs must be 4D torch tensors")
        if fused_p5.shape[0] != fused_p4.shape[0]:
            raise ValueError(f"SCCRFusion batch sizes must match, got {fused_p5.shape} and {fused_p4.shape}")
        if fused_p5.shape[1] != self.in_channels[0] or fused_p4.shape[1] != self.in_channels[1]:
            raise ValueError(
                f"SCCRFusion expected channels {self.in_channels}, got "
                f"{(fused_p5.shape[1], fused_p4.shape[1])}"
            )

        target_size = fused_p4.shape[-2:]
        p5_up = F.interpolate(fused_p5, size=target_size, mode="nearest")
        base = self.reconstruct(torch.cat((p5_up, fused_p4), dim=1))

        q4 = self.p4_project(fused_p4)
        q5 = F.interpolate(self.p5_project(fused_p5), size=target_size, mode="nearest")
        # Normalize only the auxiliary shared-space representation. The proven
        # Concat carrier above is left numerically untouched.
        q4_norm = F.normalize(q4.float(), p=2.0, dim=1, eps=self.eps).to(q4.dtype)
        q5_norm = F.normalize(q5.float(), p=2.0, dim=1, eps=self.eps).to(q5.dtype)
        consensus = q4_norm * q5_norm
        complement = (q4_norm - q5_norm).abs()
        residual = self.residual(torch.cat((consensus, complement), dim=1))

        gain = self.residual_gain.to(base.dtype)
        return base + gain * residual.to(base.dtype)
