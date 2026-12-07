"""Hierarchical context-guided raw fusion for RGB and Edge features."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from ultralytics.nn.extraction.c3k2_variants import CSP_MSDWResV2

__all__ = ("HCRFusion",)


class HCRFusion(nn.Module):
    """Fuse raw modalities first, then refine them with coarser fused context.

    Valid inputs are ``[rgb, edge]`` at P5 and
    ``[rgb, edge, upsampled_context]`` at P4/P3. RGB and Edge are always
    concatenated without a gate, softmax, subtraction, or replacement. At a
    contextual stage, the raw modality carrier is built before it meets the
    coarser joint context, making fusion progressive from P5 to P3.
    """

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        num_blocks: int = 1,
        modal_shortcut: bool = True,
        context_shortcut: bool = False,
        expansion: float = 0.5,
        partial_ratio: float = 0.5,
        reduction: int = 8,
        gamma_init: float = 0.10,
    ) -> None:
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) not in (2, 3):
            raise ValueError(f"HCRFusion expects [RGB, Edge] or [RGB, Edge, context], got {inc}")

        channels = tuple(int(c) for c in inc)
        ouc = int(ouc)
        num_blocks = int(num_blocks)
        if min(*channels, ouc, num_blocks) <= 0:
            raise ValueError(
                f"HCRFusion channels and num_blocks must be positive, got inc={inc}, "
                f"ouc={ouc}, num_blocks={num_blocks}"
            )
        if not 0.0 < float(expansion) <= 1.0:
            raise ValueError(f"expansion must be in (0, 1], got {expansion}")

        self.in_channels = channels
        self.out_channels = ouc
        self.has_context = len(channels) == 3

        # Retain at least the context width before contextual reconstruction.
        # This preserves the capacity of the original fusion + FPN pair.
        modal_channels = max(ouc, channels[2]) if self.has_context else ouc
        self.modal_channels = modal_channels
        self.modal_fuse = CSP_MSDWResV2(
            channels[0] + channels[1],
            modal_channels,
            n=num_blocks,
            shortcut=bool(modal_shortcut),
            e=float(expansion),
            partial_ratio=float(partial_ratio),
            reduction=int(reduction),
            gamma_init=float(gamma_init),
        )

        self.context_fuse = None
        if self.has_context:
            self.context_fuse = CSP_MSDWResV2(
                modal_channels + channels[2],
                ouc,
                n=num_blocks,
                shortcut=bool(context_shortcut),
                e=float(expansion),
                partial_ratio=float(partial_ratio),
                reduction=int(reduction),
                gamma_init=float(gamma_init),
            )

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        expected = 3 if self.has_context else 2
        if not isinstance(x, (list, tuple)) or len(x) != expected:
            form = "[RGB, Edge, context]" if self.has_context else "[RGB, Edge]"
            length = len(x) if isinstance(x, (list, tuple)) else "N/A"
            raise ValueError(f"HCRFusion expects {form}, got {type(x).__name__} with length {length}")
        if not all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in x):
            raise ValueError("HCRFusion inputs must be 4D torch tensors")

        batch, spatial = x[0].shape[0], x[0].shape[-2:]
        if any(t.shape[0] != batch or t.shape[-2:] != spatial for t in x[1:]):
            raise ValueError(f"HCRFusion inputs must share batch/spatial shape, got {[tuple(t.shape) for t in x]}")
        actual_channels = tuple(int(t.shape[1]) for t in x)
        if actual_channels != self.in_channels:
            raise ValueError(f"HCRFusion expected channels {self.in_channels}, got {actual_channels}")

        modal = self.modal_fuse(torch.cat((x[0], x[1]), dim=1))
        if not self.has_context:
            return modal
        return self.context_fuse(torch.cat((modal, x[2]), dim=1))
