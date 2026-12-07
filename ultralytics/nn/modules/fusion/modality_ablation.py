"""Channel-preserving modality ablations for controlled fusion experiments."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

__all__ = ("ModalityAblationConcat",)


class ModalityAblationConcat(nn.Module):
    """Keep one modality and zero-pad the other without changing Concat width.

    This module is intended only for controlled ablations. It returns the same
    channel layout and width as ``torch.cat((rgb, x_modal), 1)`` so that the
    following fusion block has identical parameters and input shape. The
    removed modality contributes exactly zero and receives no gradient through
    this fusion location.

    Args:
        inc: Input channels ``[c_rgb, c_x]``.
        keep: ``"rgb"`` retains RGB and zero-pads X; ``"x"`` does the reverse.
    """

    def __init__(self, inc: Sequence[int], keep: str = "rgb") -> None:
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 2:
            raise ValueError(f"ModalityAblationConcat expects channels [RGB, X], got {inc}")
        if any(int(channels) <= 0 for channels in inc):
            raise ValueError(f"ModalityAblationConcat channel values must be positive, got {inc}")
        keep = str(keep).strip().lower()
        if keep not in {"rgb", "x"}:
            raise ValueError(f"keep must be 'rgb' or 'x', got {keep!r}")

        self.input_channels = tuple(int(channels) for channels in inc)
        self.keep = keep

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("ModalityAblationConcat expects [RGB_feature, X_feature]")
        rgb, x_modal = x
        if not isinstance(rgb, torch.Tensor) or not isinstance(x_modal, torch.Tensor):
            raise ValueError("ModalityAblationConcat inputs must be torch tensors")
        if rgb.ndim != 4 or x_modal.ndim != 4:
            raise ValueError(
                f"ModalityAblationConcat expects 4D inputs, got RGB={rgb.shape}, X={x_modal.shape}"
            )
        if rgb.shape[0] != x_modal.shape[0] or rgb.shape[-2:] != x_modal.shape[-2:]:
            raise ValueError(f"RGB/X batch and spatial shapes must match, got RGB={rgb.shape}, X={x_modal.shape}")
        if (rgb.shape[1], x_modal.shape[1]) != self.input_channels:
            raise ValueError(
                f"ModalityAblationConcat channel mismatch: expected {self.input_channels}, "
                f"got {(rgb.shape[1], x_modal.shape[1])}"
            )

        # Do not use ``torch.zeros_like`` here.  It creates a new tensor which
        # is detached from the discarded branch.  That is numerically correct,
        # but leaves the tail of that branch unused in a DDP graph and makes
        # DistributedDataParallel abort on the next iteration.  Multiplication
        # by zero preserves an *exact* zero value while retaining a zero-gradient
        # dependency on every discarded-branch parameter.
        if self.keep == "rgb":
            return torch.cat((rgb, x_modal * 0.0), dim=1)
        return torch.cat((rgb * 0.0, x_modal), dim=1)
