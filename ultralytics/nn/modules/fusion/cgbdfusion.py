"""Classification-guided boundary-distribution fusion for RGB+Edge detection."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv

__all__ = ("CGBDFusion",)


class CGBDFusion(nn.Module):
    """Predict a target-conditioned P3 DFL correction from shallow Edge geometry.

    The module does not modify semantic features. Edge-P2 is rearranged into
    four P3 sub-cells and paired as left/top/right/bottom evidence. Four grouped
    branches then produce corrections for the corresponding DFL distributions.
    Classification confidence only gates the correction and is detached, so
    localization gradients cannot alter the classification branch through the
    gate. Standard box/DFL losses directly supervise the returned correction.
    """

    is_cgbd_fusion = True

    def __init__(
        self,
        inc: Sequence[int],
        reg_max: int = 16,
        hidden_ratio: float = 0.25,
        confidence_floor: float = 0.25,
        max_delta: float = 1.0,
        delta_init: float = 0.01,
    ):
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 2:
            raise ValueError(f"CGBDFusion expects [semantic_P3, Edge_P2] channels, got {inc}")
        c_semantic, c_edge = (int(c) for c in inc)
        reg_max = int(reg_max)
        if min(c_semantic, c_edge, reg_max) <= 0:
            raise ValueError(f"CGBDFusion channels and reg_max must be positive, got inc={inc}, reg_max={reg_max}")
        if not 0.0 < hidden_ratio <= 1.0:
            raise ValueError(f"hidden_ratio must be in (0, 1], got {hidden_ratio}")
        if not 0.0 <= confidence_floor < 1.0:
            raise ValueError(f"confidence_floor must be in [0, 1), got {confidence_floor}")
        if max_delta <= 0.0 or delta_init <= 0.0:
            raise ValueError(f"max_delta and delta_init must be positive, got {max_delta}, {delta_init}")

        hidden = max(16, int(round(min(c_semantic, c_edge) * hidden_ratio)))
        self.reg_max = reg_max
        self.confidence_floor = float(confidence_floor)
        self.max_delta = float(max_delta)

        self.semantic_encoder = nn.Sequential(
            Conv(c_semantic, hidden, 1, 1),
            Conv(hidden, hidden, 3, 1, g=hidden),
        )
        self.edge_encoder = nn.Sequential(
            Conv(c_edge, hidden, 1, 1),
            Conv(hidden, hidden, 3, 1, g=hidden),
        )

        # Input is arranged as four contiguous [semantic, directional-edge]
        # groups. Grouped mixing prevents the four box sides from collapsing
        # into a single generic Edge descriptor.
        self.directional_fuse = nn.Sequential(
            Conv(8 * hidden, 4 * hidden, 1, 1, g=4),
            Conv(4 * hidden, 4 * hidden, 3, 1, g=4 * hidden),
        )
        self.delta_head = nn.Conv2d(4 * hidden, 4 * reg_max, 1, groups=4, bias=True)
        nn.init.normal_(self.delta_head.weight, mean=0.0, std=float(delta_init))
        nn.init.zeros_(self.delta_head.bias)

    @staticmethod
    def _directional_subcells(edge: torch.Tensor, target_size: tuple[int, int]) -> tuple[torch.Tensor, ...]:
        """Convert aligned P2 sub-cells into left/top/right/bottom P3 evidence."""
        height, width = target_size
        if edge.shape[-2] == 2 * height and edge.shape[-1] == 2 * width:
            batch, channels = edge.shape[:2]
            subcells = F.pixel_unshuffle(edge, 2).reshape(batch, channels, 4, height, width)
            top_left, top_right, bottom_left, bottom_right = subcells.unbind(dim=2)
            left = 0.5 * (top_left + bottom_left)
            top = 0.5 * (top_left + top_right)
            right = 0.5 * (top_right + bottom_right)
            bottom = 0.5 * (bottom_left + bottom_right)
            return left, top, right, bottom

        # Parameter-free fallback keeps every learned parameter active under
        # DDP while supporting non-standard input sizes.
        aligned = F.interpolate(edge, size=target_size, mode="bilinear", align_corners=False)
        return aligned, aligned, aligned, aligned

    def forward(
        self,
        semantic_p3: torch.Tensor,
        edge_p2: torch.Tensor,
        cls_logits: torch.Tensor,
    ) -> torch.Tensor:
        if any(not isinstance(t, torch.Tensor) or t.ndim != 4 for t in (semantic_p3, edge_p2, cls_logits)):
            shapes = [getattr(t, "shape", None) for t in (semantic_p3, edge_p2, cls_logits)]
            raise ValueError(f"CGBDFusion expects three BCHW tensors, got {shapes}")
        if not (semantic_p3.shape[0] == edge_p2.shape[0] == cls_logits.shape[0]):
            raise ValueError(
                f"CGBDFusion batch sizes must match, got semantic={semantic_p3.shape}, "
                f"edge={edge_p2.shape}, cls={cls_logits.shape}"
            )

        target_size = semantic_p3.shape[-2:]
        semantic = self.semantic_encoder(semantic_p3)
        edge = self.edge_encoder(edge_p2)
        # Local contrast removes the slowly varying response that dominates
        # background regions while retaining signed boundary evidence.
        edge = edge - F.avg_pool2d(edge, 3, stride=1, padding=1)
        directional_edge = self._directional_subcells(edge, target_size)

        grouped_input = torch.cat(
            tuple(torch.cat((semantic, direction), dim=1) for direction in directional_edge),
            dim=1,
        )
        delta = self.delta_head(self.directional_fuse(grouped_input))

        confidence = cls_logits.detach().float().sigmoid().amax(dim=1, keepdim=True)
        confidence = confidence.to(dtype=delta.dtype)
        gate = self.confidence_floor + (1.0 - self.confidence_floor) * confidence
        return self.max_delta * gate * torch.tanh(delta)
