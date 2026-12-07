"""Proposal-conditioned subcell Edge fusion for RGB+Edge tiny-object detection."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv

__all__ = ("PCSEFusion",)


class PCSEFusion(nn.Module):
    """Create a P3 localization feature from RGB proposals and shallow P2 Edge details.

    Inputs are ``[semantic_p3, rgb_query_p3, edge_p2]``. The first tensor is
    the normal neck feature and remains the output anchor. Candidate locations
    are selected exclusively from the RGB query, so strong background edges
    cannot open the routing mask. Shallow Edge-P2 features are converted to P3
    with pixel-unshuffle, preserving the four sub-cell quadrants that ordinary
    pooling would discard. The Edge correction is injected only at a sparse
    set of candidate locations using a straight-through top-k mask.

    This module is intended to feed the regression path of ``PCSEDetect``;
    classification continues to use the untouched semantic feature.
    """

    is_pcse_fusion = True

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        candidate_ratio: float = 0.05,
        temperature: float = 0.35,
        dilation: int = 1,
        hidden_ratio: float = 0.25,
        response_init: float = 0.25,
        prior_strength: float = 0.50,
        eps: float = 1e-6,
    ):
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 3:
            raise ValueError(f"PCSEFusion expects [semantic, RGB query, shallow Edge] channels, got {inc}")
        c_semantic, c_query, c_edge = (int(c) for c in inc)
        ouc = int(ouc)
        if min(c_semantic, c_query, c_edge, ouc) <= 0:
            raise ValueError(f"PCSEFusion channels must be positive, got inc={inc}, ouc={ouc}")
        if not 0.0 < candidate_ratio <= 1.0:
            raise ValueError(f"candidate_ratio must be in (0, 1], got {candidate_ratio}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if dilation < 1 or dilation % 2 == 0:
            raise ValueError(f"dilation must be a positive odd integer, got {dilation}")
        if not 0.0 < hidden_ratio <= 1.0:
            raise ValueError(f"hidden_ratio must be in (0, 1], got {hidden_ratio}")
        if not 0.0 < response_init <= 1.0:
            raise ValueError(f"response_init must be in (0, 1], got {response_init}")
        if prior_strength < 0.0 or eps <= 0.0:
            raise ValueError(f"prior_strength and eps must be non-negative/positive, got {prior_strength}, {eps}")

        hidden = max(16, int(round(min(c_query, c_edge, ouc) * hidden_ratio)))
        self.candidate_ratio = float(candidate_ratio)
        self.temperature = float(temperature)
        self.dilation = int(dilation)
        self.prior_strength = float(prior_strength)
        self.eps = float(eps)

        self.semantic_align = Conv(c_semantic, ouc, 1, 1) if c_semantic != ouc else nn.Identity()
        self.query_encoder = nn.Sequential(
            Conv(c_query, hidden, 1, 1),
            Conv(hidden, hidden, 3, 1, g=hidden),
        )
        self.proposal_head = nn.Conv2d(hidden, 1, 1, bias=True)

        self.edge_encoder = nn.Sequential(
            Conv(c_edge, hidden, 1, 1),
            Conv(hidden, hidden, 3, 1, g=hidden),
        )
        # Pixel-unshuffle turns each 2x2 P2 neighborhood into four channel
        # groups, retaining sub-cell geometry when moving to P3.
        self.subcell_project = Conv(4 * hidden, hidden, 1, 1)

        self.edge_transport = nn.Sequential(
            Conv(ouc + 2 * hidden, ouc, 1, 1),
            Conv(ouc, ouc, 3, 1, g=ouc),
            Conv(ouc, ouc, 1, 1, act=False),
        )

        # Start from RGB activation energy rather than an arbitrary tied top-k
        # ordering, while leaving the learned proposal branch trainable.
        nn.init.normal_(self.proposal_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.proposal_head.bias)
        nn.init.constant_(self.edge_transport[-1].bn.weight, float(response_init))
        nn.init.zeros_(self.edge_transport[-1].bn.bias)

    def _candidate_mask(self, logits: torch.Tensor) -> torch.Tensor:
        """Return an exact sparse mask in forward and a smooth surrogate in backward."""
        batch, _, height, width = logits.shape
        count = height * width
        keep = max(1, min(count, int(round(count * self.candidate_ratio))))
        flat = logits.flatten(1)
        topk = flat.topk(keep, dim=1, sorted=False).indices
        hard = torch.zeros_like(flat).scatter_(1, topk, 1.0).view(batch, 1, height, width)

        threshold = flat.gather(1, topk).amin(dim=1, keepdim=True).view(batch, 1, 1, 1).detach()
        soft = torch.sigmoid((logits - threshold) / self.temperature)
        if self.dilation > 1:
            padding = self.dilation // 2
            hard = F.max_pool2d(hard, self.dilation, stride=1, padding=padding)
            soft = F.max_pool2d(soft, self.dilation, stride=1, padding=padding)
        return hard + soft - soft.detach()

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 3:
            raise ValueError("PCSEFusion expects [semantic_p3, rgb_query_p3, edge_p2]")
        semantic, rgb_query, edge_p2 = x
        if any(not isinstance(t, torch.Tensor) or t.ndim != 4 for t in x):
            shapes = [getattr(t, "shape", None) for t in x]
            raise ValueError(f"PCSEFusion expects three BCHW tensors, got {shapes}")
        if not (semantic.shape[0] == rgb_query.shape[0] == edge_p2.shape[0]):
            raise ValueError(f"PCSEFusion batch sizes must match, got {[t.shape for t in x]}")

        target_size = semantic.shape[-2:]
        if rgb_query.shape[-2:] != target_size:
            rgb_query = F.interpolate(rgb_query, size=target_size, mode="bilinear", align_corners=False)

        semantic = self.semantic_align(semantic)
        query = self.query_encoder(rgb_query)
        learned_logits = self.proposal_head(query).float()

        # The detached energy prior prevents the mask learner from inflating
        # RGB activations merely to win the top-k competition.
        energy = query.float().square().mean(dim=1, keepdim=True).add(self.eps).sqrt().detach()
        mean = energy.mean(dim=(-2, -1), keepdim=True)
        std = energy.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(self.eps)
        proposal_logits = learned_logits + self.prior_strength * (energy - mean) / std
        candidate_mask = self._candidate_mask(proposal_logits).to(semantic.dtype)

        edge = self.edge_encoder(edge_p2)
        edge_detail = edge - F.avg_pool2d(edge, 3, stride=1, padding=1)
        if edge_detail.shape[-2] == 2 * target_size[0] and edge_detail.shape[-1] == 2 * target_size[1]:
            edge_detail = self.subcell_project(F.pixel_unshuffle(edge_detail, 2))
        else:
            edge_detail = F.interpolate(edge_detail, size=target_size, mode="bilinear", align_corners=False)
            # Reuse the same learned projection as the normal pixel-unshuffle
            # route. Keeping a separate fallback projection would leave its
            # parameters unused in every regular P2->P3 DDP iteration.
            edge_detail = self.subcell_project(edge_detail.repeat(1, 4, 1, 1))

        correction = self.edge_transport(torch.cat((semantic, query, edge_detail), dim=1))
        return semantic + candidate_mask * correction
