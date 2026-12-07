"""Dual-semiring evidence fusion for RGB and Edge feature streams."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.extraction.c3k2_variants import MSDWResUnitV2
from ultralytics.nn.modules.conv import Conv

__all__ = ("DSEFusion", "DSEGeometry", "FGDSEFusion")


def _bounded_gain_parameter(initial: float, maximum: float, name: str) -> nn.Parameter:
    """Create an inverse-tanh parameter for a bounded signed scalar gain."""
    if maximum <= 0.0:
        raise ValueError(f"{name} maximum must be positive, got {maximum}")
    if abs(initial) >= maximum:
        raise ValueError(f"abs({name} initial) must be smaller than its maximum, got {initial}, {maximum}")
    return nn.Parameter(torch.tensor(math.atanh(initial / maximum), dtype=torch.float32))


class DSEGeometry(nn.Module):
    """Extract fine-resolution RGB/Edge consensus without fusing a detection carrier.

    The output is a compact P3 geometry tensor. It is consumed only by coarser
    FGDSEFusion stages and is never sent directly to the detection head.
    """

    def __init__(self, inc: Sequence[int], ouc: int) -> None:
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 2:
            raise ValueError(f"DSEGeometry expects channels [RGB, Edge], got {inc}")
        c_rgb, c_edge = (int(c) for c in inc)
        ouc = int(ouc)
        if min(c_rgb, c_edge, ouc) <= 0:
            raise ValueError(f"DSEGeometry channels must be positive, got inc={inc}, ouc={ouc}")

        self.in_channels = (c_rgb, c_edge)
        self.out_channels = ouc
        self.rgb_projection = Conv(c_rgb, ouc, 1, 1, act=False)
        self.edge_projection = Conv(c_edge, ouc, 1, 1, act=False)
        self.geometry_norm = nn.BatchNorm2d(ouc)
        self.geometry_act = nn.SiLU(inplace=True)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("DSEGeometry expects [RGB_P3, Edge_P3]")
        rgb, edge = x
        if not all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in x):
            raise ValueError("DSEGeometry inputs must be 4D torch tensors")
        if rgb.shape[0] != edge.shape[0] or rgb.shape[-2:] != edge.shape[-2:]:
            raise ValueError(f"DSEGeometry requires matching batch/spatial shapes, got {rgb.shape} and {edge.shape}")
        if (rgb.shape[1], edge.shape[1]) != self.in_channels:
            raise ValueError(
                f"DSEGeometry expected channels {self.in_channels}, got {(rgb.shape[1], edge.shape[1])}"
            )

        rgb = torch.tanh(self.rgb_projection(rgb))
        edge = torch.tanh(self.edge_projection(edge))
        geometry = (rgb.float() * edge.float()).to(dtype=rgb.dtype)
        return self.geometry_act(self.geometry_norm(geometry))


class DSEFusion(nn.Module):
    """Fuse modalities through union and intersection evidence without modality Concat.

    RGB and Edge are independently aligned to a bounded common evidence space.
    Two complementary algebraic paths are then evaluated pointwise:

    ``union = tau * logsumexp([rgb / tau, edge / tau]) - tau * log(2)``
    ``intersection = rgb * edge``

    The smooth union retains strong evidence from either modality, while the
    second-order intersection represents their joint activation. Independently
    projected evidence is combined by addition, not channel concatenation. The
    resulting single fused stream is reconstructed with MSDWResV2 units.

    Args:
        inc: Input channels ``[c_rgb, c_edge]``.
        ouc: Output channels.
        num_blocks: Number of MSDWResV2 reconstruction units.
        shortcut: Shortcut setting of the MSDWResV2 units.
        evidence_ratio: Common evidence width relative to ``ouc``.
        expansion: Hidden expansion ratio of the CSP-style reconstruction.
        partial_ratio: Fraction processed by multi-scale depthwise branches.
        reduction: Channel reduction used inside MSDWResV2.
        gamma_init: Initial MSDWResV2 residual scale.
        temperature: Smooth-union log-sum-exp temperature.
        intersection_gain_init: Initial scale of intersection evidence.
        max_intersection_gain: Absolute bound of intersection evidence scale.
    """

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        num_blocks: int = 1,
        shortcut: bool = True,
        evidence_ratio: float = 0.5,
        expansion: float = 0.5,
        partial_ratio: float = 0.5,
        reduction: int = 8,
        gamma_init: float = 0.10,
        temperature: float = 0.50,
        intersection_gain_init: float = 0.50,
        max_intersection_gain: float = 1.0,
    ) -> None:
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 2:
            raise ValueError(f"DSEFusion expects channels [RGB, Edge], got {inc}")
        c_rgb, c_edge = (int(c) for c in inc)
        ouc = int(ouc)
        num_blocks = int(num_blocks)
        if min(c_rgb, c_edge, ouc, num_blocks) <= 0:
            raise ValueError(
                f"DSEFusion channels and num_blocks must be positive, got inc={inc}, "
                f"ouc={ouc}, num_blocks={num_blocks}"
            )
        if not 0.0 < float(evidence_ratio) <= 1.0:
            raise ValueError(f"evidence_ratio must be in (0, 1], got {evidence_ratio}")
        if not 0.0 < float(expansion) <= 1.0:
            raise ValueError(f"expansion must be in (0, 1], got {expansion}")
        if float(temperature) <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if float(max_intersection_gain) <= 0.0:
            raise ValueError(f"max_intersection_gain must be positive, got {max_intersection_gain}")
        if abs(float(intersection_gain_init)) >= float(max_intersection_gain):
            raise ValueError(
                "abs(intersection_gain_init) must be smaller than max_intersection_gain, "
                f"got {intersection_gain_init} and {max_intersection_gain}"
            )

        evidence_channels = max(8, int(round(ouc * float(evidence_ratio))))
        hidden = max(8, int(ouc * float(expansion)))
        self.in_channels = (c_rgb, c_edge)
        self.out_channels = ouc
        self.evidence_channels = evidence_channels
        self.temperature = float(temperature)
        self.max_intersection_gain = float(max_intersection_gain)
        self._log_two = math.log(2.0)

        # Independent projections establish channel correspondence instead of
        # assuming independently learned RGB/Edge backbone channels are aligned.
        self.rgb_evidence = Conv(c_rgb, evidence_channels, 1, 1, act=False)
        self.edge_evidence = Conv(c_edge, evidence_channels, 1, 1, act=False)

        # Both decoders emit the first CSP projection width. Their outputs are
        # added before a shared normalization and activation, so modality
        # features are never channel-concatenated.
        projection_channels = 2 * hidden
        self.union_decoder = nn.Conv2d(evidence_channels, projection_channels, 1, 1, 0, bias=False)
        self.intersection_decoder = nn.Conv2d(
            evidence_channels, projection_channels, 1, 1, 0, bias=False
        )
        self.evidence_norm = nn.BatchNorm2d(projection_channels)
        self.evidence_act = nn.SiLU(inplace=True)

        gain_ratio = float(intersection_gain_init) / self.max_intersection_gain
        self.intersection_gain_param = nn.Parameter(
            torch.tensor(math.atanh(gain_ratio), dtype=torch.float32)
        )

        self.c = hidden
        self.m = nn.ModuleList(
            MSDWResUnitV2(
                hidden,
                partial_ratio=float(partial_ratio),
                reduction=int(reduction),
                gamma_init=float(gamma_init),
                shortcut=bool(shortcut),
            )
            for _ in range(num_blocks)
        )
        self.output = Conv((2 + num_blocks) * hidden, ouc, 1, 1)

    @property
    def intersection_gain(self) -> torch.Tensor:
        """Return the bounded, scale-specific intersection evidence gain."""
        return self.max_intersection_gain * torch.tanh(self.intersection_gain_param)

    def _dual_evidence(
        self, rgb: torch.Tensor, edge: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return numerically stable union and second-order intersection evidence."""
        rgb = torch.tanh(self.rgb_evidence(rgb))
        edge = torch.tanh(self.edge_evidence(edge))

        # logsumexp is evaluated in float32 under AMP. Centering by tau*log(2)
        # makes union(x, x) exactly x, avoiding an activation-dependent bias.
        dtype = rgb.dtype
        rgb32, edge32 = rgb.float(), edge.float()
        stacked = torch.stack((rgb32, edge32), dim=0)
        union = self.temperature * torch.logsumexp(stacked / self.temperature, dim=0)
        union = union - self.temperature * self._log_two
        intersection = rgb32 * edge32
        return union.to(dtype=dtype), intersection.to(dtype=dtype)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("DSEFusion expects [RGB_feature, Edge_feature]")
        rgb, edge = x
        if not all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in x):
            raise ValueError("DSEFusion inputs must be 4D torch tensors")
        if rgb.shape[0] != edge.shape[0] or rgb.shape[-2:] != edge.shape[-2:]:
            raise ValueError(f"DSEFusion requires matching batch/spatial shapes, got {rgb.shape} and {edge.shape}")
        if (rgb.shape[1], edge.shape[1]) != self.in_channels:
            raise ValueError(
                f"DSEFusion expected channels {self.in_channels}, got {(rgb.shape[1], edge.shape[1])}"
            )

        union, intersection = self._dual_evidence(rgb, edge)
        fused = self.union_decoder(union)
        fused = fused + self.intersection_gain * self.intersection_decoder(intersection)
        fused = self.evidence_act(self.evidence_norm(fused))

        y = list(fused.chunk(2, dim=1))
        y.extend(block(y[-1]) for block in self.m)
        # This is intra-stream CSP aggregation after fusion, not RGB/Edge Concat.
        return self.output(torch.cat(y, dim=1))


class FGDSEFusion(DSEFusion):
    """Fine-grained Geometry-carried Dual-Semiring Evidence Fusion.

    FGDSEFusion preserves DSEFusion's same-scale union and intersection paths,
    but adds fine P3 consensus geometry as a third input. Geometry is reduced
    to the current P4/P5 resolution with adaptive max pooling, which preserves
    sparse tiny-object peaks that average downsampling would erase. The three
    evidence paths are independently projected and combined only by addition.

    Args:
        inc: Input channels ``[c_rgb, c_edge, c_p3_geometry]``.
        geometry_gain_init: Initial fine-geometry contribution.
        max_geometry_gain: Absolute bound of the fine-geometry contribution.
        Other arguments are identical to DSEFusion.
    """

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        num_blocks: int = 1,
        shortcut: bool = True,
        evidence_ratio: float = 0.5,
        expansion: float = 0.5,
        partial_ratio: float = 0.5,
        reduction: int = 8,
        gamma_init: float = 0.10,
        temperature: float = 0.50,
        intersection_gain_init: float = 0.40,
        max_intersection_gain: float = 1.0,
        geometry_gain_init: float = 0.25,
        max_geometry_gain: float = 0.50,
    ) -> None:
        if not isinstance(inc, (list, tuple)) or len(inc) != 3:
            raise ValueError(f"FGDSEFusion expects channels [RGB, Edge, P3 geometry], got {inc}")
        channels = tuple(int(c) for c in inc)
        super().__init__(
            channels[:2],
            ouc,
            num_blocks=num_blocks,
            shortcut=shortcut,
            evidence_ratio=evidence_ratio,
            expansion=expansion,
            partial_ratio=partial_ratio,
            reduction=reduction,
            gamma_init=gamma_init,
            temperature=temperature,
            intersection_gain_init=intersection_gain_init,
            max_intersection_gain=max_intersection_gain,
        )
        self.in_channels = channels
        self.geometry_decoder = nn.Conv2d(channels[2], 2 * self.c, 1, 1, 0, bias=False)
        self.max_geometry_gain = float(max_geometry_gain)
        self.geometry_gain_param = _bounded_gain_parameter(
            float(geometry_gain_init), self.max_geometry_gain, "geometry_gain"
        )

    @property
    def geometry_gain(self) -> torch.Tensor:
        """Return the bounded fine-resolution geometry contribution."""
        return self.max_geometry_gain * torch.tanh(self.geometry_gain_param)

    @staticmethod
    def _pool_geometry(geometry: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
        """Preserve sparse peaks while reducing fine geometry to a coarser scale."""
        if geometry.shape[-2:] == target_size:
            return geometry
        if geometry.shape[-2] < target_size[0] or geometry.shape[-1] < target_size[1]:
            raise ValueError(
                f"FGDSEFusion geometry must be at least as fine as the target, got "
                f"{geometry.shape[-2:]} and {target_size}"
            )
        return F.adaptive_max_pool2d(geometry, target_size)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 3:
            raise ValueError("FGDSEFusion expects [RGB_feature, Edge_feature, P3_geometry]")
        rgb, edge, geometry = x
        if not all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in x):
            raise ValueError("FGDSEFusion inputs must be 4D torch tensors")
        if rgb.shape[0] != edge.shape[0] or rgb.shape[0] != geometry.shape[0]:
            raise ValueError(f"FGDSEFusion inputs must share batch size, got {[t.shape for t in x]}")
        if rgb.shape[-2:] != edge.shape[-2:]:
            raise ValueError(f"FGDSEFusion RGB/Edge spatial shapes must match, got {rgb.shape} and {edge.shape}")
        actual_channels = (rgb.shape[1], edge.shape[1], geometry.shape[1])
        if actual_channels != self.in_channels:
            raise ValueError(f"FGDSEFusion expected channels {self.in_channels}, got {actual_channels}")

        union, intersection = self._dual_evidence(rgb, edge)
        geometry = self._pool_geometry(geometry, rgb.shape[-2:])
        fused = self.union_decoder(union)
        fused = fused + self.intersection_gain * self.intersection_decoder(intersection)
        fused = fused + self.geometry_gain * self.geometry_decoder(geometry)
        fused = self.evidence_act(self.evidence_norm(fused))

        y = list(fused.chunk(2, dim=1))
        y.extend(block(y[-1]) for block in self.m)
        return self.output(torch.cat(y, dim=1))
