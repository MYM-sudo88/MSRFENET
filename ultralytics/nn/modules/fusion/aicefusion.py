"""Asymmetric isolation-clutter Edge fusion for RGB+Edge detection."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.extraction.c3k2_variants import CSP_MSDWResV2

__all__ = ("AICEFusion",)


class AICEFusion(nn.Module):
    """Replace ``Concat + CSP_MSDWResV2`` at P4 or P5.

    Inputs are ``[rgb_deep, edge_deep, edge_shallow]``. The shallow Edge-P1
    tensor supplies parameter-free morphology statistics, while the deep Edge
    tensor remains the semantic feature being fused. P4 uses spatial isolation
    and density maps; P5 uses only an image-level clutter statistic because a
    tiny target no longer has meaningful boundary geometry at stride 32.

    All modulation coefficients are zero-initialized, making the initial
    forward exactly equivalent to the original ``Concat + CSP`` baseline.
    """

    is_aice_fusion = True

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        level: str = "p4",
        num_blocks: int = 1,
        max_modulation: float = 0.35,
        morphology_kernel: int = 9,
        expansion: float = 0.5,
        partial_ratio: float = 0.5,
        reduction: int = 8,
        gamma_init: float = 0.10,
        shortcut: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 3:
            raise ValueError(f"AICEFusion expects [RGB deep, Edge deep, Edge shallow] channels, got {inc}")
        c_rgb, c_edge, c_shallow = (int(c) for c in inc)
        ouc = int(ouc)
        level = str(level).lower()
        if min(c_rgb, c_edge, c_shallow, ouc) <= 0:
            raise ValueError(f"AICEFusion channels must be positive, got inc={inc}, ouc={ouc}")
        if level not in {"p4", "p5"}:
            raise ValueError(f"AICEFusion level must be 'p4' or 'p5', got {level}")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        if not 0.0 < max_modulation <= 1.0:
            raise ValueError(f"max_modulation must be in (0, 1], got {max_modulation}")
        if morphology_kernel < 3 or morphology_kernel % 2 == 0:
            raise ValueError(f"morphology_kernel must be an odd integer >= 3, got {morphology_kernel}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        self.level = level
        self.max_modulation = float(max_modulation)
        self.morphology_kernel = int(morphology_kernel)
        self.eps = float(eps)

        # Instantiate only parameters used by the selected level so every
        # parameter participates in each DDP iteration.
        if level == "p4":
            self.isolation_param = nn.Parameter(torch.zeros(1))
            self.density_param = nn.Parameter(torch.zeros(1))
        else:
            self.scene_param = nn.Parameter(torch.zeros(1))

        self.reconstruct = CSP_MSDWResV2(
            c_rgb + c_edge,
            ouc,
            n=num_blocks,
            shortcut=shortcut,
            e=expansion,
            partial_ratio=partial_ratio,
            reduction=reduction,
            gamma_init=gamma_init,
        )

    def _morphology(self, edge_shallow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return normalized saliency, local density, and isolated contour response."""
        saliency = edge_shallow.float().abs().mean(dim=1, keepdim=True)
        mean = saliency.mean(dim=(-2, -1), keepdim=True)
        std = saliency.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(self.eps)
        response = torch.sigmoid((saliency - mean) / std)

        kernel = self.morphology_kernel
        padding = kernel // 2
        density = F.avg_pool2d(response, kernel, stride=1, padding=padding, count_include_pad=False)
        peak = F.max_pool2d(response, 3, stride=1, padding=1)
        isolation = (peak - density).clamp_min(0.0)
        return saliency, density, isolation

    def _p4_gain(
        self,
        density: torch.Tensor,
        isolation: torch.Tensor,
        target_size: tuple[int, int],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        isolation = F.adaptive_max_pool2d(isolation, target_size)
        density = F.adaptive_avg_pool2d(density, target_size)
        isolation_scale = self.max_modulation * torch.tanh(self.isolation_param)
        density_scale = self.max_modulation * torch.tanh(self.density_param)
        gain = 1.0 + isolation_scale * isolation + density_scale * density
        return gain.clamp(1.0 - self.max_modulation, 1.0 + self.max_modulation).to(dtype=dtype)

    def _p5_gain(self, saliency: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # mean/RMS is close to one for spatially dense clutter and small for
        # sparse contours. Centering at 0.5 lets one signed coefficient learn
        # whether clean or cluttered scenes should trust the Edge backbone.
        mean = saliency.mean(dim=(-2, -1), keepdim=True)
        rms = saliency.square().mean(dim=(-2, -1), keepdim=True).add(self.eps).sqrt()
        clutter = (mean / rms).clamp(0.0, 1.0)
        scene_scale = self.max_modulation * torch.tanh(self.scene_param)
        gain = 1.0 + scene_scale * (0.5 - clutter)
        return gain.clamp(1.0 - self.max_modulation, 1.0 + self.max_modulation).to(dtype=dtype)

    @property
    def modulation_scales(self) -> dict[str, torch.Tensor]:
        """Expose bounded learned coefficients for post-training diagnosis."""
        if self.level == "p4":
            return {
                "isolation": self.max_modulation * torch.tanh(self.isolation_param),
                "density": self.max_modulation * torch.tanh(self.density_param),
            }
        return {"scene": self.max_modulation * torch.tanh(self.scene_param)}

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 3:
            raise ValueError("AICEFusion expects [rgb_deep, edge_deep, edge_shallow]")
        rgb, edge, edge_shallow = x
        if any(not isinstance(t, torch.Tensor) or t.ndim != 4 for t in x):
            shapes = [getattr(t, "shape", None) for t in x]
            raise ValueError(f"AICEFusion expects three BCHW tensors, got {shapes}")
        if rgb.shape[0] != edge.shape[0] or rgb.shape[0] != edge_shallow.shape[0]:
            raise ValueError(f"AICEFusion batch sizes must match, got {[t.shape for t in x]}")
        if rgb.shape[-2:] != edge.shape[-2:]:
            raise ValueError(f"AICEFusion deep RGB/Edge spatial shapes must match, got {rgb.shape} and {edge.shape}")

        saliency, density, isolation = self._morphology(edge_shallow)
        if self.level == "p4":
            gain = self._p4_gain(density, isolation, edge.shape[-2:], edge.dtype)
        else:
            gain = self._p5_gain(saliency, edge.dtype)
        calibrated_edge = edge * gain
        return self.reconstruct(torch.cat((rgb, calibrated_edge), dim=1))
