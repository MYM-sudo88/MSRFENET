"""Channel optimal-transport alignment for independent mid-level modalities."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ("COTAFusion",)


class COTAFusion(nn.Module):
    """Align X channels to an RGB channel basis before mid-level reconstruction.

    Independently trained modality backbones have no reason to place equivalent
    semantics at the same channel index. COTA represents every channel by its
    pooled spatial response and obtains a soft one-to-one correspondence with
    Sinkhorn normalization. RGB is preserved exactly. X is moved only a bounded
    distance toward its transported representation, and the residual strength
    is initialized to zero, making the initial output exactly equal to Concat.

    Args:
        inc: Input channels ``[c_rgb, c_x]``. Both widths must be equal.
        descriptor_size: Spatial size used to describe each channel.
        sinkhorn_iterations: Number of alternating row/column normalizations.
        temperature: Cosine-similarity temperature used by channel transport.
        max_alignment: Maximum absolute residual alignment strength.
        alignment_init: Initial signed alignment strength.
        eps: Numerical stability constant.
    """

    def __init__(
        self,
        inc: Sequence[int],
        descriptor_size: int = 4,
        sinkhorn_iterations: int = 4,
        temperature: float = 0.10,
        max_alignment: float = 0.20,
        alignment_init: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 2:
            raise ValueError(f"COTAFusion expects channels [RGB, X], got {inc}")
        c_rgb, c_x = (int(channels) for channels in inc)
        if c_rgb <= 0 or c_x <= 0 or c_rgb != c_x:
            raise ValueError(f"COTAFusion requires equal positive RGB/X widths, got {inc}")
        if descriptor_size <= 0:
            raise ValueError(f"descriptor_size must be positive, got {descriptor_size}")
        if sinkhorn_iterations <= 0:
            raise ValueError(f"sinkhorn_iterations must be positive, got {sinkhorn_iterations}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if max_alignment <= 0.0 or max_alignment >= 1.0:
            raise ValueError(f"max_alignment must be in (0, 1), got {max_alignment}")
        if abs(alignment_init) >= max_alignment:
            raise ValueError(
                f"abs(alignment_init) must be smaller than max_alignment, got {alignment_init} vs {max_alignment}"
            )
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        self.channels = c_rgb
        self.descriptor_size = int(descriptor_size)
        self.sinkhorn_iterations = int(sinkhorn_iterations)
        self.temperature = float(temperature)
        self.max_alignment = float(max_alignment)
        self.eps = float(eps)

        ratio = float(alignment_init) / self.max_alignment
        self.alignment_parameter = nn.Parameter(torch.tensor(math.atanh(ratio), dtype=torch.float32))

    @property
    def alignment_strength(self) -> torch.Tensor:
        """Return the bounded signed transport strength."""
        return self.max_alignment * torch.tanh(self.alignment_parameter)

    def _channel_descriptors(self, feature: torch.Tensor) -> torch.Tensor:
        """Describe channels by centered, unit-normalized spatial responses."""
        descriptor = F.adaptive_avg_pool2d(
            feature.float(), (self.descriptor_size, self.descriptor_size)
        ).flatten(2)
        descriptor = descriptor - descriptor.mean(dim=2, keepdim=True)
        return F.normalize(descriptor, p=2.0, dim=2, eps=self.eps)

    def _channel_transport(self, rgb: torch.Tensor, x_modal: torch.Tensor) -> torch.Tensor:
        """Return a nearly doubly-stochastic RGB-to-X channel assignment."""
        rgb_descriptor = self._channel_descriptors(rgb)
        x_descriptor = self._channel_descriptors(x_modal)
        similarity = torch.bmm(rgb_descriptor, x_descriptor.transpose(1, 2))
        log_transport = similarity / self.temperature

        # Log-domain Sinkhorn normalization is stable under AMP and avoids the
        # early hard assignments produced by directly exponentiating logits.
        for _ in range(self.sinkhorn_iterations):
            log_transport = log_transport - torch.logsumexp(log_transport, dim=2, keepdim=True)
            log_transport = log_transport - torch.logsumexp(log_transport, dim=1, keepdim=True)
        return log_transport.exp()

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("COTAFusion expects [RGB_feature, X_feature]")
        rgb, x_modal = x
        if not isinstance(rgb, torch.Tensor) or not isinstance(x_modal, torch.Tensor):
            raise ValueError("COTAFusion inputs must be torch tensors")
        if rgb.ndim != 4 or x_modal.ndim != 4:
            raise ValueError(f"COTAFusion expects 4D inputs, got RGB={rgb.shape}, X={x_modal.shape}")
        if rgb.shape != x_modal.shape:
            raise ValueError(f"COTAFusion requires matching RGB/X shapes, got RGB={rgb.shape}, X={x_modal.shape}")
        if rgb.shape[1] != self.channels:
            raise ValueError(f"COTAFusion expected {self.channels} channels, got {rgb.shape[1]}")

        transport = self._channel_transport(rgb, x_modal)
        batch, channels, height, width = x_modal.shape
        aligned_x = torch.bmm(transport, x_modal.float().flatten(2))
        aligned_x = aligned_x.view(batch, channels, height, width).to(x_modal.dtype)

        strength = self.alignment_strength.to(x_modal.dtype)
        calibrated_x = x_modal + strength * (aligned_x - x_modal)
        return torch.cat((rgb, calibrated_x), dim=1)
