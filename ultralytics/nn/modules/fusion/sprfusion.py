"""Shared-private reparameterized fusion for RGB and Edge features."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

from ultralytics.nn.extraction.c3k2_variants import MSDWResUnitV2
from ultralytics.nn.modules.conv import Conv

__all__ = ("SPRFusion",)


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the inference-equivalent kernel and bias of Conv2d+BatchNorm2d."""
    if conv.bias is None:
        conv_bias = torch.zeros(conv.weight.shape[0], device=conv.weight.device, dtype=conv.weight.dtype)
    else:
        conv_bias = conv.bias
    inv_std = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    kernel = conv.weight * inv_std.reshape(-1, 1, 1, 1)
    bias = bn.bias + (conv_bias - bn.running_mean) * inv_std
    return kernel, bias


class _SharedPrivateProjection(nn.Module):
    """Concat projection augmented by a foldable shared modality basis."""

    def __init__(self, channels: int, out_channels: int, max_shared_gain: float = 0.25) -> None:
        super().__init__()
        if channels <= 0 or out_channels <= 0:
            raise ValueError(f"Projection channels must be positive, got {channels}, {out_channels}")
        if max_shared_gain <= 0.0:
            raise ValueError(f"max_shared_gain must be positive, got {max_shared_gain}")

        self.channels = int(channels)
        self.out_channels = int(out_channels)
        self.max_shared_gain = float(max_shared_gain)

        # This is exactly the projection used after an ordinary raw Concat.
        self.private_joint = Conv(2 * channels, out_channels, 1, 1, act=False)

        # One kernel is applied to both modalities in a shared channel basis.
        # Zero kernel initialization makes the complete projection exactly the
        # raw-Concat baseline at initialization while retaining first-step
        # gradients through the non-zero bounded gain.
        self.shared_conv = nn.Conv2d(channels, out_channels, 1, 1, bias=False)
        self.shared_bn = nn.BatchNorm2d(out_channels)
        nn.init.zeros_(self.shared_conv.weight)

        initial_gain = min(0.10, 0.5 * self.max_shared_gain)
        ratio = max(min(initial_gain / self.max_shared_gain, 1.0 - 1e-6), 1e-6)
        self.shared_gain_param = nn.Parameter(torch.tensor(math.atanh(ratio), dtype=torch.float32))
        self.act = nn.SiLU(inplace=True)
        self.reparam = None

    @property
    def shared_gain(self) -> torch.Tensor:
        """Return the bounded signed strength of the shared projection."""
        return self.max_shared_gain * torch.tanh(self.shared_gain_param)

    def forward(self, rgb: torch.Tensor, edge: torch.Tensor) -> torch.Tensor:
        if self.reparam is not None:
            return self.act(self.reparam(torch.cat((rgb, edge), dim=1)))

        joint = self.private_joint(torch.cat((rgb, edge), dim=1))
        # Concatenating along the batch dimension gives RGB and Edge the same
        # kernel and the same normalization statistics without mixing samples.
        shared_pair = self.shared_bn(self.shared_conv(torch.cat((rgb, edge), dim=0)))
        shared_rgb, shared_edge = shared_pair.chunk(2, dim=0)
        return self.act(joint + self.shared_gain * (shared_rgb + shared_edge))

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the single 1x1 convolution equivalent in evaluation mode."""
        if self.reparam is not None:
            return self.reparam.weight, self.reparam.bias

        if hasattr(self.private_joint, "bn"):
            joint_kernel, joint_bias = _fuse_conv_bn(self.private_joint.conv, self.private_joint.bn)
        else:
            joint_kernel = self.private_joint.conv.weight
            joint_bias = self.private_joint.conv.bias
            if joint_bias is None:
                joint_bias = torch.zeros(
                    joint_kernel.shape[0], device=joint_kernel.device, dtype=joint_kernel.dtype
                )

        shared_kernel, shared_bias = _fuse_conv_bn(self.shared_conv, self.shared_bn)
        gain = self.shared_gain.detach().to(dtype=shared_kernel.dtype, device=shared_kernel.device)
        # The same shared affine transform is applied once to RGB and once to
        # Edge, hence two identical kernel halves and two bias contributions.
        shared_kernel = torch.cat((shared_kernel, shared_kernel), dim=1)
        return joint_kernel + gain * shared_kernel, joint_bias + 2.0 * gain * shared_bias

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        """Fold all training branches into one ordinary 1x1 convolution."""
        if self.reparam is not None:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        reparam = nn.Conv2d(2 * self.channels, self.out_channels, 1, 1, 0, bias=True)
        reparam = reparam.to(device=kernel.device, dtype=kernel.dtype)
        reparam.weight.copy_(kernel)
        reparam.bias.copy_(bias)
        self.reparam = reparam
        del self.private_joint
        del self.shared_conv
        del self.shared_bn
        del self.shared_gain_param


class SPRFusion(nn.Module):
    """Shared-Private Reparameterized Fusion.

    SPRFusion keeps the topology and nonlinear reconstruction of
    ``Concat + CSP_MSDWResV2``. Only the first 1x1 CSP projection is
    over-parameterized during training:

    ``private_joint([R; E]) + gain * (shared(R) + shared(E))``.

    The private joint projection preserves the full capacity of ordinary
    Concat, while the shared kernel encourages a homologous RGB/Edge channel
    basis. The complete projection folds into one dense 1x1 convolution for
    deployment, so inference topology and cost match the baseline fusion.
    """

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        num_blocks: int = 1,
        shortcut: bool = True,
        expansion: float = 0.5,
        partial_ratio: float = 0.5,
        reduction: int = 8,
        gamma_init: float = 0.10,
        max_shared_gain: float = 0.25,
    ) -> None:
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 2:
            raise ValueError(f"SPRFusion expects channels [RGB, Edge], got {inc}")
        c_rgb, c_edge = (int(c) for c in inc)
        ouc = int(ouc)
        num_blocks = int(num_blocks)
        if c_rgb != c_edge:
            raise ValueError(f"SPRFusion requires equal RGB/Edge widths, got {c_rgb} and {c_edge}")
        if min(c_rgb, ouc, num_blocks) <= 0:
            raise ValueError(
                f"SPRFusion channels and num_blocks must be positive, got inc={inc}, "
                f"ouc={ouc}, num_blocks={num_blocks}"
            )
        if not 0.0 < float(expansion) <= 1.0:
            raise ValueError(f"expansion must be in (0, 1], got {expansion}")

        hidden = int(ouc * float(expansion))
        if hidden <= 0:
            raise ValueError(f"SPRFusion hidden channels must be positive, got {hidden}")

        self.in_channels = (c_rgb, c_edge)
        self.out_channels = ouc
        self.c = hidden
        self.cv1 = _SharedPrivateProjection(c_rgb, 2 * hidden, max_shared_gain=max_shared_gain)
        self.cv2 = Conv((2 + num_blocks) * hidden, ouc, 1, 1)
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

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("SPRFusion expects [RGB_feature, Edge_feature]")
        rgb, edge = x
        if not all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in x):
            raise ValueError("SPRFusion inputs must be 4D torch tensors")
        if rgb.shape[0] != edge.shape[0] or rgb.shape[-2:] != edge.shape[-2:]:
            raise ValueError(f"SPRFusion requires matching batch/spatial shapes, got {rgb.shape} and {edge.shape}")
        if (rgb.shape[1], edge.shape[1]) != self.in_channels:
            raise ValueError(
                f"SPRFusion expected channels {self.in_channels}, got {(rgb.shape[1], edge.shape[1])}"
            )

        y = list(self.cv1(rgb, edge).chunk(2, dim=1))
        y.extend(block(y[-1]) for block in self.m)
        return self.cv2(torch.cat(y, dim=1))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        """Reparameterize the shared-private input projection in place."""
        self.eval()
        self.cv1.switch_to_deploy()
