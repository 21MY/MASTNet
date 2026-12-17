"""Two-level wavelet persistence and directional residual enhancement (manuscript persistence diagram)."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

Bands = Tuple[Tensor, Tensor, Tensor, Tensor]


def haar_dwt(x: Tensor) -> Bands:
    """Orthonormal Haar DWT: (LL, LH, HL, HH), axes ordered (row, column).

    LH differentiates columns; HL differentiates rows. Odd dimensions receive
    one replicated sample on the bottom/right. Inversion crops to the input size.
    """
    h, w = x.shape[-2:]
    if h % 2 or w % 2:
        x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return ((a + b + c + d) * 0.5, (a - b + c - d) * 0.5,
            (a + b - c - d) * 0.5, (a - b - c + d) * 0.5)


def haar_iwt(bands: Bands, output_size=None) -> Tensor:
    """Inverse Haar transform, optionally cropped to (H, W)."""
    ll, lh, hl, hh = bands
    a = (ll + lh + hl + hh) * 0.5
    b = (ll - lh + hl - hh) * 0.5
    c = (ll + lh - hl - hh) * 0.5
    d = (ll - lh - hl + hh) * 0.5
    top = torch.stack((a, b), dim=-1).flatten(-2)
    bottom = torch.stack((c, d), dim=-1).flatten(-2)
    result = torch.stack((top, bottom), dim=-2).flatten(-3, -2)
    if output_size is not None:
        result = result[..., :output_size[0], :output_size[1]]
    return result


def persistence_map(fine: Tensor, coarse_up: Tensor, eps: float = 1e-6) -> Tensor:
    """P = |H1| |Up2(H2)| / (|H1|² + |Up2(H2)|² + eps)."""
    dtype = torch.float64 if fine.dtype == torch.float64 else torch.float32
    a, b = fine.to(dtype).abs(), coarse_up.to(dtype).abs()
    return a * b / (a.square() + b.square() + eps)


class DirectionalStripGate(nn.Module):
    """Depthwise strip response S followed by a pointwise sigmoid gate A.

    LH uses 1 x k, HL uses k x 1, and HH averages both directional responses.
    """

    def __init__(self, channels: int, orientation: str, kernel_size: int = 5):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")
        if orientation not in ("LH", "HL", "HH"):
            raise ValueError("orientation must be LH, HL, or HH.")
        self.orientation = orientation
        kernels = [(1, kernel_size)] if orientation == "LH" else [(kernel_size, 1)]
        if orientation == "HH":
            kernels = [(1, kernel_size), (kernel_size, 1)]
        self.strips = nn.ModuleList([
            nn.Conv2d(channels, channels, k, padding=(k[0] // 2, k[1] // 2),
                      groups=channels, bias=False) for k in kernels
        ])
        self.project = nn.Conv2d(channels, channels, 1)

    def forward(self, persistence: Tensor) -> Tensor:
        response = sum(conv(persistence) for conv in self.strips) / len(self.strips)
        return self.project(response).sigmoid()


class WaveletPersistence(nn.Module):
    """Fout = F + IWT(0, alpha*A_LH*LH, alpha*A_HL*HL, alpha*A_HH*HH).

    alpha is a shared learnable scalar initialized to zero. DWT2 is applied
    only to LL1. Coarse details are upsampled by nearest-neighbor replication.
    """

    def __init__(self, channels: int, strip_kernel: int = 5, eps: float = 1e-6):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(()))
        self.eps = eps
        self.gates = nn.ModuleDict({
            name: DirectionalStripGate(channels, name, strip_kernel)
            for name in ("LH", "HL", "HH")
        })

    def forward(self, x: Tensor, return_details: bool = False):
        # Wavelet sums and squared magnitudes are evaluated in at least FP32.
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        ll1, *fine = haar_dwt(x.to(work_dtype))
        _, *coarse = haar_dwt(ll1)
        updates, maps, gates = [], {}, {}
        for name, h1, h2 in zip(("LH", "HL", "HH"), fine, coarse):
            up = F.interpolate(h2, scale_factor=2, mode="nearest")
            up = up[..., :h1.shape[-2], :h1.shape[-1]]
            persistence = persistence_map(h1, up, self.eps)
            gate = self.gates[name](persistence.to(x.dtype))
            updates.append(self.alpha * gate.to(work_dtype) * h1)
            maps[name], gates[name] = persistence, gate
        residual = haar_iwt((torch.zeros_like(ll1), *updates), x.shape[-2:]).to(x.dtype)
        output = x + residual
        if return_details:
            return output, {"persistence": maps, "gates": gates, "residual": residual}
        return output
