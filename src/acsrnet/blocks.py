"""GSD-conditioned spatial/detail residual block (manuscript Fig. 7)."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class HighPass(nn.Module):
    """Fixed high-pass filter: x minus a normalized 3 x 3 binomial blur."""

    def __init__(self, channels: int):
        super().__init__()
        vector = torch.tensor([1.0, 2.0, 1.0])
        kernel = torch.outer(vector, vector) / 16.0
        self.register_buffer("kernel", kernel[None, None].repeat(channels, 1, 1, 1))
        self.channels = channels

    def forward(self, x: Tensor) -> Tensor:
        low = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"),
                       self.kernel.to(x.dtype), groups=self.channels)
        return x - low


class GSDEncoder(nn.Module):
    """Encode relative GSD, shape (B,) or (B, 1), as a (B, condition_dim) code."""

    def __init__(self, condition_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(1, hidden_dim), nn.SiLU(),
                                 nn.Linear(hidden_dim, condition_dim))

    def forward(self, relative_gsd: Tensor) -> Tensor:
        return self.mlp(relative_gsd.reshape(-1, 1))


class GCDResidualBlock(nn.Module):
    """Spatial/detail fusion, FiLM modulation, and a learnable residual scale.

    Spatial: dilated Conv3x3 -> SiLU -> Conv3x3.
    Detail: GroupNorm -> HighPass -> DWConv3x3 -> SiLU -> Conv1x1.
    Fused = Conv1x1(cat(spatial, detail)).
    gamma = tanh(Linear(z)[:C]); beta = Linear(z)[C:].
    Fout = Fin + alpha * (gamma * Fused + beta).
    """

    def __init__(self, channels: int, condition_dim: int = 64,
                 dilation: int = 2, norm_groups: int = 8, alpha_init: float = 0.1,
                 use_film: bool = True, use_detail: bool = True):
        super().__init__()
        self.use_film = bool(use_film)
        self.use_detail = bool(use_detail)
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1))
        if self.use_detail:
            self.detail = nn.Sequential(
                nn.GroupNorm(math.gcd(channels, norm_groups), channels),
                HighPass(channels),
                nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
                nn.SiLU(), nn.Conv2d(channels, channels, 1))
            self.fusion = nn.Conv2d(channels * 2, channels, 1)
        else:
            self.fusion = nn.Conv2d(channels, channels, 1)
        if self.use_film:
            self.affine = nn.Linear(condition_dim, channels * 2)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, x: Tensor, condition: Tensor | None = None) -> Tensor:
        spatial = self.spatial(x)
        if self.use_detail:
            fused = self.fusion(torch.cat((spatial, self.detail(x)), dim=1))
        else:
            fused = self.fusion(spatial)
        if self.use_film:
            gamma_raw, beta = self.affine(condition).chunk(2, dim=1)
            modulated = gamma_raw.tanh()[..., None, None] * fused + beta[..., None, None]
        else:
            modulated = fused
        return x + self.alpha * modulated
