"""Competitive Scale-Adaptive Fusion, CSFuse (manuscript Fig. 12)."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ChannelGate(nn.Module):
    """GAP -> adaptive odd-kernel Conv1d -> sigmoid -> channel weighting."""

    def __init__(self, channels: int, b: float = 1, gamma: float = 2):
        super().__init__()
        k = max(1, int(abs((math.log2(channels) + b) / gamma)))
        k += int(k % 2 == 0)
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate = self.conv(x.mean((2, 3)).unsqueeze(1)).squeeze(1).sigmoid()
        return x * gate[..., None, None]


class CoordGate(nn.Module):
    """Separate height and width pooling followed by directional gates."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.reduce = nn.Conv2d(channels, hidden, 1, bias=False)
        self.norm = nn.BatchNorm2d(hidden)
        self.to_h = nn.Conv2d(hidden, channels, 1, bias=False)
        self.to_w = nn.Conv2d(hidden, channels, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        along_h = x.mean(dim=3, keepdim=True)
        along_w = x.mean(dim=2, keepdim=True).transpose(2, 3)
        shared = F.relu(self.norm(self.reduce(torch.cat((along_h, along_w), dim=2))))
        gate_h, gate_w = shared.split((h, w), dim=2)
        return x * self.to_h(gate_h).sigmoid() * self.to_w(gate_w.transpose(2, 3)).sigmoid()


class CSFuse(nn.Module):
    """Fuse aligned (B,C1,H,W) and (B,C2,H,W) features into (B,C2,H,W).

    The mixing weights are 1+t and 1-t, where t=tanh(Conv1x1(cat(g1,g2))).
    Each of four channel groups uses shared interaction parameters. Its softmax
    covers L=(C2/4)*H*W entries and is multiplied by L to have unit mean.
    Recalibration statistics come from the gated input X.
    """

    def __init__(self, c1: int, c2: int, context_dilation: int = 2,
                 norm_groups: int = 4, eps: float = 1e-5):
        super().__init__()
        if c1 < 1 or c2 < 4 or c2 % 4:
            raise ValueError("c1 must be positive; c2 must be divisible by four.")
        self.groups = math.gcd(c2, norm_groups)
        self.eps = eps
        self.proj1, self.proj2 = nn.Conv2d(c1, c2, 1), nn.Conv2d(c2, c2, 1)
        self.mix = nn.Conv2d(c2 * 2, c2, 1)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)
        self.spatial_gate = nn.Conv2d(c2, 1, 1)
        # Hard comparison uses running statistics without trainable affine terms.
        self.threshold_norm = nn.BatchNorm2d(c2, affine=False)
        self.interact = nn.Conv2d(c2 // 4, c2 // 4, 1)
        self.gamma = nn.Parameter(torch.ones(c2, 1, 1))
        self.beta = nn.Parameter(torch.zeros(c2, 1, 1))
        self.strong = nn.Conv2d(c2, c2, 1)
        self.weak = nn.Sequential(nn.Conv2d(c2, c2, 3, padding=1, groups=c2),
                                  nn.Conv2d(c2, c2, 1))
        self.weak_gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c2, c2, 1),
                                       nn.ReLU(), nn.Softmax(dim=1))
        self.channel_gate = ChannelGate(c2)
        self.coord_gate = CoordGate(c2)
        self.context = nn.Sequential(
            nn.Conv2d(c2, c2, 3, padding=context_dilation,
                      dilation=context_dilation, groups=c2),
            nn.Conv2d(c2, c2, 1, bias=False))
        nn.init.zeros_(self.context[-1].weight)

    def group_competition(self, x: Tensor) -> Tensor:
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        weighted = []
        for part in x.chunk(4, dim=1):
            logits = self.interact(part).flatten(1).to(dtype)
            # Eq. 28 uses the signed mean, not mean(abs(logits)).
            normalizer = logits.mean(-1, keepdim=True) + self.eps
            normalizer = torch.where(normalizer.abs() < self.eps,
                                     torch.where(normalizer < 0, -self.eps, self.eps), normalizer)
            weights = (logits / normalizer).softmax(-1) * logits.shape[-1]
            weighted.append(part * weights.reshape_as(part).to(part.dtype))
        return torch.cat(weighted, dim=1)

    def recalibrate(self, competition: Tensor, reference: Tensor) -> Tensor:
        dtype = torch.float64 if reference.dtype == torch.float64 else torch.float32
        grouped = reference.to(dtype).reshape(reference.shape[0], self.groups, -1)
        mean = grouped.mean(-1, keepdim=True)
        std = (grouped.var(-1, unbiased=False, keepdim=True) + self.eps**2).sqrt()
        normalized = (competition.to(dtype).reshape_as(grouped) - mean) / (std + self.eps)
        return normalized.reshape_as(reference).to(reference.dtype) * self.gamma + self.beta

    def _threshold(self, x: Tensor) -> Tensor:
        if self.training and x.numel() // x.shape[1] == 1:
            return F.batch_norm(x, self.threshold_norm.running_mean,
                                self.threshold_norm.running_var, training=False,
                                eps=self.threshold_norm.eps).sigmoid()
        return self.threshold_norm(x).sigmoid()

    def forward(self, inputs, return_details: bool = False):
        x1, x2 = inputs
        if x1.shape[0] != x2.shape[0] or x1.shape[-2:] != x2.shape[-2:]:
            raise ValueError("Input batch and spatial dimensions must match.")
        g1, g2 = self.proj1(x1), self.proj2(x2)
        t = self.mix(torch.cat((g1, g2), dim=1)).tanh()
        mixed = (1 + t) * g1 + (1 - t) * g2
        x = self.spatial_gate(mixed).sigmoid() * mixed
        xg = self.recalibrate(self.group_competition(x), x)
        threshold = torch.maximum(self._threshold(g1), self._threshold(g2))
        reference = x.mean((2, 3), keepdim=True).sigmoid()
        mask = (reference >= threshold).to(x.dtype)
        strong_x, weak_x = mask * x, (1 - mask) * x
        strong = self.strong(strong_x)
        weak = self.weak(weak_x) * self.weak_gate(weak_x)
        y = self.coord_gate(xg + strong + weak + self.channel_gate(x))
        output = y + self.context(y)
        if return_details:
            return output, {"mix": t, "mask": mask, "gated": x, "recalibrated": xg,
                            "strong": strong, "weak": weak, "coordinate": y}
        return output
