"""DCSW backbone, contrast-conditioned wavelet downsampling and DSA-FPN."""
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules import Conv
from .wavelet_persistence import haar_dwt, WaveletPersistence


class CCWD(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.gate = nn.Conv2d(1, 3, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.project = Conv(c1 * 4, c2, 1)

    def forward(self, x):
        ll, *high = haar_dwt(x)
        magnitude = torch.cat(high, 1).abs().mean(1, keepdim=True)
        contrast = F.avg_pool2d(magnitude, 3, 1, 1, count_include_pad=False) - F.avg_pool2d(magnitude, 7, 1, 3, count_include_pad=False)
        gates = (2 * self.gate(contrast).sigmoid()).chunk(3, 1)
        return self.project(torch.cat([ll] + [h * g for h, g in zip(high, gates)], 1))


class CPWBlock(nn.Module):
    def __init__(self, c1, c2, downsample=False):
        super().__init__()
        self.downsample = downsample
        self.project = Conv(c1 * (4 if downsample else 1), c2, 1)
        self.persistence = WaveletPersistence(c2)
        self.residual = nn.Conv2d(c2, c2, 1)

    def forward(self, x):
        if self.downsample:
            x = torch.cat(haar_dwt(x), 1)
        x = self.project(x)
        return x + self.residual(self.persistence(x))


class SGF(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Conv2d(channels * 2, channels, 1)
        self.project = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, spatial, wavelet=None):
        if wavelet is None:
            spatial, wavelet = spatial
        attention = self.gate(torch.cat((spatial, wavelet), 1)).sigmoid()
        return spatial + self.gamma * self.project(attention * wavelet)


class ResizeLike(nn.Module):
    """Match a lateral feature exactly, including odd spatial dimensions."""
    def __init__(self, mode="nearest"):
        super().__init__()
        self.mode = mode

    def forward(self, inputs):
        feature, reference = inputs
        return F.interpolate(feature, size=reference.shape[-2:], mode=self.mode)
