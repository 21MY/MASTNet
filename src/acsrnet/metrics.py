"""RGB PSNR and Gaussian-window SSIM on intensities in [0,1]."""
import torch
from torch.nn import functional as F


def image_metrics(sr, hr, crop=4):
    if sr.shape != hr.shape or sr.ndim != 4 or sr.shape[1] != 3:
        raise ValueError("Metrics require matching Bx3xHxW RGB tensors.")
    if crop < 0 or min(sr.shape[-2:]) <= 2 * crop:
        raise ValueError("Invalid metric border crop for this image size.")
    if crop:
        sr, hr = sr[..., crop:-crop, crop:-crop], hr[..., crop:-crop, crop:-crop]
    sr, hr = sr.double(), hr.double()
    mse = (sr-hr).square().mean((1,2,3))
    psnr = -10 * torch.log10(mse)
    k = min(11, *sr.shape[-2:])
    k -= 1 - k % 2
    coordinate = torch.arange(k, device=sr.device, dtype=sr.dtype) - k//2
    window = torch.exp(-coordinate.square()/(2*1.5**2))
    window /= window.sum()
    kernel = torch.outer(window, window)[None,None].repeat(3,1,1,1)
    average = lambda x: F.conv2d(x, kernel, groups=3)
    m1, m2 = average(sr), average(hr)
    v1, v2 = average(sr.square())-m1.square(), average(hr.square())-m2.square()
    covariance = average(sr*hr)-m1*m2
    ssim = ((2*m1*m2+.01**2)*(2*covariance+.03**2) /
            ((m1.square()+m2.square()+.01**2)*(v1+v2+.03**2))).mean((1,2,3))
    return psnr, ssim
