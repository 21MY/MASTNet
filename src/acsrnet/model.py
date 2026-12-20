"""Altitude-conditioned multi-scale super-resolution network (ACSRNet)."""

from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm

from .blocks import GCDResidualBlock, GSDEncoder


class ACSRGenerator(nn.Module):
    """GSD MLP -> eight GCD-RBs -> selected PixelShuffle head -> RGB residual.

    Input: RGB (B,3,H,W) and relative GSD (scalar or B values).
    Output: RGB (B,3,sH,sW), s in {2,3,4}. GSD conditions the shared features
    independently of the explicitly selected reconstruction factor.
    """

    def __init__(self, channels: int = 64, num_blocks: int = 8,
                 condition_dim: int = 64, dilation: int = 2,
                 norm_groups: int = 8, alpha_init: float = 0.1,
                 use_film: bool = True, use_detail: bool = True, scales=(2, 3, 4)):
        super().__init__()
        scales = tuple(int(s) for s in scales)
        if not scales or any(s not in (2, 3, 4) for s in scales):
            raise ValueError("scales must be a nonempty subset of 2, 3 and 4.")
        self.use_film = bool(use_film)
        self.use_detail = bool(use_detail)
        self.scales = scales
        self.config = dict(channels=channels, num_blocks=num_blocks,
                           condition_dim=condition_dim, dilation=dilation,
                           norm_groups=norm_groups, alpha_init=alpha_init,
                           use_film=self.use_film, use_detail=self.use_detail,
                           scales=list(scales))
        if self.use_film:
            self.encoder = GSDEncoder(condition_dim, condition_dim)
        self.input_conv = nn.Conv2d(3, channels, 3, padding=1)
        self.blocks = nn.ModuleList([
            GCDResidualBlock(channels, condition_dim, dilation, norm_groups, alpha_init,
                             use_film=self.use_film, use_detail=self.use_detail)
            for _ in range(num_blocks)
        ])
        self.body_conv = nn.Conv2d(channels, channels, 3, padding=1)
        upsamplers = {}
        if 2 in scales:
            upsamplers["2"] = nn.Sequential(
                nn.Conv2d(channels, channels * 4, 3, padding=1), nn.PixelShuffle(2))
        if 3 in scales:
            upsamplers["3"] = nn.Sequential(
                nn.Conv2d(channels, channels * 9, 3, padding=1), nn.PixelShuffle(3))
        if 4 in scales:
            upsamplers["4"] = nn.Sequential(
                nn.Conv2d(channels, channels * 4, 3, padding=1), nn.PixelShuffle(2),
                nn.Conv2d(channels, channels * 4, 3, padding=1), nn.PixelShuffle(2))
        self.upsamplers = nn.ModuleDict(upsamplers)
        self.output_conv = nn.Conv2d(channels, 3, 3, padding=1)

    def forward(self, lr: Tensor, relative_gsd, return_components: bool = False, scale: int = 4):
        scale = int(scale)
        if str(scale) not in self.upsamplers:
            raise ValueError(f"This generator was built for scales {self.scales}, not ×{scale}.")
        gsd = torch.as_tensor(relative_gsd, device=lr.device, dtype=lr.dtype).reshape(-1)
        if gsd.numel() == 1:
            gsd = gsd.expand(lr.shape[0])
        if gsd.numel() != lr.shape[0]:
            raise ValueError("relative_gsd must contain one value per image or a scalar.")
        if not torch.isfinite(gsd).all() or (gsd <= 0).any():
            raise ValueError("relative_gsd must be positive and finite.")
        condition = self.encoder(gsd) if self.use_film else None
        feature = self.input_conv(lr)
        for block in self.blocks:
            feature = block(feature, condition)
        residual = self.output_conv(self.upsamplers[str(scale)](self.body_conv(feature)))
        baseline = F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False)
        sr = baseline + residual
        if return_components:
            return {"sr": sr, "residual": residual, "baseline": baseline,
                    "condition": condition}
        return sr


class UNetDiscriminator(nn.Module):
    """Image-domain U-Net discriminator with spectral normalization.

    Three stride-two encoders reach H/8 x W/8. Bilinear decoder stages add
    matching encoder features. The output is a single-channel H x W logit map.
    """

    def __init__(self, channels: int = 64, use_sn: bool = True):
        super().__init__()
        self.use_sn = bool(use_sn)
        self.config = {"channels": channels, "use_sn": self.use_sn}

        def conv(*args, **kwargs):
            layer = nn.Conv2d(*args, **kwargs)
            return spectral_norm(layer) if self.use_sn else layer

        self.input_conv = nn.Conv2d(3, channels, 3, padding=1)
        self.down1 = conv(channels, channels * 2, 4, 2, 1, bias=False)
        self.down2 = conv(channels * 2, channels * 4, 4, 2, 1, bias=False)
        self.down3 = conv(channels * 4, channels * 8, 4, 2, 1, bias=False)
        self.up1 = conv(channels * 8, channels * 4, 3, padding=1, bias=False)
        self.up2 = conv(channels * 4, channels * 2, 3, padding=1, bias=False)
        self.up3 = conv(channels * 2, channels, 3, padding=1, bias=False)
        self.refine = nn.Sequential(
            conv(channels, channels, 3, padding=1, bias=False),
            nn.LeakyReLU(0.2),
            conv(channels, channels, 3, padding=1, bias=False),
            nn.LeakyReLU(0.2), nn.Conv2d(channels, 1, 3, padding=1))

    @staticmethod
    def _activate(x: Tensor) -> Tensor:
        return F.leaky_relu(x, negative_slope=0.2)

    def forward(self, image: Tensor) -> Tensor:
        x0 = self._activate(self.input_conv(image))
        x1 = self._activate(self.down1(x0))
        x2 = self._activate(self.down2(x1))
        x3 = self._activate(self.down3(x2))
        y2 = self._activate(self.up1(F.interpolate(x3, size=x2.shape[-2:], mode="bilinear",
                                                 align_corners=False))) + x2
        y1 = self._activate(self.up2(F.interpolate(y2, size=x1.shape[-2:], mode="bilinear",
                                                 align_corners=False))) + x1
        y0 = self._activate(self.up3(F.interpolate(y1, size=x0.shape[-2:], mode="bilinear",
                                                 align_corners=False))) + x0
        return self.refine(y0)


def discriminator_loss(real_logits: Tensor, fake_logits: Tensor) -> Tensor:
    """Logistic GAN discriminator objective, averaged across real/fake samples."""
    return (F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()) * 0.5


def generator_loss(fake_logits: Tensor, residual: Tensor, hr: Tensor, baseline: Tensor,
                   lambda_adv: float = 0.01, lambda_res: float = 1.0) -> Dict[str, Tensor]:
    """Non-saturating logistic adversarial loss and L1 residual reconstruction."""
    adversarial = F.softplus(-fake_logits).mean()
    reconstruction = F.l1_loss(residual, hr - baseline)
    return {"total": lambda_adv * adversarial + lambda_res * reconstruction,
            "adversarial": adversarial, "reconstruction": reconstruction}


def crop_valid(batch, height, width, origins=None):
    """Crop the same physical footprint from each transformed HR canvas."""
    if origins is None:
        return batch[..., :height, :width]
    if len(origins) != len(batch) or any(
            y < 0 or x < 0 or y + height > batch.shape[-2] or x + width > batch.shape[-1]
            for y, x in origins):
        raise ValueError("Invalid crop origins for the HR batch.")
    if batch.shape[-2:] == (height, width):
        return batch
    return torch.stack([sample[..., y:y + height, x:x + width]
                        for sample, (y, x) in zip(batch, origins)])


def train_step(generator: ACSRGenerator, discriminator: UNetDiscriminator,
               lr: Tensor, hr: Tensor, relative_gsd,
               optimizer_g: torch.optim.Optimizer, optimizer_d: torch.optim.Optimizer,
               lambda_adv: float = 0.01, lambda_res: float = 1.0,
               scale: int = 4, valid_hw=None, valid_yx=None) -> Dict[str, float]:
    """One discriminator update followed by one generator update."""
    generator.train()
    discriminator.train()
    scale = int(scale)
    if hr.shape[-2:] != (lr.shape[-2] * scale, lr.shape[-1] * scale):
        raise ValueError("HR dimensions must be scale times the LR dimensions.")
    prediction = generator(lr, relative_gsd, return_components=True, scale=scale)
    if valid_hw is not None:
        h, w = valid_hw
        if not (0 < h <= hr.shape[-2] and 0 < w <= hr.shape[-1]):
            raise ValueError("valid_hw must lie inside the HR canvas.")
        hr = crop_valid(hr, h, w, valid_yx)
        for key in ("sr", "residual", "baseline"):
            prediction[key] = crop_valid(prediction[key], h, w, valid_yx)
    optimizer_d.zero_grad(set_to_none=True)
    loss_d = discriminator_loss(discriminator(hr), discriminator(prediction["sr"].detach()))
    loss_d.backward()
    optimizer_d.step()
    optimizer_d.zero_grad(set_to_none=True)

    flags = [parameter.requires_grad for parameter in discriminator.parameters()]
    for parameter in discriminator.parameters():
        parameter.requires_grad_(False)
    # eval fixes spectral-normalization power-iteration buffers during the G step.
    discriminator.eval()
    optimizer_g.zero_grad(set_to_none=True)
    terms = generator_loss(discriminator(prediction["sr"]), prediction["residual"],
                           hr, prediction["baseline"], lambda_adv, lambda_res)
    terms["total"].backward()
    optimizer_g.step()
    for parameter, flag in zip(discriminator.parameters(), flags):
        parameter.requires_grad_(flag)
    discriminator.train()
    return {"discriminator": float(loss_d.detach()),
            **{name: float(value.detach()) for name, value in terms.items()}}
