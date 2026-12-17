"""Dynamic scale-adaptive auxiliary-box regression (manuscript Fig. 13)."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union

import torch
from torch import Tensor, nn


def box_iou_aligned(pred: Tensor, target: Tensor, eps: float = 1e-7) -> Tensor:
    """IoU of aligned xyxy boxes; output shape is boxes.shape[:-1]."""
    intersection_wh = (torch.minimum(pred[..., 2:], target[..., 2:])
                       - torch.maximum(pred[..., :2], target[..., :2])).clamp_min(0)
    intersection = intersection_wh.prod(-1)
    area_p = (pred[..., 2:] - pred[..., :2]).clamp_min(0).prod(-1)
    area_t = (target[..., 2:] - target[..., :2]).clamp_min(0).prod(-1)
    return intersection / (area_p + area_t - intersection).clamp_min(eps)


def auxiliary_boxes(boxes: Tensor, ratio: Tensor) -> Tensor:
    """Scale width and height by ratio about each box's unchanged center."""
    center = (boxes[..., :2] + boxes[..., 2:]) * 0.5
    half_size = (boxes[..., 2:] - boxes[..., :2]) * ratio[..., None] * 0.5
    return torch.cat((center - half_size, center + half_size), dim=-1)


class DynamicAuxiliaryBoxLoss(nn.Module):
    """L = 1 - IoU(aux_p, aux_gt) + lambda(s) * d²/c² + alpha*v.

    Coordinates are xyxy in image pixels. image_size is (H, W), or a tensor
    ending in (H, W) broadcastable to the box batch. s = w_gt*h_gt/(H*W).
    lambda(s) = lambda_min + (lambda_max-lambda_min)*exp(-lambda_gamma*s).
    distance_weight optionally supplies externally calculated lambda(s).
    Both auxiliary boxes use the ratio computed from the target area.
    c is the diagonal of the smallest box enclosing the ORIGINAL box pair.
    alpha uses original-box IoU and is detached as in CIoU.
    """

    def __init__(self, r_min: float, r_max: float, gamma: float,
                 lambda_min: float = 1.0, lambda_max: float = 2.0,
                 lambda_gamma: float = 4.0,
                 reduction: str = "mean", eps: float = 1e-7):
        super().__init__()
        if not 0 < r_min <= r_max or gamma < 0:
            raise ValueError("Require 0 < r_min <= r_max and gamma >= 0.")
        if reduction not in ("none", "mean", "sum"):
            raise ValueError("reduction must be none, mean, or sum.")
        if not 0 <= lambda_min <= lambda_max or lambda_gamma < 0:
            raise ValueError("Require 0 <= lambda_min <= lambda_max and lambda_gamma >= 0.")
        self.r_min, self.r_max, self.gamma = r_min, r_max, gamma
        self.lambda_min, self.lambda_max, self.lambda_gamma = lambda_min, lambda_max, lambda_gamma
        self.reduction, self.eps = reduction, eps

    def components(self, pred: Tensor, target: Tensor,
                   image_size: Union[Tuple[int, int], Tensor],
                   distance_weight: Optional[Union[float, Tensor]] = None) -> Dict[str, Tensor]:
        if pred.shape != target.shape or pred.shape[-1] != 4:
            raise ValueError("pred and target must have matching (..., 4) shapes.")
        dtype = torch.float64 if pred.dtype == torch.float64 else torch.float32
        p, t = pred.to(dtype), target.detach().to(dtype)
        hw = torch.as_tensor(image_size, device=p.device, dtype=dtype)
        wh_p = (p[..., 2:] - p[..., :2]).clamp_min(0)
        wh_t = (t[..., 2:] - t[..., :2]).clamp_min(0)
        scale = wh_t.prod(-1) / hw.prod(-1)
        ratio = self.r_min + (self.r_max - self.r_min) * torch.exp(-self.gamma * scale)
        auxiliary_p, auxiliary_t = auxiliary_boxes(p, ratio), auxiliary_boxes(t, ratio)
        dynamic_iou = box_iou_aligned(auxiliary_p, auxiliary_t, self.eps)
        original_iou = box_iou_aligned(p, t, self.eps)
        center_delta = (p[..., :2] + p[..., 2:] - t[..., :2] - t[..., 2:]) * 0.5
        enclosure = torch.maximum(p[..., 2:], t[..., 2:]) - torch.minimum(p[..., :2], t[..., :2])
        distance = center_delta.square().sum(-1) / enclosure.square().sum(-1).clamp_min(self.eps)
        v = (4.0 / math.pi**2) * (
            torch.atan(wh_t[..., 0] / wh_t[..., 1].clamp_min(self.eps))
            - torch.atan(wh_p[..., 0] / wh_p[..., 1].clamp_min(self.eps))
        ).square()
        alpha = (v / (1.0 - original_iou + v).clamp_min(self.eps)).detach()
        if distance_weight is None:
            distance_weight = self.lambda_min + (self.lambda_max - self.lambda_min) * torch.exp(-self.lambda_gamma * scale)
        weight = torch.as_tensor(distance_weight, device=p.device, dtype=dtype).detach()
        weight = torch.broadcast_to(weight, scale.shape)
        loss = 1.0 - dynamic_iou + weight * distance + alpha * v
        return {"loss": loss, "scale": scale, "ratio": ratio,
                "dynamic_iou": dynamic_iou, "original_iou": original_iou, "distance_weight": weight,
                "normalized_distance": distance, "aspect_penalty": alpha * v,
                "auxiliary_pred": auxiliary_p, "auxiliary_target": auxiliary_t}

    def forward(self, pred: Tensor, target: Tensor,
                image_size: Union[Tuple[int, int], Tensor],
                distance_weight: Optional[Union[float, Tensor]] = None) -> Tensor:
        loss = self.components(pred, target, image_size, distance_weight)["loss"]
        if self.reduction == "none":
            return loss
        if self.reduction == "sum" or loss.numel() == 0:
            return loss.sum()
        return loss.mean()
