"""Executable MASTNet YAML graph and pinned Ultralytics integration."""
from copy import copy, deepcopy
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
import yaml
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules import Conv, C2f, SPPF, C2PSA, Detect
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils import DEFAULT_CFG_DICT
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.tal import make_anchors
from ultralytics.utils.torch_utils import initialize_weights
from .modules import CCWD, CPWBlock, SGF, ResizeLike
from .csfuse import CSFuse
from .dynamic_auxiliary_loss import DynamicAuxiliaryBoxLoss
from .data import build_dataset, resolve_data_yaml

MODULES = {cls.__name__: cls for cls in
           (Conv, C2f, SPPF, C2PSA, Detect, CCWD, CPWBlock, SGF, CSFuse, ResizeLike)}


class AuxiliaryBboxLoss(BboxLoss):
    def __init__(self, reg_max, config):
        super().__init__(reg_max)
        self.dynamic = DynamicAuxiliaryBoxLoss(**config, reduction="none")

    def forward(self, pred_dist, pred_boxes, anchors, target_boxes, scores, score_sum, foreground):
        _, dfl = super().forward(pred_dist, pred_boxes, anchors, target_boxes,
                                 scores, score_sum, foreground)
        # Assignment/DFL use grid units; LDAB uses network-input pixels.
        pixels = self.anchor_strides.unsqueeze(0)
        p = (pred_boxes * pixels)[foreground]
        t = (target_boxes * pixels)[foreground]
        weights = scores.sum(-1)[foreground]
        loss = (self.dynamic(p, t, self.image_size) * weights).sum() / score_sum
        return loss, dfl


class DetectionLoss(v8DetectionLoss):
    def __init__(self, model):
        original_args = model.args
        if isinstance(original_args, dict):
            model.args = SimpleNamespace(**{**DEFAULT_CFG_DICT, **original_args})
        super().__init__(model)
        model.args = original_args
        cfg = {k: v for k, v in model.yaml["loss"].items()
               if k not in ("module", "box_format")}
        self.bbox_loss = AuxiliaryBboxLoss(self.reg_max, cfg).to(self.device)

    def __call__(self, predictions, batch):
        features = predictions[1] if isinstance(predictions, tuple) else predictions
        self.bbox_loss.anchor_strides = make_anchors(features, self.stride, .5)[1]
        self.bbox_loss.image_size = batch["img"].shape[-2:]
        return super().__call__(predictions, batch)


class MASTDetectionModel(DetectionModel):
    """YAML rows: [from, repeats, registered_module, explicit_args].

    C2f repeats count internal bottlenecks. Other rows use repeats=1.
    """
    def __init__(self, cfg=None, ch=3, nc=None, verbose=True):
        nn.Module.__init__(self)
        if cfg is None:
            raise ValueError("Pass configs/models/MASTNet.yaml explicitly.")
        self.yaml = deepcopy(cfg) if isinstance(cfg, dict) else yaml.safe_load(
            Path(cfg).read_text(encoding="utf-8"))
        if nc is not None:
            self.yaml["nc"] = nc
        self.yaml["ch"] = ch
        layers, save = [], set()
        for i, (source, repeats, name, arguments) in enumerate(self.yaml["backbone"] + self.yaml["head"]):
            if name not in MODULES:
                raise ValueError(f"Unknown YAML module: {name}")
            refs = source if isinstance(source, list) else [source]
            if any(j < -1 or j >= i for j in refs):
                raise ValueError(f"Layer {i} has a non-causal source: {source}")
            arguments = [self.yaml["nc"] if a == "nc" else a for a in arguments]
            if name == "C2f":
                layer = MODULES[name](*arguments, n=repeats)
            elif repeats == 1:
                layer = MODULES[name](*arguments)
            else:
                raise ValueError(f"Only C2f accepts repeats, at layer {i}")
            layer.i, layer.f, layer.type = i, source, name
            layer.np = sum(p.numel() for p in layer.parameters())
            layers.append(layer)
            save.update(j for j in refs if j != -1)
        if not isinstance(layers[-1], Detect):
            raise ValueError("The final graph node must be Detect.")
        self.model = nn.Sequential(*layers)
        self.save = sorted(save)
        self.names = {i: str(i) for i in range(self.yaml["nc"])}
        self.inplace, self.end2end = True, False
        self.stride = self.model[-1].stride = torch.tensor(self.yaml["strides"], dtype=torch.float32)
        self.args = SimpleNamespace(**DEFAULT_CFG_DICT)
        initialize_weights(self)
        self.model[-1].bias_init()

    def init_criterion(self):
        return DetectionLoss(self)


class MASTTrainer(DetectionTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        return build_dataset(self.args, img_path, batch, self.data, mode)

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return MASTValidator(self.test_loader, save_dir=self.save_dir,
                             args=copy(self.args), _callbacks=self.callbacks)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = MASTDetectionModel(cfg, nc=self.data["nc"], verbose=verbose)
        if weights is not None:
            model.load(weights)
        return model


class MASTValidator(DetectionValidator):
    def build_dataset(self, img_path, mode="val", batch=None):
        return build_dataset(self.args, img_path, batch, self.data, mode)


class MASTNet(YOLO):
    def train(self, **kwargs):
        if kwargs.get("data"):
            kwargs["data"] = resolve_data_yaml(kwargs["data"])
        return super().train(**kwargs)

    def val(self, **kwargs):
        if kwargs.get("data"):
            kwargs["data"] = resolve_data_yaml(kwargs["data"])
        return super().val(**kwargs)

    @property
    def task_map(self):
        mapping = super().task_map
        mapping["detect"]["model"] = MASTDetectionModel
        mapping["detect"]["trainer"] = MASTTrainer
        mapping["detect"]["validator"] = MASTValidator
        return mapping
