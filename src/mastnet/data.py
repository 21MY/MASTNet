"""Exact rectangular inputs, portable data paths, and grouped-split validation."""
import csv
import hashlib
from pathlib import Path
import yaml
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.augment import Compose, LetterBox, Format


def validate_split_index(root, index):
    with Path(index).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    frames, sites, images = {}, {}, {}
    for row in rows:
        split = row["split"]
        if split not in ("train", "val", "test") or not row["source_id"] or not row["site"]:
            raise ValueError("Detection index requires source_id, site and train/val/test split.")
        frames.setdefault(split, set()).add(row["source_id"])
        sites.setdefault(split, set()).add(row["site"])
        image = (root / row["image"]).resolve()
        if not image.is_file() or image in images:
            raise ValueError(f"Missing or duplicate indexed image: {row['image']}")
        images[image] = split
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if frames.get(a, set()) & frames.get(b, set()):
            raise ValueError(f"Source-frame leakage across {a}/{b}.")
    if sites.get("test", set()) & (sites.get("train", set()) | sites.get("val", set())):
        raise ValueError("The independent test sites overlap training/validation sites.")
    if not frames.get("train") or not frames.get("val"):
        raise ValueError("Detection index needs nonempty train and validation groups.")
    return images


def resolve_data_yaml(path):
    """Ultralytics otherwise resolves relative path against its global datasets dir."""
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = (path.parent / cfg.get("path", ".")).resolve()
    cfg["path"] = str(root)
    if cfg.get("split_index"):
        index = root / cfg["split_index"]
        validate_split_index(root, index)
        cfg["split_index"] = str(index)
    output = Path.cwd() / ".ultralytics" / "resolved_data"
    output.mkdir(parents=True, exist_ok=True)
    target = output / (hashlib.sha256(str(path).encode()).hexdigest()[:16] + ".yaml")
    target.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return str(target)


class MASTDataset(YOLODataset):
    def build_transforms(self, hyp=None):
        # Training images are augmented offline and grouped by source frame.
        # Keep the 600x800 grid; default Ultralytics training uses a square grid.
        target_hw = tuple(self.data.get("input_hw", (600, 800)))
        if len(target_hw) != 2 or min(target_hw) < 32:
            raise ValueError("data.input_hw must be [height,width], both >=32.")
        return Compose([
            LetterBox(new_shape=target_hw, auto=False, scale_fill=False, scaleup=True),
            Format(bbox_format="xywh", normalize=True, batch_idx=True),
        ])


def build_dataset(cfg, img_path, batch, data, mode="train"):
    dataset = MASTDataset(img_path=img_path, imgsz=cfg.imgsz, batch_size=batch,
        augment=False, hyp=cfg, rect=False, cache=cfg.cache or None,
        single_cls=cfg.single_cls, stride=32, pad=0.0, task="detect",
        classes=cfg.classes, data=data, fraction=cfg.fraction if mode == "train" else 1.0)
    if data.get("split_index"):
        images = validate_split_index(Path(data["path"]), data["split_index"])
        expected = cfg.split if mode != "train" else "train"
        for image in dataset.im_files:
            if images.get(Path(image).resolve()) != expected:
                raise ValueError(f"Image missing from the {expected} split index: {image}")
    return dataset
