"""Validated multi-scale pair manifests and shape-homogeneous mini-batches."""
import json
import math
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler


class PairedDataset(Dataset):
    def __init__(self, manifest, fourfold_flips=False):
        manifest = Path(manifest)
        self.root = manifest.parent
        self.records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not self.records:
            raise ValueError(f"Empty pair manifest: {manifest}")
        self.keys = []
        for row in self.records:
            if row["scale"] not in (2, 3, 4):
                raise ValueError("Each scale must be 2, 3 or 4.")
            if not math.isfinite(float(row["relative_gsd"])) or row["relative_gsd"] <= 0:
                raise ValueError("relative_gsd must be positive and finite.")
            with Image.open(self.root / row["lr"]) as im:
                w, h = im.size
            with Image.open(self.root / row["hr"]) as im:
                hw, hh = im.size
            if (hw, hh) != (w * row["scale"], h * row["scale"]):
                raise ValueError(f"Mismatched same-footprint pair: {row['lr']}")
            vh, vw = row.get("valid_hw", [hh, hw])
            if not (0 < vh <= hh and 0 < vw <= hw):
                raise ValueError("valid_hw must lie inside the HR canvas.")
            self.keys.append((row["scale"], h, w, vh, vw))

        # Keep one copy of the manifest. ScaleBatches indexes the virtual views.
        self.views = ((), (-1,), (-2,), (-2, -1)) if fourfold_flips else ((),)
        self.keys *= len(self.views)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        view, base = divmod(index, len(self.records))
        dims = self.views[view]
        row = self.records[base]
        result = {}
        for key in ("lr", "hr"):
            with Image.open(self.root / row[key]) as image:
                pixels = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
            result[key] = torch.from_numpy(pixels).permute(2, 0, 1)
            if dims:
                result[key] = result[key].flip(dims)
        # The unused x3 column moves to the left under a horizontal flip.
        h, w = result["hr"].shape[-2:]
        vh, vw = self.keys[index][-2:]
        result["valid_yx"] = torch.tensor([h - vh if -2 in dims else 0,
                                           w - vw if -1 in dims else 0])
        result["gsd"] = torch.tensor(row["relative_gsd"], dtype=torch.float32)
        result["scale"] = row["scale"]
        result["valid_hw"] = torch.tensor(self.keys[index][-2:], dtype=torch.int64)
        return result


class ScaleBatches(Sampler):
    """Group samples by scale and geometry, keeping partial batches."""
    def __init__(self, keys, batch_size, seed=42):
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        self.groups = {}
        for i, key in enumerate(keys):
            self.groups.setdefault(tuple(key), []).append(i)
        self.batch_size, self.seed, self.epoch = batch_size, seed, 0

    def __len__(self):
        return sum(math.ceil(len(v) / self.batch_size) for v in self.groups.values())

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        batches = []
        for ids in self.groups.values():
            order = ids.copy()
            rng.shuffle(order)
            batches.extend(order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size))
        rng.shuffle(batches)
        return iter(batches)


def assert_disjoint(train, val):
    """Require source-frame IDs; catch frame and pair overlap before training."""
    def identities(dataset):
        if any(not row.get("source_id") for row in dataset.records):
            raise ValueError("All training/validation pairs need source_id for grouped splitting.")
        return {row["source_id"] for row in dataset.records}
    overlap = identities(train) & identities(val)
    if overlap:
        raise ValueError(f"Source-frame leakage across train/val: {sorted(overlap)[:5]}")
    for key in ("lr", "hr"):
        paths_a = {(train.root / row[key]).resolve() for row in train.records}
        paths_b = {(val.root / row[key]).resolve() for row in val.records}
        if paths_a & paths_b:
            raise ValueError(f"The same physical {key.upper()} file appears in train and validation.")
