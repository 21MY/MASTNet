"""Generate rectangular x2/x3/x4 GCID pairs from a source-frame split CSV."""
import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import numpy as np
from .degradation import (DegradationParameters, read_rgb, write_rgb, gaussian_kernel,
                          incremental_blur, area_downsample, add_altitude_noise)


def read_sources(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("The source CSV is empty.")
    seen_ids, seen_paths = set(), set()
    for row in rows:
        if row["split"] not in ("train", "val", "test"):
            raise ValueError("Source split must be train, val or test.")
        row["image"] = (path.parent / row["image"]).resolve()
        if not row["source_id"] or row["source_id"] in seen_ids or row["image"] in seen_paths:
            raise ValueError("Duplicate source frame or source_id in the grouped split CSV.")
        seen_ids.add(row["source_id"])
        seen_paths.add(row["image"])
    rows = [row for row in rows if row["split"] != "test"]
    if not rows:
        raise ValueError("No train/val reference frames; test frames are excluded from synthesis.")
    return rows


def prepare(sources, profile, output, height=600, width=800, scales=(2, 3, 4),
            patches_per_image=1, seed=42):
    rows = read_sources(Path(sources))
    profile = json.loads(Path(profile).read_text(encoding="utf-8"))
    pools = {s: [DegradationParameters(**row["parameters"])
                 for row in profile["profiles"][str(s)]] for s in scales}
    if min(height, width, patches_per_image) < 1 or any(not pool for pool in pools.values()):
        raise ValueError("Positive patch dimensions/count and nonempty profiles are required.")
    if any(p.scale != s for s, pool in pools.items() for p in pool):
        raise ValueError("The profile strata do not match their declared scale.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "HR").mkdir()
    (output / "LR").mkdir()
    rng = np.random.default_rng(seed)
    records = {"train": [], "val": []}
    for frame_index, row in enumerate(rows):
        image = read_rgb(row["image"])
        ih, iw = image.shape[:2]
        # Retain a real source-image halo and enough room for the x3 canvas.
        maxh = max(math.ceil(height / s) * s for s in scales)
        maxw = max(math.ceil(width / s) * s for s in scales)
        if ih < maxh or iw < maxw:
            raise ValueError(f"Source too small for requested crop: {row['image']}")
        for patch in range(patches_per_image):
            # Uniform integer origin includes all phase offsets 0..3.
            y = int(rng.integers(0, ih - maxh + 1))
            x = int(rng.integers(0, iw - maxw + 1))
            for scale in scales:
                p = pools[scale][int(rng.integers(len(pools[scale])))]
                ph, pw = math.ceil(height / scale) * scale, math.ceil(width / scale) * scale
                hr = image[y:y + ph, x:x + pw].copy()
                radius = gaussian_kernel(p.sigma_x, p.sigma_y, p.theta).shape[0] // 2
                y0, x0 = max(0, y - radius), max(0, x - radius)
                context = image[y0:min(ih, y + ph + radius), x0:min(iw, x + pw + radius)]
                blurred = incremental_blur(context, p)[y - y0:y - y0 + ph, x - x0:x - x0 + pw]
                sample_seed = int(rng.integers(0, 2**63 - 1))
                low = add_altitude_noise(area_downsample(blurred, scale), p, np.random.default_rng(sample_seed))
                name = f"{frame_index:06d}_{patch:04d}_s{scale}.png"
                write_rgb(output / "HR" / name, hr)
                write_rgb(output / "LR" / name, low)
                records[row["split"]].append({"lr": "LR/" + name, "hr": "HR/" + name,
                    "scale": scale, "relative_gsd": float(scale), "altitude_m": scale * 4,
                    "source_id": row["source_id"], "site": row.get("site", ""),
                    "valid_hw": [height, width], "canvas_hw": [ph, pw],
                    "crop_xywh": [x, y, width, height], "phase_xy": [x % 4, y % 4],
                    "noise_seed": sample_seed, "parameters": asdict(p)})
    for split, values in records.items():
        (output / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in values), encoding="utf-8")
    (output / "preparation.json").write_text(json.dumps({"seed": seed, "height": height,
        "width": width, "scales": list(scales), "counts": {k: len(v) for k, v in records.items()},
        "x3_policy": "retain source context to the next integer canvas; valid_hw excludes the extra right column"}, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--height", type=int, default=600)
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--scales", type=int, nargs="+", choices=[2, 3, 4], default=[2, 3, 4])
    p.add_argument("--patches-per-image", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    prepare(**vars(a))


if __name__ == "__main__":
    main()
