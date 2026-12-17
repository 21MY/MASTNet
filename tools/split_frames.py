"""Assign entire source frames to train/val, keeping explicitly named test sites held out."""
import argparse
import csv
from pathlib import Path
import random


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="CSV: source_id,image,site")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--test-sites", nargs="+", required=True)
    p.add_argument("--train-ratio", type=float, default=.7)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if not 0 < a.train_ratio < 1:
        p.error("train-ratio must lie in (0,1)")
    with a.input.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids, paths = set(), set()
    groups = {}
    for row in rows:
        image = (a.input.parent / row["image"]).resolve()
        if not row["source_id"] or row["source_id"] in ids or image in paths:
            raise ValueError("Duplicate frame IDs or physical image paths.")
        ids.add(row["source_id"])
        paths.add(image)
        row["image"] = str(image)
        groups.setdefault(row["site"], []).append(row)
    if not set(a.test_sites) <= groups.keys():
        raise ValueError("Every test site must occur in the frame inventory.")
    rng = random.Random(a.seed)
    for site, frames in sorted(groups.items()):
        if site in a.test_sites:
            for row in frames:
                row["split"] = "test"
            continue
        if len(frames) < 2:
            raise ValueError("Each training site needs at least two frames for a grouped split.")
        rng.shuffle(frames)
        cut = min(len(frames) - 1, max(1, round(len(frames) * a.train_ratio)))
        for i, row in enumerate(frames):
            row["split"] = "train" if i < cut else "val"
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source_id", "image", "site", "split"])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["source_id"]))


if __name__ == "__main__":
    main()
