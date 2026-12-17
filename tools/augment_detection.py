"""Make the paper's four offline flips; transform normalized YOLO boxes together."""
import argparse
from pathlib import Path
from PIL import Image, ImageOps


def augment(images, labels, output):
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    (output / "labels").mkdir()
    files = sorted(p for p in images.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not files:
        raise ValueError("No images found.")
    for path in files:
        rows = []
        for line in (labels / (path.stem + ".txt")).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls, cx, cy, w, h = line.split()
            box = list(map(float, (cx, cy, w, h)))
            if any(not 0 <= v <= 1 for v in box) or min(box[2:]) <= 0:
                raise ValueError(f"Invalid normalized box in {path.stem}")
            rows.append((int(cls), *box))
        with Image.open(path) as im:
            image = im.convert("RGB")
        for horizontal, vertical, name in ((False, False, "orig"), (True, False, "h"),
                                             (False, True, "v"), (True, True, "hv")):
            result = ImageOps.mirror(image) if horizontal else image.copy()
            if vertical:
                result = ImageOps.flip(result)
            result.save(output / "images" / f"{path.stem}__{name}.png")
            boxes = [f"{c} {1-x if horizontal else x:.9f} {1-y if vertical else y:.9f} {w:.9f} {h:.9f}\n"
                     for c, x, y, w, h in rows]
            (output / "labels" / f"{path.stem}__{name}.txt").write_text("".join(boxes), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    augment(**vars(a))
