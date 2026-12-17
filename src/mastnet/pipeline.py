"""Run ACSRNet reconstruction followed by MASTNet detection on LR image patches."""
import argparse
import json
from pathlib import Path
from PIL import Image
from acsrnet.predict import load_generator, reconstruct
from .model import MASTNet


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sr-weights", type=Path, required=True)
    p.add_argument("--det-weights", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scale", type=int, choices=[2, 3, 4], required=True)
    p.add_argument("--relative-gsd", type=float, required=True)
    p.add_argument("--output-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--conf", type=float, default=.25)
    a = p.parse_args()
    generator = load_generator(a.sr_weights, a.device)
    detector = MASTNet(str(a.det_weights), task="detect")
    files = sorted(v for v in a.source.iterdir() if v.suffix.lower() in (".png", ".jpg", ".jpeg")) if a.source.is_dir() else [a.source]
    if not files:
        raise ValueError("No input patches found.")
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "sr").mkdir()
    (a.output / "detections").mkdir()
    records = []
    for i, source in enumerate(files):
        pixels = reconstruct(generator, source, a.relative_gsd, a.scale, a.device, a.output_size)
        name = f"{i:06d}_{source.stem}.png"
        path = a.output / "sr" / name
        Image.fromarray(pixels).save(path)
        # Tuple imgsz preserves rectangular input; Ultralytics may stride-pad for prediction.
        result = detector.predict(source=str(path), device=a.device, conf=a.conf,
                                  imgsz=list(pixels.shape[:2]), verbose=False)[0]
        result.save(filename=str(a.output / "detections" / name))
        boxes = result.boxes
        xyxy = boxes.xyxy.cpu().tolist()
        records.append({"source": source.name, "scale": a.scale, "relative_gsd": a.relative_gsd,
            "sr_hw": list(pixels.shape[:2]), "boxes_xyxy_sr": xyxy,
            "boxes_xyxy_lr": [[v / a.scale for v in box] for box in xyxy],
            "confidence": boxes.conf.cpu().tolist(), "class_id": boxes.cls.int().cpu().tolist()})
    (a.output / "predictions.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
