"""Validation and held-out test metrics for MASTNet."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('YOLO_CONFIG_DIR', str(Path.cwd() / '.ultralytics'))
from .model import MASTNet


def detection_metrics(result):
    """Single-class TLB metrics at the validator's selected operating point."""
    output = {key: float(value) for key, value in result.results_dict.items()}
    precision, recall = float(result.box.mp), float(result.box.mr)
    output["metrics/F1(B)"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    output["metrics/AP75(B)"] = float(result.box.map75)
    return output


def main(split):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--imgsz', type=int, default=800)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--project', default='runs/MASTNet')
    args = parser.parse_args()
    result = MASTNet(args.weights, task='detect').val(data=args.data, split=split,
        imgsz=args.imgsz, batch=args.batch, device=args.device, workers=0,
        project=args.project, name=split, plots=True)
    output = detection_metrics(result)
    (Path(result.save_dir) / 'metrics.json').write_text(json.dumps(output, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main('val')
