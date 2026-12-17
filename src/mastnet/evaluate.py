"""Validation and held-out test metrics for MASTNet."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('YOLO_CONFIG_DIR', str(Path.cwd() / '.ultralytics'))
from .model import MASTNet


def main(split):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--data', default=str(Path(__file__).with_name('data.yaml')))
    parser.add_argument('--imgsz', type=int, default=800)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--project', default='runs/MASTNet')
    args = parser.parse_args()
    result = MASTNet(args.weights, task='detect').val(data=args.data, split=split,
        imgsz=args.imgsz, batch=args.batch, device=args.device, workers=0,
        project=args.project, name=split, plots=True)
    output = {key: float(value) for key, value in result.results_dict.items()}
    (Path(result.save_dir) / 'metrics.json').write_text(json.dumps(output, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main('val')
