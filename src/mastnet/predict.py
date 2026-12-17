"""Save detections for images or image directories."""
import argparse
import os
from pathlib import Path
os.environ.setdefault('YOLO_CONFIG_DIR', str(Path.cwd() / '.ultralytics'))
from .model import MASTNet

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--imgsz', type=int, default=800)
    a = p.parse_args()
    MASTNet(a.weights, task='detect').predict(source=a.source, device=a.device,
        imgsz=a.imgsz, save=True, save_txt=True, save_conf=True)
