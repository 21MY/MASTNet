"""Train MASTNet or resume a checkpoint."""
import argparse
import os
from pathlib import Path
os.environ.setdefault('YOLO_CONFIG_DIR', str(Path.cwd() / '.ultralytics'))
import yaml
from .model import MASTNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    for key in ('model', 'data'):
        config[key] = str((args.config.resolve().parent / config[key]).resolve())
    config['project'] = str((args.config.resolve().parent / config['project']).resolve())
    model_path = config.pop('model')
    if args.resume:
        MASTNet(str(args.resume), task='detect').train(resume=True)
    else:
        MASTNet(model_path, task='detect').train(**config)


if __name__ == '__main__':
    main()
