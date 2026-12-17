"""Reconstruct an LR image with an explicit x2/x3/x4 head and relative GSD."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .model import ACSRGenerator


def load_generator(checkpoint, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ACSRGenerator(**saved["generator_config"]).to(device).eval()
    model.load_state_dict(saved["generator"])
    return model


@torch.inference_mode()
def reconstruct(model, source, relative_gsd, scale, device, output_hw=None):
    with Image.open(source) as image:
        pixels = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    lr = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(device)
    sr = model(lr, relative_gsd, scale=scale).squeeze(0).clamp(0, 1)
    if output_hw:
        h, w = output_hw
        if not (0 < h <= sr.shape[-2] and 0 < w <= sr.shape[-1]):
            raise ValueError("Output crop must fit inside the reconstructed canvas.")
        sr = sr[..., :h, :w]
    return np.rint(sr.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relative-gsd", type=float, required=True)
    parser.add_argument("--scale", type=int, choices=[2, 3, 4], required=True)
    parser.add_argument("--output-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model = load_generator(args.weights, args.device)
    pixels = reconstruct(model, args.input, args.relative_gsd, args.scale, args.device, args.output_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(args.output)


if __name__ == "__main__":
    main()
