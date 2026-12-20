"""Evaluate paired SR images by scale; optional LPIPS and NIQE use standard packages."""
import argparse
import json
from pathlib import Path
import torch
import yaml
from torch.utils.data import DataLoader
from .model import ACSRGenerator
from .data import PairedDataset
from .metrics import image_metrics


@torch.inference_mode()
def evaluate(model, loader, device, crop=4, perceptual=None, niqe=None, fixed_gsd=None):
    model.eval()
    buckets = {}
    for batch in loader:
        scale = int(batch["scale"][0])
        if not (batch["scale"] == scale).all():
            raise ValueError("Evaluation batches must share a scale.")
        gsd = batch["gsd"].to(device)
        if fixed_gsd is not None:
            gsd = torch.full_like(gsd, float(fixed_gsd))
        sr = model(batch["lr"].to(device), gsd, scale=scale).clamp(0, 1)
        hr = batch["hr"].to(device)
        h, w = (int(v) for v in batch["valid_hw"][0])
        sr, hr = sr[..., :h, :w], hr[..., :h, :w]
        psnr, ssim = image_metrics(sr, hr, crop)
        a, b = (sr[..., crop:-crop, crop:-crop], hr[..., crop:-crop, crop:-crop]) if crop else (sr, hr)
        rows = [{"psnr_rgb": float(p), "ssim_rgb": float(s)} for p, s in zip(psnr, ssim)]
        if perceptual is not None:
            distances = perceptual(a * 2 - 1, b * 2 - 1).flatten()
            for row, value in zip(rows, distances):
                row["lpips_alex"] = float(value)
        if niqe is not None:
            if min(a.shape[-2:]) < 192:
                raise ValueError("NIQE reporting requires images at least 192x192 after border cropping.")
            for row, sample in zip(rows, a):
                value = niqe(sample.unsqueeze(0))
                if not torch.isfinite(value).all():
                    raise ValueError("NIQE returned a non-finite score.")
                row["niqe"] = float(value)
        buckets.setdefault(str(scale), []).extend(rows)
    if not buckets:
        raise ValueError("Cannot evaluate an empty loader.")
    by_scale = {}
    for scale, rows in buckets.items():
        by_scale[scale] = {"images": len(rows), **{k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}}
    keys = next(iter(by_scale.values())).keys() - {"images"}
    return {"images": sum(v["images"] for v in by_scale.values()), "by_scale": by_scale,
            **{"macro_" + k: sum(v[k] for v in by_scale.values()) / len(by_scale) for k in sorted(keys)}}


def main(split=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default=split or "val")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fixed-gsd", type=float, choices=(1, 2, 3, 4),
                        help="Override conditioning only, keeping each pair’s upsampling head.")
    parser.add_argument("--quality", action="store_true", help="LPIPS-Alex and NIQE; installs/downloads metric weights separately")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    manifest = args.data.resolve().parent / config[args.split]
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    model = ACSRGenerator(**checkpoint["generator_config"]).to(args.device)
    model.load_state_dict(checkpoint["generator"])
    perceptual = niqe = None
    if args.quality:
        import lpips
        import pyiqa
        perceptual = lpips.LPIPS(net="alex").to(args.device).eval()
        niqe = pyiqa.create_metric("niqe", device=args.device)
    metrics = evaluate(model, DataLoader(PairedDataset(manifest), batch_size=1),
                       args.device, config.get("crop_border", 4), perceptual, niqe, fixed_gsd=args.fixed_gsd)
    metrics["conditioning"] = "manifest" if args.fixed_gsd is None else args.fixed_gsd
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
