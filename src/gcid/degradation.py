"""Altitude-stratified incremental degradation and calibration (manuscript Fig. 3).

I_LR = Area_s(I_HR * G(sigma_x, sigma_y, theta)) + n,
n ~ Normal(0, sigma_base**2 * s). Images use RGB intensities in [0, 1].
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image
from scipy import ndimage


@dataclass(frozen=True)
class DegradationParameters:
    scale: int
    sigma_x: float
    sigma_y: float
    theta: float
    sigma_base: float

    def __post_init__(self):
        if self.scale not in (2, 3, 4):
            raise ValueError("scale must be 2, 3, or 4.")
        if not all(math.isfinite(v) for v in (self.sigma_x, self.sigma_y, self.theta, self.sigma_base)):
            raise ValueError("Blur and noise parameters must be finite.")
        if min(self.sigma_x, self.sigma_y, self.sigma_base) < 0:
            raise ValueError("Standard deviations must be nonnegative.")
        if (self.sigma_x == 0) != (self.sigma_y == 0):
            raise ValueError("Use two positive blur sigmas, or two zeros for an identity kernel.")


def gaussian_kernel(sigma_x: float, sigma_y: float, theta: float,
                    truncate: float = 3.0) -> np.ndarray:
    """Normalized anisotropic Gaussian; sigmas are HR pixels, theta is radians."""
    if sigma_x == 0 and sigma_y == 0:
        return np.ones((1, 1), dtype=np.float64)
    radius = max(1, int(math.ceil(truncate * max(sigma_x, sigma_y))))
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    xp = math.cos(theta) * xx + math.sin(theta) * yy
    yp = -math.sin(theta) * xx + math.cos(theta) * yy
    kernel = np.exp(-0.5 * ((xp / sigma_x)**2 + (yp / sigma_y)**2))
    return kernel / kernel.sum()


def incremental_blur(image: np.ndarray, parameters: DegradationParameters) -> np.ndarray:
    kernel = gaussian_kernel(parameters.sigma_x, parameters.sigma_y, parameters.theta)
    return ndimage.convolve(image.astype(np.float64), kernel[..., None], mode="mirror")


def area_downsample(image: np.ndarray, scale: int) -> np.ndarray:
    """Exact non-overlapping s x s box integration, without resizing the footprint."""
    h, w, channels = image.shape
    if h % scale or w % scale:
        raise ValueError("Image height and width must be divisible by scale.")
    return image.reshape(h // scale, scale, w // scale, scale, channels).mean(axis=(1, 3))


def add_altitude_noise(image: np.ndarray, parameters: DegradationParameters,
                       rng: np.random.Generator) -> np.ndarray:
    """The noise STANDARD DEVIATION is sigma_base*sqrt(s)."""
    noise = rng.normal(0.0, parameters.sigma_base * math.sqrt(parameters.scale), image.shape)
    return image + noise


def degrade(image: np.ndarray, parameters: DegradationParameters,
            rng: np.random.Generator, clip: bool = True) -> np.ndarray:
    blurred = incremental_blur(image, parameters)
    downsampled = area_downsample(blurred, parameters.scale)
    result = add_altitude_noise(downsampled, parameters, rng)
    return np.clip(result, 0, 1) if clip else result


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0


def write_rgb(path: Path, image: np.ndarray):
    pixels = np.rint(np.clip(image, 0, 1) * 255.0).astype(np.uint8)
    Image.fromarray(pixels, "RGB").save(path)


def calibration_score(real: np.ndarray, expected: np.ndarray) -> float:
    """MAE(image) + 0.5*MAE(concatenated horizontal/vertical differences)."""
    image_error = np.abs(real - expected).mean()
    errors = [np.abs(np.diff(real, axis=axis) - np.diff(expected, axis=axis))
              for axis in (0, 1)]
    gradient_error = sum(e.sum() for e in errors) / sum(e.size for e in errors)
    return float(image_error + 0.5 * gradient_error)


def estimate_sigma_base(real: np.ndarray, expected: np.ndarray,
                        scale: int, flat_quantile: float = 0.25) -> float:
    """Estimate Gaussian sigma from residual MAD in low-gradient regions."""
    gray = expected.mean(axis=2)
    gy, gx = np.gradient(gray)
    gradient = np.hypot(gx, gy)
    mask = gradient <= np.quantile(gradient, flat_quantile)
    residual = (real - expected)[mask]
    centered = residual - np.median(residual, axis=0, keepdims=True)
    sigma_lr = np.median(np.abs(centered)) / 0.6744897501960817
    return float(sigma_lr / math.sqrt(scale))


def calibrate_pair(hr: np.ndarray, lr: np.ndarray, scale: int,
                   rng: np.random.Generator, trials: int = 128,
                   max_sigma_hr: float = 4.0) -> Dict:
    """Random-search incremental blur, followed by flat-region noise fitting."""
    if hr.shape != (lr.shape[0] * scale, lr.shape[1] * scale, lr.shape[2]):
        raise ValueError("Registered HR/LR pairs must have matching scale and footprint.")
    if min(lr.shape[:2]) < 2:
        raise ValueError("Calibration LR images must be at least 2 x 2.")
    if trials < 1 or max_sigma_hr < 0.1:
        raise ValueError("trials must be positive and max_sigma_hr must be at least 0.1.")
    candidates = [(0.0, 0.0, 0.0)]
    candidates.extend(zip(rng.uniform(0.1, max_sigma_hr, trials),
                          rng.uniform(0.1, max_sigma_hr, trials),
                          rng.uniform(0, math.pi, trials)))
    best_score, best_parameters, best_image = float("inf"), None, None
    for sx, sy, angle in candidates:
        parameters = DegradationParameters(scale, float(sx), float(sy), float(angle), 0.0)
        expected = area_downsample(incremental_blur(hr, parameters), scale)
        score = calibration_score(lr, expected)
        if score < best_score:
            best_score, best_parameters, best_image = score, parameters, expected
    fitted = asdict(best_parameters)
    fitted["sigma_base"] = estimate_sigma_base(lr, best_image, scale)
    return {"parameters": fitted, "score": best_score}


def calibrate_manifest(pairs_csv: Path, output: Path, trials: int,
                       max_sigma_hr: float, seed: int, mode: str = "altitude"):
    """CSV fields: hr, lr, scale. Relative paths are resolved beside the CSV."""
    rng = np.random.default_rng(seed)
    groups: Dict[str, List] = {}
    with pairs_csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("The calibration CSV must contain at least one pair.")
    if any(row.get("split", "train") != "train" for row in rows):
        raise ValueError("Calibration accepts training frames only, excluding validation/test scenes.")
    if mode == "shared":
        pairs = [(read_rgb(pairs_csv.parent / row["hr"]),
                  read_rgb(pairs_csv.parent / row["lr"]), int(row["scale"])) for row in rows]
        for hr, lr, scale in pairs:
            if hr.shape != (lr.shape[0] * scale, lr.shape[1] * scale, 3):
                raise ValueError("Shared calibration pairs must have matching scale and footprint.")
        if trials < 1 or max_sigma_hr < .1:
            raise ValueError("Provide positive trials and max_sigma_hr >= .1.")
        candidates = [(0., 0., 0.)] + list(zip(rng.uniform(.1, max_sigma_hr, trials),
            rng.uniform(.1, max_sigma_hr, trials), rng.uniform(0, math.pi, trials)))
        best = None
        for sx, sy, theta in candidates:
            expected = [area_downsample(incremental_blur(hr,
                DegradationParameters(scale, float(sx), float(sy), float(theta), 0)), scale)
                for hr, _lr, scale in pairs]
            score = float(np.mean([calibration_score(lr, synth) for (_hr, lr, _s), synth in zip(pairs, expected)]))
            if best is None or score < best[0]:
                sigma = float(np.mean([estimate_sigma_base(lr, synth, scale)
                    for (_hr, lr, scale), synth in zip(pairs, expected)]))
                best = (score, float(sx), float(sy), float(theta), sigma)
        for scale in sorted({s for _hr, _lr, s in pairs}):
            groups[str(scale)] = [{"parameters": asdict(DegradationParameters(scale, *best[1:])),
                                    "score": best[0], "fitted_on": "all training altitude strata"}]
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump({"format_version": 1, "mode": mode, "seed": seed,
                       "profiles": groups}, stream, indent=2)
        return
    for row in rows:
        hr_path = (pairs_csv.parent / row["hr"]).resolve()
        lr_path = (pairs_csv.parent / row["lr"]).resolve()
        scale = int(row["scale"])
        fitted = calibrate_pair(read_rgb(hr_path), read_rgb(lr_path), scale,
                                rng, trials, max_sigma_hr)
        fitted["hr"], fitted["lr"] = str(hr_path), str(lr_path)
        groups.setdefault(str(scale), []).append(fitted)
    profile = {"format_version": 1, "mode": mode, "seed": seed, "sigma_units": "HR pixels",
               "theta_units": "radians", "noise_units": "RGB [0,1]",
               "noise_variance": "sigma_base**2 * scale", "profiles": groups}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(profile, stream, ensure_ascii=False, indent=2)


def generate_dataset(input_dir: Path, profile_path: Path, output_dir: Path,
                     scale: int, lr_patch: int, patches_per_image: int, seed: int):
    """Sample parameter prototypes, then save same-footprint HR/LR PNG pairs.

    Blur includes a kernel-radius halo from the source image around each crop.
    For lr_patch=256, HR sizes are 512, 768, and 1024 for s=2, 3, and 4.
    """
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    prototypes = [DegradationParameters(**row["parameters"])
                  for row in profile["profiles"][str(scale)]]
    if not prototypes or any(p.scale != scale for p in prototypes):
        raise ValueError("The selected stratum must contain matching-scale prototypes.")
    files = sorted(p for p in input_dir.rglob("*")
                   if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"))
    if not files or lr_patch < 1 or patches_per_image < 1:
        raise ValueError("Provide source images and positive patch counts and dimensions.")
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "HR").mkdir()
    (output_dir / "LR").mkdir()
    rng = np.random.default_rng(seed)
    crop_size = lr_patch * scale
    with (output_dir / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for file_index, path in enumerate(files):
            with Image.open(path) as source_image:
                image = np.asarray(source_image.convert("RGB"))
            h, w = image.shape[:2]
            if h < crop_size or w < crop_size:
                raise ValueError(f"Source image is smaller than {crop_size} x {crop_size}: {path}")
            for patch_index in range(patches_per_image):
                index = int(rng.integers(len(prototypes)))
                parameters = prototypes[index]
                y = int(rng.integers(0, h - crop_size + 1))
                x = int(rng.integers(0, w - crop_size + 1))
                hr = image[y:y + crop_size, x:x + crop_size].astype(np.float64) / 255.0
                radius = gaussian_kernel(parameters.sigma_x, parameters.sigma_y, parameters.theta).shape[0] // 2
                y0, x0 = max(0, y - radius), max(0, x - radius)
                context = image[y0:min(h, y + crop_size + radius),
                                x0:min(w, x + crop_size + radius)].astype(np.float64) / 255.0
                blurred = incremental_blur(context, parameters)
                blurred_crop = blurred[y-y0:y-y0+crop_size, x-x0:x-x0+crop_size]
                lr_expected = area_downsample(blurred_crop, scale)
                sample_seed = int(rng.integers(0, 2**63 - 1))
                lr = add_altitude_noise(lr_expected, parameters, np.random.default_rng(sample_seed))
                name = f"{file_index:06d}_{patch_index:04d}_s{scale}.png"
                write_rgb(output_dir / "HR" / name, hr)
                write_rgb(output_dir / "LR" / name, lr)
                record = {"hr": "HR/" + name, "lr": "LR/" + name,
                          "source": str(path.resolve()), "crop_xywh": [x, y, crop_size, crop_size],
                          "phase_xy": [x % scale, y % scale], "scale": scale,
                          "relative_gsd": float(scale), "noise_seed": sample_seed,
                          "parameters": asdict(parameters)}
                manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
    (output_dir / "profile.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "run.json").write_text(json.dumps({"seed": seed, "scale": scale,
        "lr_patch": lr_patch, "patches_per_image": patches_per_image}, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    calibration = commands.add_parser("calibrate", help="Fit registered HR/LR image pairs")
    calibration.add_argument("--pairs", type=Path, required=True)
    calibration.add_argument("--output", type=Path, required=True)
    calibration.add_argument("--trials", type=int, default=128)
    calibration.add_argument("--max-sigma-hr", type=float, default=4.0)
    calibration.add_argument("--seed", type=int, default=42)
    calibration.add_argument("--mode", choices=["altitude", "shared"], default="altitude")
    generation = commands.add_parser("generate", help="Generate paired HR/LR patches")
    generation.add_argument("--input", type=Path, required=True)
    generation.add_argument("--profile", type=Path, required=True)
    generation.add_argument("--output", type=Path, required=True)
    generation.add_argument("--scale", type=int, choices=(2, 3, 4), required=True)
    generation.add_argument("--lr-patch", type=int, default=256)
    generation.add_argument("--patches-per-image", type=int, default=8)
    generation.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "calibrate":
        calibrate_manifest(args.pairs, args.output, args.trials, args.max_sigma_hr, args.seed, args.mode)
    else:
        generate_dataset(args.input, args.profile, args.output, args.scale,
                         args.lr_patch, args.patches_per_image, args.seed)


if __name__ == "__main__":
    main()
