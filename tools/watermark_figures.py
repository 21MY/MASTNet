"""Add a repeating text underprint to figures while preserving their dimensions.

Use a separate directory of original figures as input to avoid repeated stamping.
Multiply blending preserves black diagram text and lines over the watermark.
"""
import argparse
import math
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont


def resolve_font(path=None):
    candidates = [path] if path else [
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise FileNotFoundError("Supply a bold TrueType/OpenType font with --font.")


def watermark(image, font_path, text="MASTNET", opacity=.12, angle=30):
    if not text.strip() or not 0 < opacity <= 1:
        raise ValueError("Supply nonempty text and an opacity in (0,1].")
    width, height = image.size
    size = max(24, round(min(width, height) * .105))
    font = ImageFont.truetype(font_path, size)
    left, top, right, bottom = font.getbbox(text)
    pad = max(4, size // 4)
    stamp = Image.new("L", (right - left + 2 * pad, bottom - top + 2 * pad), 0)
    ImageDraw.Draw(stamp).text((pad - left, pad - top), text, font=font, fill=255)
    stamp = stamp.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    mask = Image.new("L", image.size, 0)
    dx, dy = round(stamp.width * 1.25), round(stamp.height * 1.3)
    for row in range(-math.ceil(height / dy), math.ceil(height / dy) + 1):
        for col in range(-math.ceil(width / dx), math.ceil(width / dx) + 1):
            x = round(width / 2 + col * dx + (row % 2) * dx / 2 - stamp.width / 2)
            y = round(height / 2 + row * dy - stamp.height / 2)
            mask.paste(stamp, (x, y), stamp)
    shade = mask.point(lambda value: 255 - round(value * opacity)).convert("RGB")
    result = ImageChops.multiply(image.convert("RGB"), shade)
    if "A" in image.getbands():
        result.putalpha(image.getchannel("A"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--text", default="MASTNET")
    parser.add_argument("--opacity", type=float, default=.12)
    parser.add_argument("--angle", type=float, default=30)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    if args.input_dir.resolve() == args.output_dir.resolve():
        parser.error("Use separate input/output directories to preserve the originals.")
    font_path = resolve_font(args.font)
    sources = sorted(p for p in args.input_dir.iterdir()
                     if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not sources:
        parser.error("No input figures found.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in sources:
        with Image.open(path) as source:
            result = watermark(source, font_path, args.text, args.opacity, args.angle)
            output = args.output_dir / path.name
            if path.suffix.lower() in (".jpg", ".jpeg"):
                result.save(output, quality=97, subsampling=0, optimize=True)
            else:
                result.save(output, optimize=True)
            print(f"{path.name}: {source.width}x{source.height}")


if __name__ == "__main__":
    main()
