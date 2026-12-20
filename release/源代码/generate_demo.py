"""Generate an original aligned focus pair, without external image files."""
import argparse
from pathlib import Path

from scipy.ndimage import gaussian_filter
import numpy as np
from PIL import Image, ImageDraw


def write_rgb(path, linear):
    srgb = np.where(linear <= 0.0031308, 12.92 * linear,
                    1.055 * np.maximum(linear, 0) ** (1 / 2.4) - 0.055)
    Image.fromarray(np.rint(255 * np.clip(srgb, 0, 1)).astype(np.uint8)).save(path)


def generate(output_directory):
    """Write the three original demo PNGs to a local directory."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    base = Image.new("RGB", (240, 160), (48, 65, 74))
    draw = ImageDraw.Draw(base)
    draw.rounded_rectangle((13, 20, 101, 135), radius=12, fill=(192, 76, 45))
    for x in range(22, 95, 8):
        draw.line((x, 50, x, 115), fill=(237, 204, 144), width=2)
    draw.ellipse((136, 22, 226, 137), fill=(82, 151, 118))
    for y in range(66, 104, 6):
        draw.line((150, y, 212, y), fill=(215, 238, 228), width=2)
    draw.text((27, 28), "NEAR", fill=(255, 236, 200))
    draw.text((162, 48), "FAR", fill=(246, 255, 247))
    raw = np.asarray(base, dtype=np.float64) / 255
    ref = np.where(raw <= 0.04045, raw / 12.92, ((raw + 0.055) / 1.055) ** 2.4)
    blurred = gaussian_filter(ref, sigma=(2.6, 2.6, 0))
    alpha = np.clip((132 - np.arange(ref.shape[1])) / 24, 0, 1)[None, :, None]
    near = alpha * ref + (1 - alpha) * blurred
    far = (1 - alpha) * ref + alpha * blurred
    for name, image in (("near-focus.png", near), ("far-focus.png", far),
                        ("all-in-focus-reference.png", ref)):
        write_rgb(output_directory / name, image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    generate(parser.parse_args().output_directory)


if __name__ == "__main__":
    main()
