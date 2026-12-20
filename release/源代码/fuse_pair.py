"""Fuse a prepared image pair using the course-paper algorithm."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from fuse_hybrid_pair import fuse_linear_pair as fuse_hybrid
from refinement import refined, relative_gain
from reliable_focus.core import decode_srgb, encode_srgb
from reliable_focus.crossfit_floor import estimate_crossfit
from reliable_focus.io import read_rgb


def paper_fusion(first, second, gain):
    gain = relative_gain(first, second) if gain is None else gain
    sigmas, _ = estimate_crossfit(first, second)
    return refined(first, second, gain, sigmas, support=True, correction=True), gain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--method", choices=("paper", "hybrid"), default="paper")
    parser.add_argument("--gain", type=float, help="second / first exposure ratio")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("output must be a .png path")
    if args.output.exists():
        parser.error("output already exists")
    if args.gain is not None and (not np.isfinite(args.gain) or args.gain <= 0):
        parser.error("--gain must be finite and positive")
    a, b = (decode_srgb(read_rgb(path, profile_policy="encoded_ignore"))
            for path in (args.first, args.second))
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3 or min(a.shape[:2]) < 16:
        parser.error("input images must be aligned RGB images with the same size, at least 16×16")
    func = paper_fusion if args.method == "paper" else fuse_hybrid
    output, gain = func(a, b, args.gain)
    image = Image.fromarray(np.rint(255 * np.clip(encode_srgb(output), 0, 1)).astype(np.uint8))
    with args.output.open("xb") as handle:
        image.save(handle, format="PNG")
    print(f"Method: {args.method}; second / first exposure gain: {gain:.8g}")


if __name__ == "__main__":
    main()
