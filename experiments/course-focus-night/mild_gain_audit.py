"""Measure neutral-exposure detection and weak real gains on independent photo pairs."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from benchmark import estimate_crossfit, psnr, sha
from gain_gate_study import gain_with_consensus
from kodak24_transfer import focus_pair
from refinement import refined, relative_gain

GAINS = (0.94, 0.97, 1.0, 1.03, 1.06, 1.12)
NOISE = (0, 10)
SEED = 785981


def evaluate(job):
    idx, photo, data = job
    a, b, ref, _, _ = focus_pair(data / photo["file"], photo["sha256"], idx)
    a, b, ref = [x[::2, ::2].copy() for x in (a, b, ref)]
    results = []
    for sigma in NOISE:
        rng = np.random.default_rng(np.random.SeedSequence([SEED, idx, sigma]))
        n = rng.normal(0, sigma / 255, b.shape)
        for true_gain in GAINS:
            y = np.clip(true_gain * b + n, 0, 1)
            ordinary = relative_gain(a, y)
            gated, disp, threshold = gain_with_consensus(a, y)
            sigmas, _ = estimate_crossfit(a, y)
            gains = {"automatic": ordinary, "tile_consensus": gated, "oracle": true_gain}
            values = {g: float(psnr(ref, refined(a, y, g, sigmas, True, True)))
                      for g in set(gains.values())}
            for method, g in gains.items():
                results.append(dict(scene=photo["file"], true_gain=true_gain,
                                    second_image_noise_255=sigma, method=method,
                                    estimated_gain=g, gain_abs_log_error=abs(np.log(g / true_gain)),
                                    tile_dispersion=disp, threshold=threshold, psnr=values[g]))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    manifest = args.data / "manifest.json"
    photos = json.loads(manifest.read_text())
    assert len(photos) == 24
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(i, x, args.data) for i, x in enumerate(photos, 1)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for group in pool.map(evaluate, jobs):
            rows.extend(group)
            print(group[0]["scene"], flush=True)
    assert len(rows) == 24 * len(NOISE) * len(GAINS) * 3
    csv_path = args.output / "metrics.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for sigma in NOISE:
        for g in GAINS:
            cell = {m: [r for r in rows if r["method"] == m and
                        r["true_gain"] == g and r["second_image_noise_255"] == sigma]
                    for m in ("automatic", "tile_consensus", "oracle")}
            summary.append(dict(true_gain=g, noise_sigma_255=sigma,
                                estimates_not_one={m: sum(r["estimated_gain"] != 1 for r in v)
                                                   for m, v in cell.items()},
                                mean_abs_log_error={m: np.mean([r["gain_abs_log_error"] for r in v])
                                                    for m, v in cell.items()},
                                mean_psnr={m: np.mean([r["psnr"] for r in v]) for m, v in cell.items()}))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "protocol.json").write_text(json.dumps(dict(
        status="complete", scene_count=len(photos), seed=SEED,
        conditions={"true_gain": GAINS, "noise_sigma_255": NOISE},
        source="Kodak24 photos with constructed defocus, cropped by stride 2 after generating full-size pairs",
        manifest_sha256=sha(manifest), metrics_sha256=sha(csv_path),
        source_sha256={f:sha(Path(__file__).with_name(f)) for f in
            (Path(__file__).name, "gain_gate_study.py", "kodak24_transfer.py", "refinement.py")}),
        indent=2) + "\n")


if __name__ == "__main__":
    main()
