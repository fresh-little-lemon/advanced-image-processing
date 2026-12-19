"""Reproduce scene-paired percentile bootstrap intervals: python paired_bootstrap.py."""
import csv
from pathlib import Path

with Path(__file__).with_name("metrics.csv").open(newline="") as f:
    rows = [row for row in csv.DictReader(f) if row["condition"] == "brighter_B_and_noise"]
pairs = {}
for row in rows:
    values = pairs.setdefault(row["scene"], {})
    assert row["method"] not in values
    values[row["method"]] = float(row["psnr"]), 100 * float(row["focus_accuracy"])
assert len(pairs) == 24
baseline = "blind_denoise_gff"
state = 20261219
for method in ("r111", "hybrid_radius5", "hybrid_radius3"):
    diffs = [tuple(a-b for a, b in zip(d[method], d[baseline])) for d in pairs.values()]
    n = len(diffs)
    psnr, focus = [], []
    for _ in range(20_000):
        p = q = 0.
        for _ in range(n):
            state = (1664525 * state + 1013904223) % 2**32
            x, y = diffs[state * n // 2**32]
            p += x
            q += y
        psnr.append(p / n)
        focus.append(q / n)
    print(method, *(tuple(round(sorted(seq)[i], 3) for i in (500, 19499))
                    for seq in (psnr, focus)))
