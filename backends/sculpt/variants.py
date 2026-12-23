"""Three independent refinements of one starting mesh: conservative, balanced and sculpture.

Every variant starts from the measured surface itself, never from another variant, so
displacements cannot add up. No learned surface detail is used. Lengths are millimetres in a
print 180 mm tall; that is a chosen print size and says nothing about the size of the person.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from fairing import fair
from regions import REGIONS
from scipy.spatial import cKDTree

PRINT_MM = 180.0
# Shape shorter than `wavelength` goes; no vertex moves further than `limit`.
# The two photo halves (E012) put the harmless wavelength near 3.5 mm on eyes, nose and lips
# and 5-7 mm on cheeks, chin and jaw. V1 stays below it, V2 at it, V3 deliberately above it.
VARIANTS = {
    "v1-conservative": {
        "wavelength": dict(forehead=4, cheeks=4, chin=4, jawline=4.5, eyes=2, nose=2, lips=2,
                           ears=2.5, hair=3.5, neck=6, shoulders=5, clothing=5),
        "limit": dict(forehead=0.25, cheeks=0.25, chin=0.25, jawline=0.25, eyes=0.1, nose=0.12,
                      lips=0.1, ears=0.2, hair=0.4, neck=0.6, shoulders=0.6, clothing=0.6),
        "across": 0.5, "spike": 1.5,
    },
    "v2-balanced": {
        "wavelength": dict(forehead=6.5, cheeks=7.5, chin=6, jawline=7, eyes=3.2, nose=3.6,
                           lips=2.8, ears=4, hair=6.5, neck=13, shoulders=10, clothing=10),
        "limit": dict(forehead=0.5, cheeks=0.5, chin=0.4, jawline=0.5, eyes=0.2, nose=0.25,
                      lips=0.2, ears=0.4, hair=1.0, neck=1.5, shoulders=1.5, clothing=1.5),
        "across": 0.25, "spike": 1.0,
    },
    "v3-sculpture": {
        "wavelength": dict(forehead=10, cheeks=11, chin=9, jawline=10, eyes=4.2, nose=5,
                           lips=3.6, ears=5.5, hair=9, neck=20, shoulders=17, clothing=16),
        "limit": dict(forehead=0.8, cheeks=0.8, chin=0.7, jawline=0.8, eyes=0.3, nose=0.35,
                      lips=0.3, ears=0.6, hair=1.4, neck=3.0, shoulders=3.0, clothing=3.0),
        "across": 0.25, "spike": 0.8,
    },
}  # fmt: skip
# Creases are protected where identity depends on them; pits on plain skin are not creases.
CREASE = dict(eyes=40, nose=40, lips=40, ears=40, jawline=90, chin=120)


def blend(weights: np.ndarray, table: dict[str, float], other=None, log=True) -> np.ndarray:
    values = np.array([table.get(k, other) for k in REGIONS], float)
    return np.exp(weights @ np.log(values)) if log else weights @ values


def build(start: dict, name: str, unit_mm: float) -> tuple[np.ndarray, np.ndarray]:
    plan = VARIANTS[name]
    p, f, weights = start["p"], start["f"], start["weights"].astype(float)
    weights = weights / weights.sum(1, keepdims=True)
    wavelength = blend(weights, plan["wavelength"]) / unit_mm
    limit = blend(weights, plan["limit"]) / unit_mm
    unknown = 1 - np.clip(start["trust"] / 0.3, 0, 1)  # guesses may move further
    limit = limit * (1 + 2 * unknown)
    # Neck, hair and guesses beside the jaw may not carry the jawline with them.
    marks = start["landmarks"][np.isfinite(start["landmarks"][:, 0])]
    away = np.maximum(cKDTree(marks).query(p, workers=-1)[0] * unit_mm - 3, 0)
    limit = np.minimum(limit, (plan["limit"]["jawline"] + 0.2 * away) / unit_mm)
    limit = np.where(start["ground"], 1e-7, limit)
    hair = weights[:, REGIONS.index("hair")]
    clear = np.clip(start["agreement"] / 0.3, 0, 1) * hair
    across = 1 - (1 - plan["across"]) * clear[f].mean(1)
    strand = start["strand"][f]
    sign = np.sign(np.sum(strand * strand[:, :1], 2, keepdims=True))
    strand = (strand * np.where(sign == 0, 1, sign)).sum(1)
    rough = blend(
        weights, dict.fromkeys(("hair", "neck", "shoulders", "clothing"), 1.0), 0.0, False
    )
    spike = np.where(rough > 0.5, plan["spike"] / unit_mm, np.inf)
    q, d = fair(
        p, f, wavelength, limit, trust=start["trust"], keep=blend(weights, CREASE, 400.0),
        spike=spike, strand=strand, across=across, rounds=3,
    )  # fmt: skip
    q[start["ground"]] = p[start["ground"]]
    q[:, 1] = np.maximum(q[:, 1], p[:, 1].min())
    return q, np.linalg.norm(q - p, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", type=Path, required=True, help="output of prepare.py")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    os.environ.setdefault("NUMBA_NUM_THREADS", str(max(1, (os.cpu_count() or 3) // 3)))
    start = dict(np.load(args.start / "start.npz"))
    unit_mm = PRINT_MM / float(np.ptp(start["p"][:, 1]))
    with ProcessPoolExecutor(3, get_context("spawn")) as pool:
        made = list(pool.map(build, [start] * 3, VARIANTS, [unit_mm] * 3))
    for name, (q, moved) in zip(VARIANTS, made, strict=True):
        np.save(args.output / f"{name}.npy", q.astype(np.float32))
        print(f"RESULT {name}: moved p95 {np.percentile(moved, 95) * unit_mm:.2f} print mm, "
              f"max {moved.max() * unit_mm:.2f}")  # fmt: skip
    plan = {"print_mm": PRINT_MM, "mm_per_unit": unit_mm, "crease": CREASE, "variants": VARIANTS}
    (args.output / "settings.json").write_text(json.dumps(plan, indent=1) + "\n")


if __name__ == "__main__":
    main()
