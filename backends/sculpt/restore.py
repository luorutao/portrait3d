"""V4A: find defects on V3, rebuild the solid without flaps and tunnels, repair the marked spots.

Repairs refer to the cleaned V3 surface and are repeated only where defects are still found.
Movement is also limited against the measured surface that existed before any smoothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from defects import detect
from fairing import refill, relax
from geometry import edges_of, link_matrix, spread, to_surface
from regions import REGIONS
from scipy.spatial import cKDTree
from solid import remodel

sys.path.append(str(Path(__file__).parents[1] / "colmap"))
from meshio_lite import large_pieces, positions, read_ply  # noqa: E402

# Ball radii in print millimetres: thinner things go (opening), narrower gaps close (closing).
RADII = {
    "face": (("forehead", "cheeks", "chin", "jawline"), 1.6, 1.2),
    "fine": (("eyes", "nose", "lips"), 0.0, 0.0),
    "ears": (("ears",), 0.9, 0.9),
    "hair": (("hair",), 1.8, 2.5),
    "neck": (("neck",), 3.0, 3.0),
    "cloth": (("shoulders", "clothing"), 2.2, 3.0),
}
WAVELENGTH = dict(forehead=5, cheeks=5, chin=4.5, jawline=5, eyes=2, nose=2.5, lips=2, ears=3,
                  hair=5, neck=8, shoulders=6, clothing=6)  # fmt: skip
# Eyes, nose and lips: a crease looks like a pit to the detector, so repairs there stay tiny.
REPAIR_LIMIT = dict(forehead=2.0, cheeks=2.0, chin=1.2, jawline=1.2, eyes=0.15, nose=0.2, lips=0.15,
                    ears=0.8, hair=3.5, neck=4.0, shoulders=4.0, clothing=5.0)  # fmt: skip


def load_half(path: Path):
    table, f = read_ply(path)
    f = f[large_pieces(len(table), f, 0.1)]
    used, f = np.unique(f, return_inverse=True)
    return positions(table)[used], f.reshape(-1, 3).astype(np.int64)


def carry(q, p, fields: dict) -> dict:
    """Take per-vertex fields over from the nearest vertices of another mesh."""
    gap, index = cKDTree(p).query(q, k=4, workers=-1)
    weight = 1 / (gap + 1e-6)
    weight /= weight.sum(1, keepdims=True)
    result = {}
    for name, value in fields.items():
        shape = (len(q), 4) + (1,) * (value.ndim - 1)
        result[name] = np.sum(value[index] * weight.reshape(shape), 1)
    return result


def values(weights, table: dict, mm: float) -> np.ndarray:
    return np.exp(weights @ np.log([table[k] for k in REGIONS])) / mm


def repair(p, f, weights, mm, ground, halves, rounds: int = 4):
    """Refit marked spots from reliable surroundings until few are left."""
    link = link_matrix(len(p), edges_of(f))
    wavelength = values(weights, WAVELENGTH, mm)
    limit = values(weights, REPAIR_LIMIT, mm)
    limit[ground] = 1e-7
    marked = np.zeros(len(p), bool)
    q, log, first = p, [], None
    for k in range(rounds):
        found = detect(q, f, weights, mm, halves if k == 0 else None)
        if k == 0:
            first = found
            real = np.abs(found["heights"]).max(1) > 0  # which vertices were judged at all
            protected = (found["score"] == 0) & real
        new = found["mask"] & ~protected & ~ground
        print(f"RESULT round {k}: {found['mask'].sum()} marked vertices", flush=True)
        log.append(round(float(found["area"][found["mask"]].sum()), 1))
        if k and new.sum() < 0.002 * len(p):
            break
        # The rim of a pit is bent too, so widen the patch by about a millimetre.
        marked |= spread(new.astype(float), link, 10) > 0.02
        marked &= ~ground
        q = refill(p, f, marked, wavelength, limit)
        q[ground] = p[ground]
        q[:, 1] = np.maximum(q[:, 1], p[:, 1].min())
    return q, marked, first, log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--v3", type=Path, required=True)
    parser.add_argument("--mm", type=float, required=True, help="print millimetres per unit")
    parser.add_argument("--halves", type=Path, nargs=2, required=True)
    parser.add_argument("--step-mm", type=float, default=0.5)
    parser.add_argument("--solid", type=Path, help="reuse the cleaned solid of an earlier run")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    start = dict(np.load(args.start / "start.npz"))
    p, f, mm = np.load(args.v3).astype(float), start["f"], args.mm
    weights = start["weights"] / start["weights"].sum(1, keepdims=True)
    halves = [load_half(x) for x in args.halves]
    before = detect(p, f, weights, mm, halves)
    print("RESULT V3 defects", json.dumps(before["table"]), flush=True)

    radii = [
        (weights[:, [REGIONS.index(k) for k in names]].sum(1), a / mm, b / mm)
        for names, a, b in RADII.values()
    ]
    if args.solid:
        saved = np.load(args.solid)
        q, g, left = saved["q"], saved["g"], saved["left"]
    else:
        q, g, left = remodel(p, f, weights, radii, args.step_mm / mm)
        q = relax(q, g, 4)
        np.savez(args.output / "solid.npz", q=q, g=g, left=left)
    fields = carry(q, p, {k: start[k].astype(float) for k in ("trust", "strand", "agreement")}
                   | {"weights": weights, "moved": np.linalg.norm(p - start["p"], axis=1)})  # fmt: skip  # noqa: E501
    share = fields["weights"] / fields["weights"].sum(1, keepdims=True)
    floor = q[:, 1].min()
    ground = q[:, 1] < floor + 0.3 / mm
    q[ground, 1] = floor
    edges = edges_of(g)
    print(f"RESULT solid: {len(q)} vertices, Euler number {len(q) - len(edges) + len(g)}, "
          f"{(left > 0.5 / mm).mean():.1%} of vertices rebuilt", flush=True)  # fmt: skip
    fixed, marked, first, log = repair(q, g, share, mm, ground, halves)
    after = detect(fixed, g, share, mm, halves)
    print("RESULT V4A defects", json.dumps(after["table"]), "area per round", log, flush=True)
    away = to_surface(fixed, start["p"], f)[0]
    np.savez(args.output / "v4a.npz", p=fixed, f=g, cleaned=q, weights=share.astype(np.float32),
             trust=fields["trust"] * (left < 1.0 / mm), strand=fields["strand"],
             agreement=fields["agreement"], ground=ground, repaired=marked | (left > 0.5 / mm),
             score=after["score"], score_before=first["score"], from_start=away,
             landmarks=start["landmarks"])  # fmt: skip
    np.savez(args.output / "v3_defects.npz", score=before["score"], mask=before["mask"])
    report = {"v3": before["table"], "solid": first["table"], "v4a": after["table"], "log": log}
    (args.output / "defects.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
