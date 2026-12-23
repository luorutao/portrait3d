"""V5: repair the lower cheeks and the nose tip, and sculpt the eyes. Nothing else may change.

The frozen baseline is only read. Every vertex outside the approved places keeps its exact position,
and new vertices appear only around the eyes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import eyes as eye_tools
import numpy as np
from defects import patch_height, patches
from eyes import REACH, STYLES, ramp
from fairing import refill
from geometry import edges_of, face_normals, link_matrix, refine, spread, vertex_normals
from regions import REGIONS, load_cameras
from scipy.spatial import cKDTree

# Relief above these heights (print millimetres) is a bump or a dent on plain skin.
SKIN = {3.0: 0.025, 6.0: 0.05, 10.0: 0.12}
REACH_OF_SPOT = 0.35
CONTOUR_SIZE = 10.0  # at this size only compact spots count, so the jaw edge is left alone


def shares(weights, *names):
    return weights[:, [REGIONS.index(k) for k in names]].sum(1)


def lower_cheeks(p, weights, marks, mm: float) -> np.ndarray:
    """How far each vertex may change, 0 to 1: skin between ear and chin, below the nose."""
    allowed = ramp(shares(weights, "cheeks", "jawline"), 0.55, 0.85)
    return allowed * (1 - ramp(p[:, 1], marks[2, 1] - 1 / mm, marks[2, 1] + 2 / mm))


def compact(chosen, p, edges, area, mm: float) -> np.ndarray:
    """Keep connected spots that are small and roundish; long ones follow a natural contour."""
    label, count = patches(chosen, edges)
    if not count:
        return chosen
    keep = np.zeros(count, bool)
    for k in range(count):
        q = p[label == k] * mm
        if len(q) < 8:
            continue
        size = np.linalg.svd(q - q.mean(0), compute_uv=False)[:2]
        keep[k] = area[label == k].sum() < 60 and size[0] < 2.5 * max(size[1], 1e-9)
    return chosen & (label >= 0) & keep[np.maximum(label, 0)]


def vertex_area(p, f, mm: float) -> np.ndarray:
    corner = p[f] * mm
    size = np.linalg.norm(
        np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1
    )
    return np.bincount(f.ravel(), np.repeat(size / 6, 3), len(p))


def spots(p, f, where, mm: float, limits=None) -> tuple[np.ndarray, dict]:
    """Bumps and dents among the vertices `where`, and how large the relief is."""
    edges = edges_of(f)
    n = spread(vertex_normals(p, f), link_matrix(len(p), edges), 6)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
    area, i = vertex_area(p, f, mm), np.flatnonzero(where)
    marked, report = np.zeros(len(p), bool), {}
    for size, limit in (limits or SKIN).items():
        height = patch_height(p[i], n[i], p, size / mm, n) * mm
        row = {"rms_um": round(1000 * float(np.sqrt((height**2).mean()))),
               "p99_um": round(1000 * float(np.percentile(np.abs(height), 99)))}  # fmt: skip
        for kind, chosen in (("dents", height < -limit), ("bumps", height > limit)):
            mask = np.zeros(len(p), bool)
            mask[i[chosen]] = True
            if size >= CONTOUR_SIZE:
                mask = compact(mask, p, edges, area, mm)
            label, count = patches(mask, edges)
            big = np.bincount(label[label >= 0], area[label >= 0], count) > 0.4
            row[kind] = int(big.sum())
            if big.any():
                # The slopes of a bump belong to it as much as its top.
                core = mask & (label >= 0) & big[np.maximum(label, 0)]
                near = cKDTree(p[core]).query(p[i], distance_upper_bound=REACH_OF_SPOT * size / mm)[
                    0
                ]
                marked[i[np.isfinite(near)]] = True
        report[f"{size:g}mm"] = row
    return marked, report


def patch(p, f, marked, allowed, mm: float, limit: float) -> np.ndarray:
    """Replace marked spots by the least bent surface that joins their surroundings."""
    link = link_matrix(len(p), edges_of(f))
    bad = (spread(marked.astype(float), link, 4) > 0.03) & (allowed > 0.02)
    q = refill(p, f, bad, np.full(len(p), 1.2 / mm), limit / mm)
    # Exactly zero outside, so untouched vertices stay bit for bit the same.
    share = ramp(spread(bad.astype(float), link, 4), 0.05, 0.6) * allowed
    move = np.where(share[:, None] > 0, (q - p) * share[:, None], 0)
    return np.where(share[:, None] > 0, p + move, p)


def repair_cheeks(p, f, weights, marks, mm: float, rounds: int = 4):
    allowed = lower_cheeks(p, weights, marks, mm)
    where = allowed > 0.98  # relief at the border belongs to the mouth, neck or ears
    log, q = [], p
    marked = np.zeros(len(p), bool)
    for _ in range(rounds):
        found, report = spots(q, f, where, mm)
        log.append(report)
        if not found.any():
            break
        marked |= found
        q = patch(p, f, marked, allowed, mm, 0.8)
    log.append(spots(q, f, where, mm)[1])
    return q, log


def repair_nose_tip(p, f, marks, mm: float):
    """Fill the dent at the tip. Only outwards, so the nose cannot become shorter or narrower."""
    near = np.minimum(*(np.linalg.norm(p - marks[k], axis=1) for k in (1, 4))) * mm
    allowed, where = 1 - ramp(near, 2.5, 4.0), near < 2.5
    limits = {1.5: 0.02, 2.5: 0.04}
    log, start, link = [], p, link_matrix(len(p), edges_of(f))
    for _ in range(3):
        marked, report = spots(p, f, where, mm, limits)
        log.append(report)
        if not marked.any():
            break
        n = vertex_normals(p, f)
        q = patch(p, f, marked, allowed, mm, 0.6)
        q = np.where((np.sum((q - p) * n, 1) > 0)[:, None], q, p)
        # Taking only the outward part leaves a faint crease at its border.
        move = spread(np.sum((q - p) * n, 1), link, 3) * (allowed > 0)
        p = np.where((move > 1e-9)[:, None], p + move[:, None] * n, p)
    log.append(spots(p, f, where, mm, limits)[1])
    return np.where((allowed > 0)[:, None], p, start), log


def unfold(p, f, eye, rounds: int = 12, reach: float = REACH) -> np.ndarray:
    """Flatten small folds around an eye, so that the surface there is a plain height field."""
    x = eye.local(p)
    i = np.flatnonzero((np.abs(x) < [10, 7, 8]).all(1))
    free = np.zeros(len(p), bool)
    free[i] = eye.outside(x[i, 0], x[i, 1]) < reach
    near = f[free[f].any(1)]
    link = link_matrix(len(p), edges_of(near)) if len(near) else None
    start = x.copy()
    for _ in range(rounds):
        turned = near[face_normals(x, near)[0][:, 2] < 0.1]
        turned = turned[free[turned].any(1)]
        if not len(turned):
            break
        area = np.zeros(len(p))
        area[turned] = 1
        for _ in range(3):
            area = np.maximum(area, link @ area > 0)
        move = (area > 0) & free
        for _ in range(60):
            x[move] = (link @ x)[move]
    changed = (x != start).any(1)
    return np.where(changed[:, None], eye.world(x), p)


def add_eyes(p, f, found, style, mm: float, edge: float = 0.11):
    """Finer triangles around the eyes, then new heights there."""

    def wanted(a, b):
        middle, chosen = (a + b) / 2, np.zeros(len(a), bool)
        long = np.linalg.norm(a - b, axis=1) * mm > edge
        for eye in found:
            q = eye.local(middle)
            hit = np.flatnonzero(long & (np.abs(q) < [10, 7, 8]).all(1))
            chosen[hit] |= eye.outside(q[hit, 0], q[hit, 1]) < REACH
        return chosen

    for eye in found:
        p = unfold(p, f, eye)
    q, g, parents = refine(p, f, wanted)
    made = np.zeros(len(q))
    for eye in found:
        surface = eye_tools.height_of(eye, p, f)
        x = eye.local(q)
        i = np.flatnonzero((np.abs(x) < [10, 7, 8]).all(1))
        out = eye.outside(x[i, 0], x[i, 1])
        i, out = i[out < REACH], out[out < REACH]
        x = x[i]
        # A smooth surface through the old vertices instead of their flat triangles.
        smooth = surface(x[:, 0], x[:, 1])
        close = np.isfinite(smooth) & (np.abs(smooth - x[:, 2]) < 0.15)
        inside = 1 - ramp(out, REACH - 0.6, REACH)
        z = np.where(close, x[:, 2] + inside * (np.nan_to_num(smooth) - x[:, 2]), x[:, 2])
        x[:, 2], made[i] = eye_tools.sculpt_eye(eye, style, surface, x[:, 0], x[:, 1], z)
        moved = eye.world(x)
        old = i < len(p)
        same = np.abs(x[:, 2] - eye.local(q[i])[:, 2]) < 1e-9
        q[i] = np.where((old & same)[:, None], q[i], moved)
    return q, g, parents, made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--baseline", type=Path, required=True, help="frozen v4c.npz")
    parser.add_argument("--start", type=Path, required=True, help="start.npz, measured surface")
    parser.add_argument("--cameras", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    base, start = dict(np.load(args.baseline)), np.load(args.start)
    p, f, mm, marks = base["p"], base["f"], float(base["mm"]), base["landmarks"]
    report = {}
    q, report["cheeks"] = repair_cheeks(p, f, base["weights"].astype(float), marks, mm)
    q, report["nose_tip"] = repair_nose_tip(q, f, marks, mm)
    repaired = np.linalg.norm(q - p, axis=1) * mm
    found = eye_tools.measure(load_cameras(args.cameras), args.regions, marks, mm)
    report["eyes"] = []
    for eye in found:
        surface = eye_tools.height_of(eye, q, f)
        depth = eye_tools.place(eye, surface, eye_tools.height_of(eye, start["p"], start["f"]))
        report["eyes"].append(
            eye.spread_mm | {k: round(v, 2) for k, v in depth.items()}
            | {"iris_radius": round(eye.iris_radius, 2), "ball_radius": round(eye.radius, 2)}
        )  # fmt: skip
    for name, style in STYLES.items():
        x, g, parents, made = add_eyes(q, f, found, style, mm)
        old = len(p)
        untouched = (x[:old] == p).all(1)
        np.savez(args.output / f"{name}.npz", p=x, f=g, parents=parents[old:], sculpted=made,
                 repaired=repaired)  # fmt: skip
        report[name] = {"vertices": len(x), "unchanged_baseline_vertices": int(untouched.sum()),
                        "changed_baseline_vertices": int((~untouched).sum())}  # fmt: skip
    np.savez(args.output / "eyes.npz", **{
        f"{k}{i}": np.asarray(getattr(eye, k))
        for i, eye in enumerate(found)
        for k in ("origin", "axes", "outline", "iris", "iris_radius", "side", "height", "depth")
    })  # fmt: skip
    (args.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print("RESULT", json.dumps(report))


if __name__ == "__main__":
    main()
