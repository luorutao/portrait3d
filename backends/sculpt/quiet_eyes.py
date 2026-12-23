"""V5D: the eyelids of V4C with calm eyes, on top of the accepted cheek and nose repairs."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import eyes as eye_tools
import numpy as np
from eyes import QUIET
from geometry import refine
from local_repair import unfold
from regions import load_cameras

MARGIN = 0.6  # finer triangles reach this far beyond the eyelid opening


def inside_box(q):
    return (np.abs(q) < [10, 7, 8]).all(1)


def add_quiet_eyes(p, f, found, style, mm: float, edge: float = 0.11):
    def wanted(a, b):
        middle, chosen = (a + b) / 2, np.zeros(len(a), bool)
        long = np.linalg.norm(a - b, axis=1) * mm > edge
        for eye in found:
            q = eye.local(middle)
            hit = np.flatnonzero(long & inside_box(q))
            chosen[hit] |= eye.outside(q[hit, 0], q[hit, 1]) < MARGIN
        return chosen

    for eye in found:  # tiny folds in the corners; the lids are not touched
        p = unfold(p, f, eye, reach=0.0)
    q, g, parents = refine(p, f, wanted)
    made = np.zeros(len(q))
    for eye in found:
        x = eye.local(q)
        i = np.flatnonzero(inside_box(x))
        out = eye.outside(x[i, 0], x[i, 1])
        i, out = i[out < MARGIN], out[out < MARGIN]
        x, old = x[i], i < len(p)
        smooth = eye_tools.height_of(eye, p, f)(x[:, 0], x[:, 1])
        # New points between the old ones follow a smooth surface instead of the flat triangles.
        share = np.where(old, eye_tools.ramp(-out, 0, 0.5), 1 - eye_tools.ramp(out, 0.2, MARGIN))
        use = share * (np.abs(smooth - x[:, 2]) < 0.15)
        z = x[:, 2] + use * (np.nan_to_num(smooth) - x[:, 2])
        x[:, 2], made[i] = eye_tools.calm_eye(eye, style, x[:, 0], x[:, 1], z)
        q[i] = np.where((old & (out >= 0))[:, None], q[i], eye.world(x))
    return q, g, parents, made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="frozen v4c.npz")
    parser.add_argument("--repaired", type=Path, required=True, help="v5a.npz, for cheeks and nose")
    parser.add_argument("--cameras", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    base, done = np.load(args.baseline), np.load(args.repaired)
    p0, f, mm, marks = base["p"], base["f"], float(base["mm"]), base["landmarks"]
    moved = done["repaired"] > 0
    p = np.where(moved[:, None], done["p"][: len(p0)], p0)  # cheeks and nose, not the eyes
    cameras = load_cameras(args.cameras)
    views, _ = eye_tools.open_frontal_views(cameras, args.regions, marks)
    report, found = {"eyes": []}, []
    for eye in eye_tools.measure(cameras, args.regions, marks, mm):
        patches = eye_tools.photo_patch(eye, views, args.images, eye_tools.height_of(eye, p0, f))
        seen = eye_tools.read_patch(np.median(patches, 0), eye)
        parts = [eye_tools.read_patch(np.median(patches[k::2], 0), eye) for k in (0, 1)]
        new = eye_tools.correct(eye, seen)
        found.append(new)
        report["eyes"].append({
            "photo": {k: round(v, 2) for k, v in seen.items()},
            "photo_halves_apart": {k: round(abs(parts[0][k] - parts[1][k]), 2) for k in seen},
            "opening_height_landmarks": round(float(np.ptp(eye.outline[:, 1])), 2),
            "opening_height_photos": round(float(np.ptp(new.outline[:, 1])), 2),
            "iris": [round(float(v), 2) for v in new.iris[:2]],
            "iris_covered_above_below": [
                round(float(new.iris[1] + new.iris_radius - new.outline[:, 1].max()), 2),
                round(float(new.outline[:, 1].min() - new.iris[1] + new.iris_radius), 2),
            ],
        })  # fmt: skip
    for name, style in QUIET.items():
        x, g, parents, made = add_quiet_eyes(p, f, found, style, mm)
        np.savez(args.output / f"{name}.npz", p=x, f=g, parents=parents[len(p) :], sculpted=made,
                 repaired=done["repaired"])  # fmt: skip
        report[name] = {"vertices": len(x)}
    found = [replace(eye, side=0.0) for eye in found]
    np.savez(args.output / "eyes.npz", **{
        f"{k}{i}": np.asarray(getattr(eye, k))
        for i, eye in enumerate(found)
        for k in ("origin", "axes", "outline", "iris", "iris_radius", "side", "height", "depth")
    })  # fmt: skip
    (args.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print("RESULT", json.dumps(report))


if __name__ == "__main__":
    main()
