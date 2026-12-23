"""Experimental: correct camera poses relative to the head, for small rigid head movement.

Starts from poses dominated by the static background, keeps the lens calibration fixed, and
adjusts the poses using only features inside the head masks. Solving the head alone from
nothing is unreliable: it has too few features, and focal length and shape drift together.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pycolmap
from lens import LensLog, mapping_options, snapshot
from pilot_dense import largest_model
from pilot_poses import orbit


def report(label: str, model: pycolmap.Reconstruction) -> None:
    error = [p.error for p in model.points3D.values()]
    length = [p.track.length() for p in model.points3D.values()]
    print(
        f"RESULT {label}: {len(error)} points, {sum(length)} observations, error median "
        f"{np.median(error):.2f} p95 {np.percentile(error, 95):.2f} px, "
        f"track {np.mean(length):.1f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True, help="background-based poses")
    parser.add_argument("--features", type=Path, required=True, help="poses made with --masks")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    path, before = largest_model(args.poses)
    model = pycolmap.Reconstruction(path)
    args.output.mkdir(parents=True)
    log = LensLog(args.output / "lens.json")
    # Start tolerant enough to link observations across the movement, then tighten.
    for step, (degrees, pixels) in enumerate(((4, 10), (3, 8), (2, 5), (1.5, 4), (1, 3), (1, 3))):
        options = mapping_options("fixed")
        options.triangulation.create_max_angle_error = degrees
        options.triangulation.continue_max_angle_error = degrees
        options.triangulation.merge_max_reproj_error = pixels
        options.triangulation.complete_max_reproj_error = pixels
        options.mapper.filter_max_reproj_error = pixels
        scratch = args.output / f"step{step}"
        scratch.mkdir()
        lens = snapshot(model)
        model = pycolmap.triangulate_points(
            model, args.features / "database.db", args.run / "images", scratch, options=options
        )
        log.add(f"step {step} triangulation", "fixed", lens, snapshot(model))
        report(f"step {step} triangulated", model)
        log.adjust(model, "fixed", f"step {step}")
        report(f"step {step} adjusted", model)
    final = args.output / "sparse" / "0"
    final.mkdir(parents=True)
    model.write(final)

    o = orbit(before)
    unit = float(np.median(o["distance"]))
    turns, shifts = [], []
    for name in o["names"]:
        a = before.find_image_with_name(name).cam_from_world().matrix()
        b = model.find_image_with_name(name).cam_from_world().matrix()
        # Rigid motion of the head in the room: point X (head) sits at inverse(a) * b * X.
        rotation = a[:, :3].T @ b[:, :3]
        shift = a[:, :3].T @ (b[:, :3] @ o["target"] + b[:, 3] - a[:, 3]) - o["target"]
        turns.append(rotation)
        shifts.append(shift / unit)
    u, _, v = np.linalg.svd(np.sum(turns, axis=0))
    common = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    angle = [np.degrees(np.arccos(np.clip((np.trace(r @ common.T) - 1) / 2, -1, 1))) for r in turns]
    offset = np.linalg.norm(np.array(shifts) - np.median(shifts, axis=0), axis=1)
    order = o["azimuth"]
    for low in range(-180, 180, 45):
        inside = (order >= low) & (order < low + 45)
        if inside.any():
            print(
                f"RESULT azimuth {low:4d}..{low + 45:4d}: {inside.sum():3d} views, correction "
                f"{np.median(np.array(angle)[inside]):.1f} deg, "
                f"{np.median(offset[inside]) * 100:.1f}% of camera distance"
            )


if __name__ == "__main__":
    main()
