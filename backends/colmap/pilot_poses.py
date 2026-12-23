"""Experimental: estimate camera poses from a `select` run and print aggregate coverage.

A pilot until M2 provides a tested stage. Prints numbers only, never image content.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pycolmap
from lens import LensLog, mapping_options, snapshot


def orbit(model: pycolmap.Reconstruction) -> dict:
    """Camera arrangement around the point where the optical axes meet best."""
    images = sorted((i for i in model.images.values() if i.has_pose), key=lambda i: i.name)
    centres = np.array([i.projection_center() for i in images])
    axes = np.array([i.cam_from_world().rotation.matrix()[2] for i in images])
    across = np.eye(3)[None] - axes[:, :, None] * axes[:, None, :]
    target = np.linalg.solve(across.sum(0), (across @ centres[:, :, None]).sum(0))[:, 0]
    offset = centres - target
    distance = np.linalg.norm(offset, axis=1)
    # Phones are held roughly level, so the mean image "down" axis points down.
    up = -np.array([i.cam_from_world().rotation.matrix()[1] for i in images]).mean(0)
    up /= np.linalg.norm(up)
    right = np.cross(up, offset[0])
    right /= np.linalg.norm(right)
    azimuth = np.degrees(np.arctan2(offset @ right, offset @ np.cross(right, up)))
    return {
        "names": [i.name for i in images],
        "target": target,
        "up": up,
        "distance": distance,
        "azimuth": azimuth,
        "elevation": np.degrees(np.arcsin(np.clip(offset @ up / distance, -1, 1))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True, help="output of `select`")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--overlap", type=int, default=30)
    parser.add_argument("--loop-step", type=int, default=4, help="match every Nth image to all")
    parser.add_argument("--masks", type=Path, help="use only features inside these masks")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    selected = json.loads((args.run / "selected.json").read_text())
    names = [Path(item["image"]).name for item in selected]
    group = {n: item["group"] for n, item in zip(names, selected, strict=True)}
    pairs = [
        f"{names[i]} {names[j]}"
        for i in range(len(names))
        for j in range(i + 1, len(names))
        if j - i <= args.overlap or (i % args.loop_step == 0 and j % args.loop_step == 0)
    ]
    (args.output / "pairs.txt").write_text("\n".join(pairs) + "\n")

    pycolmap.set_random_seed(0)
    database, images = args.output / "database.db", args.run / "images"
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.sift.peak_threshold = 0.0035  # more features where contrast is low
    reader = pycolmap.ImageReaderOptions()
    if args.masks:
        reader.mask_path = str(args.masks)
    pairing = pycolmap.ImportedPairingOptions()
    pairing.match_list_path = str(args.output / "pairs.txt")
    start = time.monotonic()
    pycolmap.extract_features(
        database, images, names, camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader, extraction_options=extraction, device=pycolmap.Device.cuda,
    )  # fmt: skip
    print(f"RESULT features {time.monotonic() - start:.0f} s", flush=True)
    pycolmap.match_image_pairs(database, pairing_options=pairing, device=pycolmap.Device.cuda)
    print(
        f"RESULT matching {len(pairs)} pairs done at {time.monotonic() - start:.0f} s", flush=True
    )
    options = mapping_options("free")  # the full scene is what calibrates the lens
    options.mapper.abs_pose_min_num_inliers = 20
    (args.output / "sparse").mkdir()
    models = pycolmap.incremental_mapping(database, images, args.output / "sparse", options=options)
    print(f"RESULT mapping done at {time.monotonic() - start:.0f} s")
    log = LensLog(args.output / "lens.json")
    with pycolmap.Database.open(database) as stored:
        before = {int(c.camera_id): [float(v) for v in c.params] for c in stored.read_all_cameras()}
    for number, found in models.items():
        log.add(f"mapping, model {number}", "free", before, snapshot(found))
    for number, model in sorted(models.items(), key=lambda kv: -kv[1].num_reg_images()):
        if model.num_reg_images() < 5:
            continue
        o = orbit(model)
        errors = [p.error for p in model.points3D.values()]
        ring = np.sort(o["azimuth"] % 360)
        print(
            f"RESULT model {number}: {len(o['names'])}/{len(names)} views, "
            f"{model.num_points3D()} points, reprojection median {np.median(errors):.2f} "
            f"p95 {np.percentile(errors, 95):.2f} px, "
            f"largest azimuth gap {np.diff([*ring, ring[0] + 360]).max():.0f} deg, "
            f"elevation {o['elevation'].min():.0f} to {o['elevation'].max():.0f} deg"
        )

        for number_in_order, label in enumerate(sorted(set(group.values())), 1):
            inside = np.array([group[n] == label for n in o["names"]])
            total = sum(g == label for g in group.values())
            if inside.any():
                turn = np.degrees(np.unwrap(np.radians(o["azimuth"][inside])))
                height = np.percentile(o["elevation"][inside], [5, 50, 95]).round()
                print(
                    f"RESULT   clip {number_in_order}: {inside.sum()}/{total} views, "
                    f"swept {np.ptp(turn):.0f} deg, elevation 5/50/95% {height.astype(int)}, "
                    f"distance {np.median(o['distance'][inside]) / np.median(o['distance']):.2f}"
                )


if __name__ == "__main__":
    main()
