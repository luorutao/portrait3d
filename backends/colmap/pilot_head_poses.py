"""Experimental: camera poses from the head alone, for capture where the head and body move.

The lens comes from the full-scene solution or --calibration. With `--lens fixed` it never changes.
With `--lens free` it is fixed while mapping and then refined with the poses, which produced the
poses used up to E009. Each step is recorded in lens.json. Image pairs are chosen by
viewing direction in that solution, so different clips are matched wherever they overlap.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from lens import MODES, LensLog, mapping_options, snapshot
from meshio_lite import positions, read_ply
from pilot_dense import largest_model
from pilot_poses import orbit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True, help="full-scene poses")
    parser.add_argument("--points", type=Path, required=True, help="rough fused points")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--bottom", type=float, required=True, help="chin, in camera distances")
    parser.add_argument("--radius", type=float, default=0.25)
    parser.add_argument("--angle", type=float, default=28.0, help="match views closer than this")
    parser.add_argument("--calibration", type=Path, help="take the lens from these poses")
    parser.add_argument("--lens", choices=MODES, default="fixed", help="during the final polish")
    parser.add_argument("--inliers", type=int, default=20)
    args = parser.parse_args()
    _, scene = largest_model(args.poses)
    o = orbit(scene)
    unit = float(np.median(o["distance"]))
    points = positions(read_ply(args.points)[0])
    offset = (points - o["target"]) / unit
    height = offset @ o["up"]
    radius = np.linalg.norm(offset - height[:, None] * o["up"], axis=1)
    points = points[(height > args.bottom) & (height < 0.45) & (radius < args.radius)]
    masks = args.output / "masks"
    masks.mkdir(parents=True)
    selected = json.loads((args.run / "selected.json").read_text())
    clip = {Path(s["image"]).name: s["group"] for s in selected}
    directions = {}
    for name in o["names"]:
        image = scene.find_image_with_name(name)
        camera = scene.cameras[image.camera_id]
        pose = image.cam_from_world()
        local = points @ pose.rotation.matrix().T + pose.translation
        pixels = np.array(camera.img_from_cam(local))
        low, high = np.percentile(pixels, [0.5, 99.5], axis=0)
        pixels = pixels[((pixels >= low) & (pixels <= high)).all(1)]
        mask = np.zeros((camera.height, camera.width), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pixels).astype(np.int32)), 255)
        cv2.imwrite(str(masks / f"{name}.png"), mask)
        view = image.projection_center() - o["target"]
        directions[name] = view / np.linalg.norm(view)
    names = o["names"]
    table = np.array([directions[n] for n in names])
    angle = np.degrees(np.arccos(np.clip(table @ table.T, -1, 1)))
    pairs = [
        (a, b)
        for i, a in enumerate(names)
        for j, b in enumerate(names)
        if i < j and angle[i, j] < args.angle
    ]
    across = sum(clip[a] != clip[b] for a, b in pairs)
    (args.output / "pairs.txt").write_text("".join(f"{a} {b}\n" for a, b in pairs))
    print(f"RESULT {len(pairs)} pairs, {across} between clips", flush=True)

    pycolmap.set_random_seed(0)
    start = time.monotonic()
    database = args.output / "database.db"
    lens = largest_model(args.calibration)[1] if args.calibration else scene
    camera = next(iter(lens.cameras.values()))
    reader = pycolmap.ImageReaderOptions()
    reader.mask_path = str(masks)
    reader.camera_model = camera.model.name
    reader.camera_params = ",".join(map(str, camera.params))
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.max_image_size = 3840
    extraction.sift.peak_threshold = 0.003
    extraction.sift.max_num_features = 12000
    pycolmap.extract_features(
        database, args.run / "images", names, camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader, extraction_options=extraction, device=pycolmap.Device.cuda,
    )  # fmt: skip
    pairing = pycolmap.ImportedPairingOptions()
    pairing.match_list_path = str(args.output / "pairs.txt")
    pycolmap.match_image_pairs(database, pairing_options=pairing, device=pycolmap.Device.cuda)
    print(f"RESULT matched at {time.monotonic() - start:.0f} s", flush=True)
    log = LensLog(args.output / "lens.json")
    options = mapping_options("fixed")
    options.mapper.abs_pose_min_num_inliers = args.inliers
    options.mapper.abs_pose_min_inlier_ratio = 0.15
    (args.output / "sparse").mkdir()
    models = pycolmap.incremental_mapping(
        database, args.run / "images", args.output / "sparse", options=options
    )
    print(f"RESULT mapped at {time.monotonic() - start:.0f} s")
    given = [float(v) for v in camera.params]
    for number, found in models.items():
        after = snapshot(found)
        log.add(f"mapping, model {number}", "fixed", dict.fromkeys(after, given), after)
    number = max(models, key=lambda k: models[k].num_reg_images())
    model = models[number]
    for step in range(3):
        log.adjust(model, args.lens, f"polish {step}")
    final = args.output / "final" / "sparse" / "0"
    final.mkdir(parents=True)
    model.write(final)
    values = [round(float(v), 4) for v in next(iter(model.cameras.values())).params]
    print(f"RESULT {args.lens} lens after polishing {values}")
    labels = sorted(set(clip.values()))
    for number, model in sorted(models.items(), key=lambda kv: -kv[1].num_reg_images())[:3]:
        source = {i: labels.index(clip[im.name]) for i, im in model.images.items()}
        shared = [
            len({source[e.image_id] for e in p.track.elements}) for p in model.points3D.values()
        ]
        errors = [p.error for p in model.points3D.values()]
        used = [clip[i.name] for i in model.images.values() if i.has_pose]
        counts = [f"{used.count(g)}/{sum(c == g for c in clip.values())}" for g in labels]
        s = orbit(model)
        ring = np.sort(s["azimuth"] % 360)
        print(
            f"RESULT model {number}: views per clip {counts}, {len(errors)} points, "
            f"{sum(k > 1 for k in shared)} shared between clips, error median "
            f"{np.median(errors):.2f} px, azimuth gap "
            f"{np.diff([*ring, ring[0] + 360]).max():.0f} deg, elevation "
            f"{s['elevation'].min():.0f} to {s['elevation'].max():.0f}, distance spread "
            f"{s['distance'].min() / np.median(s['distance']):.2f}-"
            f"{s['distance'].max() / np.median(s['distance']):.2f}"
        )


if __name__ == "__main__":
    main()
