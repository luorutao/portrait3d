"""Experimental: measured base surface from head crops plus lower-resolution shoulders.

Writes everything in one upright frame: y up, z towards the first camera, origin at the orbit
centre, 1 unit = median camera distance. Also writes cameras.json for normal-guided refinement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from meshio_lite import large_pieces, positions, read_ply, write_ply, write_preview, write_stl
from pilot_dense import largest_model
from pilot_poses import orbit


def fuse(dense: Path, target: Path, tolerance: float, views: int, masks: Path | None):
    options = pycolmap.StereoFusionOptions()
    options.max_depth_error = tolerance
    options.min_num_pixels = views
    options.max_reproj_error = 1.5
    if masks:
        options.mask_path = str(masks)
    pycolmap.stereo_fusion(target, dense, options=options, output_type="PLY")
    return read_ply(target)[0]


def follow(source: pycolmap.Reconstruction, target: pycolmap.Reconstruction, near: float):
    """Similarity from one set of poses to another, from cameras in front of the subject."""
    o = orbit(target)
    names = [
        n
        for n, azimuth in zip(o["names"], o["azimuth"], strict=True)
        if abs(azimuth) < near and source.find_image_with_name(n) is not None
    ]
    a, b = (
        np.array([m.find_image_with_name(n).projection_center() for n in names])
        for m in (source, target)
    )
    keep = np.ones(len(a), bool)
    for _ in range(5):  # drop views where head and body moved apart most
        ca, cb = a[keep].mean(0), b[keep].mean(0)
        u, d, v = np.linalg.svd((b[keep] - cb).T @ (a[keep] - ca))
        sign = np.diag([1, 1, np.linalg.det(u @ v)])
        turn = u @ sign @ v
        scale = np.trace(np.diag(d) @ sign) / np.sum((a[keep] - ca) ** 2)
        error = np.linalg.norm((a - ca) @ turn.T * scale + cb - b, axis=1)
        keep = error <= np.percentile(error, 70)
    unit = np.median(o["distance"])
    print(f"RESULT body to head alignment: {len(a)} views, residual median "
          f"{np.median(error) / unit:.1%} of camera distance")  # fmt: skip
    return lambda p: (p - ca) @ turn.T * scale + cb, turn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True, help="dense folder of head crops")
    parser.add_argument("--body", type=Path, required=True, help="dense folder of full frames")
    parser.add_argument("--david", type=Path, required=True, help="output of david/predict.py")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--head-tolerance", type=float, default=0.004)
    parser.add_argument("--body-tolerance", type=float, default=0.006)
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--trim", type=float, default=6.0)
    parser.add_argument("--body-poses", type=Path, help="poses of --body, if different")
    parser.add_argument("--seam", type=float, default=-0.18, help="height where body data starts")
    args = parser.parse_args()
    _, model = largest_model(args.poses)
    o = orbit(model)
    unit = float(np.median(o["distance"]))
    first = model.find_image_with_name(o["names"][0]).projection_center() - o["target"]
    ahead = first - (first @ o["up"]) * o["up"]
    ahead /= np.linalg.norm(ahead)
    turn = np.stack([np.cross(o["up"], ahead), o["up"], ahead])  # model axes to upright axes

    masks = args.output / "masks"
    masks.mkdir(parents=True)
    for path in sorted((args.david / "masks").glob("*.png")):
        solid = (cv2.imread(str(path), 0) > 127).astype(np.uint8) * 255
        cv2.imwrite(str(masks / path.name), cv2.erode(solid, np.ones((5, 5), np.uint8)))
    parts = []
    for label, dense, tolerance, mask in (
        ("head", args.head, args.head_tolerance, masks),
        ("body", args.body, args.body_tolerance, None),
    ):
        raw = fuse(dense, args.output / f"fused_{label}.ply", tolerance, args.views, mask)
        where = positions(raw)
        normals = np.stack([raw["nx"], raw["ny"], raw["nz"]], 1).astype(float)
        if label == "body" and args.body_poses:
            move, rotate = follow(largest_model(args.body_poses)[1], model, 60)
            where, normals = move(where), normals @ rotate.T
        points = (where - o["target"]) @ turn.T / unit
        normals = normals @ turn.T
        radius = np.linalg.norm(points[:, [0, 2]], axis=1)
        inside = (radius < 0.4) & (points[:, 1] < 0.45)
        inside &= points[:, 1] > args.seam if label == "head" else points[:, 1] > -0.45
        if label == "body":
            inside &= points[:, 1] <= args.seam
        print(f"RESULT {label}: {len(raw)} fused points, {inside.sum()} used")
        table = np.zeros(inside.sum(), [(n, "<f4") for n in ("x", "y", "z", "nx", "ny", "nz")])
        for i, name in enumerate(("x", "y", "z")):
            table[name] = points[inside, i]
            table["n" + name] = normals[inside, i]
        parts.append(table)
    write_ply(args.output / "points.ply", np.concatenate(parts))
    options = pycolmap.PoissonMeshingOptions()
    options.depth, options.trim, options.color = args.depth, args.trim, False
    pycolmap.poisson_meshing(args.output / "points.ply", args.output / "base.ply", options)

    crops = pycolmap.Reconstruction(args.head / "sparse")
    cameras = []
    for image in sorted(crops.images.values(), key=lambda i: i.name):
        camera = crops.cameras[image.camera_id]
        pose = image.cam_from_world()
        rotation = pose.rotation.matrix()
        cameras.append(
            {
                "name": image.name,
                "size": [camera.width, camera.height],
                "K": camera.calibration_matrix().tolist(),
                "R": (rotation @ turn.T).tolist(),
                "t": ((rotation @ o["target"] + pose.translation) / unit).tolist(),
            }
        )
    (args.output / "cameras.json").write_text(json.dumps(cameras))
    vertices, faces = read_ply(args.output / "base.ply")
    kept = faces[large_pieces(len(vertices), faces, 0.02)]
    used, kept = np.unique(kept, return_inverse=True)
    shape = positions(vertices)[used]
    mm = (shape - [0, shape[:, 1].min(), 0]) * 180 / np.ptp(shape[:, 1])
    write_stl(args.output / "measured_model.stl", mm, kept.reshape(-1, 3))
    write_preview(args.output, mm, kept.reshape(-1, 3), "纯实测版（不含 AI）")
    print(f"RESULT base mesh: {len(vertices)} vertices, {len(faces)} faces")


if __name__ == "__main__":
    main()
