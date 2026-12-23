"""Experimental: head masks made by projecting a rough reconstruction into each image.

Also reports how well background-dominated poses explain the head, as a movement check.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from pilot_dense import largest_model, positions, read_ply
from pilot_poses import orbit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--points", type=Path, required=True, help="subject_points.ply")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--bottom", type=float, default=-0.15, help="in camera distances")
    parser.add_argument("--radius", type=float, default=0.28)
    args = parser.parse_args()
    _, model = largest_model(args.poses)
    o = orbit(model)
    unit = float(np.median(o["distance"]))

    def in_head(points: np.ndarray) -> np.ndarray:
        offset = (points - o["target"]) / unit
        height = offset @ o["up"]
        radius = np.linalg.norm(offset - height[:, None] * o["up"], axis=1)
        return (height > args.bottom) & (height < 0.45) & (radius < args.radius)

    sparse = list(model.points3D.values())
    inside = in_head(np.array([p.xyz for p in sparse]))
    for label, group in (("head", inside), ("elsewhere", ~inside)):
        error = [p.error for p, k in zip(sparse, group, strict=True) if k]
        length = [p.track.length() for p, k in zip(sparse, group, strict=True) if k]
        print(
            f"RESULT {label}: {len(error)} sparse points, error median {np.median(error):.2f} px, "
            f"mean track {np.mean(length):.1f} views"
        )

    points = positions(read_ply(args.points)[0])
    points = points[in_head(points)]
    args.output.mkdir(parents=True)
    shares = []
    for image in model.images.values():
        if not image.has_pose:
            continue
        camera = model.cameras[image.camera_id]
        pose = image.cam_from_world()
        local = points @ pose.rotation.matrix().T + pose.translation
        pixels = np.array(camera.img_from_cam(local[local[:, 2] > 0]))
        mask = np.zeros((camera.height, camera.width), np.uint8)
        # Trim stray points before taking the outline.
        middle = np.median(pixels, axis=0)
        reach = np.linalg.norm(pixels - middle, axis=1)
        pixels = pixels[reach < np.percentile(reach, 99)]
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pixels).astype(np.int32)), 255)
        shares.append(float((mask > 0).mean()))
        cv2.imwrite(str(args.output / f"{image.name}.png"), mask)
    print(f"RESULT {len(shares)} masks, median {np.median(shares):.0%} of the image")


if __name__ == "__main__":
    main()
