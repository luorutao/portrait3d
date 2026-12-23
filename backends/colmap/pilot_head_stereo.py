"""Experimental: dense stereo on full-resolution crops around the head.

Cropping keeps far more detail on the face than full frames at the same cost. Crops above
`--megapixels` are reduced.
Each crop gets its own camera with a shifted principal point, so geometry is unchanged.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from lens import crop_matrix
from pilot_dense import choose_sources, choose_views, largest_model
from pilot_poses import orbit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--reuse", type=Path, help="copy the view choice of this stereo run")
    parser.add_argument("--step", type=float, default=7.0, help="degrees between views")
    parser.add_argument("--sources", type=int, default=10)
    parser.add_argument("--megapixels", type=float, default=1.4, help="largest crop size")
    parser.add_argument("--bottom", type=float, default=-0.2, help="in camera distances")
    parser.add_argument("--radius", type=float, default=0.25)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--margin", type=float, default=0.15)
    args = parser.parse_args()
    path, model = largest_model(args.poses)
    o = orbit(model)
    unit = float(np.median(o["distance"]))
    if args.reuse:
        lines = (args.reuse / "stereo" / "patch-match.cfg").read_text().splitlines()
        sources = {n: s.split(", ") for n, s in zip(lines[::2], lines[1::2], strict=True)}
    else:
        sources = choose_sources(model, o, choose_views(args.run, o, args.step), args.sources)
    full = args.output / "full"
    full.mkdir(parents=True)
    pycolmap.undistort_images(full, path, args.run / "images", list(sources))
    flat = pycolmap.Reconstruction(full / "sparse")

    dense = args.output / "dense"
    for folder in ("images", "sparse", "stereo/depth_maps", "stereo/normal_maps"):
        (dense / folder).mkdir(parents=True)
    (dense / "stereo" / "consistency_graphs").mkdir()
    near = {
        i: p for i, p in flat.points3D.items() if np.linalg.norm(p.xyz - o["target"]) < 0.45 * unit
    }
    # Well supported sparse points inside a cylinder around the head decide the crop.
    offset = np.array([p.xyz - o["target"] for p in near.values()]) / unit
    height = offset @ o["up"]
    radius = np.linalg.norm(offset - height[:, None] * o["up"], axis=1)
    solid = np.array([p.track.length() >= 4 for p in near.values()])
    solid &= (height > args.bottom) & (height < 0.4) & (radius < args.radius)
    head = np.array([p.xyz for p in near.values()])[solid]
    print(f"RESULT crop guided by {len(head)} sparse points", flush=True)
    cameras, images, tracks, kept = [], [], {i: [] for i in near}, []
    native = []
    for name in sources:
        image = flat.find_image_with_name(name)
        camera = flat.cameras[image.camera_id]
        fx, fy, cx, cy = camera.params
        pixels = cv2.imread(str(full / "images" / name))
        pose = image.cam_from_world()
        local = head @ pose.rotation.matrix().T + pose.translation
        spot = local[:, :2] / local[:, 2:] * [fx, fy] + [cx, cy]
        low, high = np.percentile(spot, [1, 99], axis=0)
        pad = args.margin * (high - low).max()
        left, top = np.maximum(0, low - pad).astype(int)
        right, bottom = np.minimum([camera.width, camera.height], high + pad).astype(int)
        if right - left < 100 or bottom - top < 100:
            continue
        seen = [
            (p.xy - [left, top], p.point3D_id)
            for p in image.points2D
            if p.has_point3D() and p.point3D_id in near
        ]
        seen = [
            (xy, i) for xy, i in seen if 0 <= xy[0] < right - left and 0 <= xy[1] < bottom - top
        ]
        if len(seen) < 10:
            continue
        number = len(kept) + 1
        kept.append(name)
        crop = pixels[top:bottom, left:right]
        shrink = min(1.0, float(np.sqrt(args.megapixels * 1e6 / (crop.shape[0] * crop.shape[1]))))
        width, tall = round(crop.shape[1] * shrink), round(crop.shape[0] * shrink)
        sx, sy = width / crop.shape[1], tall / crop.shape[0]
        native.append(crop.shape[0])
        if shrink < 1:
            crop = cv2.resize(crop, (width, tall), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dense / "images" / name), crop)
        K = crop_matrix(camera.calibration_matrix(), left, top, sx, sy)
        cameras.append(f"{number} PINHOLE {width} {tall} {K[0, 0]} {K[1, 1]} {K[0, 2]} {K[1, 2]}")
        seen = [(xy * [sx, sy], i) for xy, i in seen]
        qx, qy, qz, qw = pose.rotation.quat
        tx, ty, tz = pose.translation
        images.append(f"{number} {qw} {qx} {qy} {qz} {tx} {ty} {tz} {number} {name}")
        images.append(" ".join(f"{xy[0]} {xy[1]} {i}" for xy, i in seen))
        for position, (_, i) in enumerate(seen):
            tracks[i].append(f"{number} {position}")
    points = [
        f"{i} {' '.join(map(str, near[i].xyz))} 128 128 128 {near[i].error} {' '.join(t)}"
        for i, t in tracks.items()
        if t
    ]
    for file, rows in (("cameras", cameras), ("images", images), ("points3D", points)):
        (dense / "sparse" / f"{file}.txt").write_text("\n".join(rows) + "\n")
    config = []
    for name in kept:
        usable = [s for s in sources[name] if s in kept]
        config += [name, ", ".join(usable)]
    (dense / "stereo" / "patch-match.cfg").write_text("\n".join(config) + "\n")
    (dense / "stereo" / "fusion.cfg").write_text("\n".join(kept) + "\n")
    sizes = [c.split()[2:4] for c in cameras]
    pixels_used = np.median([int(w) * int(h) for w, h in sizes]) / 1e6
    print(
        f"RESULT {len(kept)} crops, median {pixels_used:.2f} megapixels, "
        f"original crop height {np.median(native):.0f} px",
        flush=True,
    )
    start = time.monotonic()
    options = pycolmap.PatchMatchOptions()
    options.num_iterations = 4
    pycolmap.patch_match_stereo(dense, options=options)
    print(f"RESULT stereo done in {time.monotonic() - start:.0f} s")


if __name__ == "__main__":
    main()
