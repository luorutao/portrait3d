"""Experimental: close the holes of a measured bust, preferring real measurements.

1. Align the lower-resolution full-frame cloud to the head by its surface, not by its cameras.
2. Use its points where the detailed head has none: back of the head, neck and shoulders.
3. Close what is still open with untrimmed Poisson over a flat base.

Closed areas are INFERRED: smooth guesses without evidence. Every vertex records its distance
to the nearest measured point, and preview.html shows inferred areas in orange.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from meshio_lite import (
    add_closeups,
    draw,
    large_pieces,
    positions,
    read_ply,
    write_ply,
    write_preview,
    write_stl,
)
from pilot_base import follow, fuse
from pilot_dense import largest_model
from pilot_poses import orbit
from scipy.spatial import ConvexHull, Delaunay, cKDTree

NORMALS = ("nx", "ny", "nz")


def cloud(table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return positions(table), np.stack([table[k] for k in NORMALS], 1).astype(float)


def upright(model: pycolmap.Reconstruction):
    """The same frame as pilot_base.py: y up, z to the first camera, 1 = camera distance."""
    o = orbit(model)
    first = model.find_image_with_name(o["names"][0]).projection_center() - o["target"]
    ahead = first - (first @ o["up"]) * o["up"]
    ahead /= np.linalg.norm(ahead)
    turn = np.stack([np.cross(o["up"], ahead), o["up"], ahead])
    return lambda p: (p - o["target"]) @ turn.T / np.median(o["distance"]), turn


def match_surface(p, n, target, target_normals, floor: float):
    """Similarity (scale, rotation, shift) that lays the points above `floor` on the target."""
    tree = cKDTree(target)
    middle = np.median(target, 0)
    best = None
    for start in (-15, 0, 15):
        y = np.radians(start)
        R = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
        s, t = 1.0, middle - R @ middle
        for turn in range(60):
            q = s * p @ R.T + t
            gap, index = tree.query(
                q, workers=-1, distance_upper_bound=max(0.06 * 0.93**turn, 6e-3)
            )
            ok = np.isfinite(gap) & (q[:, 1] > floor)
            ok[ok] &= np.sum((n[ok] @ R.T) * target_normals[index[ok]], 1) > 0.5
            if ok.sum() < 200:
                break
            a, b = p[ok], target[index[ok]]
            ca, cb = a.mean(0), b.mean(0)
            u, d, v = np.linalg.svd((b - cb).T @ (a - ca))
            sign = np.diag([1, 1, np.linalg.det(u @ v)])
            R = u @ sign @ v
            s = np.trace(np.diag(d) @ sign) / np.sum((a - ca) ** 2)
            t = cb - s * R @ ca
        q = s * p @ R.T + t
        gap = tree.query(q[q[:, 1] > floor], workers=-1, distance_upper_bound=0.02)[0]
        gap = gap[np.isfinite(gap)]
        score = (gap < 6e-3).sum()
        if best is None or score > best[0]:
            best = (score, s, R, t, float(np.median(gap)))
    print(f"RESULT surface alignment: scale {best[1]:.3f}, median gap {best[4]:.2%} of distance")
    return best[1:4]


def open_edges(faces: np.ndarray) -> int:
    pairs = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    return int((np.unique(pairs, axis=0, return_counts=True)[1] != 2).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", type=Path, required=True, help="output of pilot_base.py")
    parser.add_argument("--poses", type=Path, required=True, help="poses of the head")
    parser.add_argument("--body", type=Path, required=True, help="dense folder of full frames")
    parser.add_argument("--body-poses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--seam", type=float, default=-0.18, help="as used for --base")
    parser.add_argument("--floor", type=float, default=-0.40, help="height of the flat base")
    parser.add_argument("--reach", type=float, default=0.008, help="gap that counts as missing")
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--height-mm", type=float, default=180.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True)

    points, normals = cloud(read_ply(args.base / "points.ply")[0])
    head = points[:, 1] > args.seam
    points, normals = points[head], normals[head]
    model = largest_model(args.poses)[1]
    place, turn = upright(model)
    move, rotate = follow(largest_model(args.body_poses)[1], model, 60)
    body = {}
    for label, tolerance, views in (("strict", 0.006, 4), ("loose", 0.01, 3)):
        p, n = cloud(fuse(args.body, args.output / f"body_{label}.ply", tolerance, views, None))
        body[label] = place(move(p)), n @ rotate.T @ turn.T

    rng = np.random.default_rng(0)
    centre = np.median(points[points[:, 1] > -0.05], 0)

    def aside(p):
        return np.linalg.norm(p[:, [0, 2]] - centre[[0, 2]], axis=1)

    p, n = body["strict"]
    near = np.flatnonzero((aside(p) < 0.3) & (p[:, 1] > -0.15) & (p[:, 1] < 0.4))
    near = rng.permutation(near)[:30000]
    some = rng.permutation(len(points))[:300000]
    s, R, t = match_surface(p[near], n[near], points[some], normals[some], -0.06)
    before = p
    body = {k: (s * p @ R.T + t, n @ R.T) for k, (p, n) in body.items()}

    tree = cKDTree(points)
    for label, q in (("cameras", before), ("surface", body["strict"][0])):
        band = q[(np.abs(q[:, 1] - args.seam - 0.03) < 0.03) & (aside(q) < 0.15)]
        gap = tree.query(band, workers=-1)[0]
        print(f"RESULT neck gap, aligned by {label}: median {np.median(gap):.2%}, "
              f"p90 {np.percentile(gap, 90):.2%} of distance")  # fmt: skip

    p, n = body["loose"]
    rear = (p[:, 1] > args.seam) & (aside(p) < 0.26) & (p[:, 1] < points[:, 1].max() + 0.01)
    rear[rear] = tree.query(p[rear], workers=-1)[0] > args.reach
    # Stray points: keep only those with enough neighbours of similar direction.
    found = cKDTree(p[rear]).query(p[rear], k=9, workers=-1)
    index = np.minimum(found[1], rear.sum() - 1)
    alike = np.einsum("ijk,ik->ij", n[rear][index], n[rear]) > 0.5
    outward = np.sum((p[rear] - centre)[:, [0, 2]] * n[rear][:, [0, 2]], 1) > 0
    crown = p[rear][:, 1] > centre[1]
    rear[rear] = (found[0][:, -1] < 0.02) & (alike.mean(1) > 0.6) & (outward | crown)
    q, m = body["strict"]
    low = (
        (q[:, 1] <= args.seam)
        & (q[:, 1] > args.floor)
        & (np.linalg.norm(q[:, [0, 2]], axis=1) < 0.4)
    )
    print(
        f"RESULT points: {len(points)} head, {rear.sum()} added on the head, {low.sum()} shoulders"
    )
    points = np.concatenate([points, p[rear], q[low]])
    normals = np.concatenate([normals, n[rear], m[low]])

    # A flat floor under the shoulders gives the open bottom a defined end.
    ring = points[points[:, 1] < args.floor + 0.06][:, [0, 2]]
    outline = ring[ConvexHull(ring).vertices]
    axis = np.arange(-0.5, 0.5, 0.002)
    grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    grid = grid[Delaunay(outline).find_simplex(grid) >= 0]
    ground = np.stack([grid[:, 0], np.full(len(grid), args.floor), grid[:, 1]], 1)
    where = np.concatenate([points, ground])
    facing = np.concatenate([normals, np.tile([0.0, -1.0, 0.0], (len(ground), 1))])
    table = np.zeros(len(where), [(k, "<f4") for k in ("x", "y", "z", *NORMALS)])
    for i, k in enumerate("xyz"):
        table[k], table["n" + k] = where[:, i], facing[:, i]
    write_ply(args.output / "points.ply", table)
    options = pycolmap.PoissonMeshingOptions()
    options.depth, options.trim, options.color = args.depth, 0, False
    pycolmap.poisson_meshing(args.output / "points.ply", args.output / "closed.ply", options)

    vertices, faces = read_ply(args.output / "closed.ply")
    faces = faces[large_pieces(len(vertices), faces, 0.1)]
    used, faces = np.unique(faces, return_inverse=True)
    faces, shape = faces.reshape(-1, 3), positions(vertices)[used]
    shape[:, 1] = np.maximum(shape[:, 1], args.floor)
    gap = cKDTree(points).query(shape, workers=-1)[0]
    ground = shape[:, 1] < args.floor + 1e-3
    inferred = (gap > args.reach) & ~ground
    table = np.zeros(
        len(shape), [(k, "<f4") for k in ("x", "y", "z", "gap")] + [("inferred", "u1")]
    )
    table["x"], table["y"], table["z"] = shape.T
    table["gap"], table["inferred"] = gap, inferred
    write_ply(args.output / "base.ply", table, faces)
    (args.output / "cameras.json").write_text((args.base / "cameras.json").read_text())

    corner = shape[faces]
    area = np.linalg.norm(
        np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1
    )
    guess = inferred[faces].mean(1) > 0.5
    size = args.height_mm / np.ptp(shape[:, 1])
    mm = (shape - [0, args.floor, 0]) * size
    write_stl(args.output / "completed_model.stl", mm, faces)
    write_preview(args.output, mm, faces, "实测细节 + 补洞版")
    front = (shape[:, 2] > centre[2]) & (shape[:, 1] > -0.1) & (shape[:, 1] < 0.17)
    add_closeups(args.output, mm, faces, front & (aside(shape) < 0.2))
    page = (args.output / "preview.html").read_text(encoding="utf-8")
    for a, e in ((0, 5), (180, 5), (90, 5), (270, 5), (180, 50)):
        name = f"source_{a:03d}_{e:+03d}.png"
        cv2.imwrite(str(args.output / name), tint(mm, faces, guess, a, e))
        note = f"橙色 = 补出来的，水平 {a}°，俯仰 {e}°"
        figure = f"<figure><img src='{name}' alt=''><figcaption>{note}</figcaption></figure>"
        page = page.replace("</main>", figure + "</main>")
    (args.output / "preview.html").write_text(page, encoding="utf-8")
    above = corner[:, :, 1].mean(1) > args.floor + 2e-3
    on_head = corner[:, :, 1].mean(1) > -0.12
    summary = {
        "faces": len(faces),
        "open_or_shared_edges": open_edges(faces),
        "inferred_share_of_surface_without_floor": round(
            float(area[guess & above].sum() / area[above].sum()), 3
        ),
        "inferred_share_of_head": round(
            float(area[guess & on_head].sum() / area[on_head].sum()), 3
        ),
        "scale": f"arbitrary; height set to {args.height_mm:g} mm",
        "printable": "not checked",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("RESULT", json.dumps(summary))


def tint(points, faces, guess, azimuth: float, elevation: float) -> np.ndarray:
    """Gray view with inferred faces in orange, from two renders of the same surface."""
    gray = draw(points, faces, azimuth, elevation, 1200)
    marked = draw(points, faces, azimuth, elevation, 1200, dark=guess)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(float)
    image[marked == 0] *= [0.35, 0.7, 1.0]
    return image.astype(np.uint8)


if __name__ == "__main__":
    main()
