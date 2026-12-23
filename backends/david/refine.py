"""Experimental: refine a measured surface with predicted normals.

The measured surface fixes everything larger than `--scale-mm`. Below that, predicted normals
averaged over all views that see a point replace stereo noise. Fine detail is therefore
INFERRED, and is recorded as such. Holes stay open. Nothing is mirrored or completed.

Every fifth view is held out. The angle between the mesh and the predictions in those views
measures agreement with DAViD, not accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "colmap"))
from meshio_lite import (
    add_closeups,
    large_pieces,
    positions,
    read_ply,
    write_ply,
    write_preview,
    write_stl,
)

UNIT_MM = 500.0  # assumed camera distance, only used to express settings in rough millimetres


def vertex_normals(p: np.ndarray, faces: np.ndarray) -> np.ndarray:
    corner = p[faces]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    total = np.zeros_like(p)
    for k in range(3):
        np.add.at(total, faces[:, k], normal)
    return total / (np.linalg.norm(total, axis=1, keepdims=True) + 1e-12)


def edges_of(faces: np.ndarray) -> np.ndarray:
    return np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)


def smooth(p: np.ndarray, edges: np.ndarray, rounds: int) -> np.ndarray:
    """Taubin smoothing, which hardly shrinks the shape."""
    count = len(p)
    one = np.ones(len(edges))
    link = sparse.coo_matrix((one, (edges[:, 0], edges[:, 1])), (count, count)).tocsr()
    link = link + link.T
    degree = np.maximum(np.asarray(link.sum(1)).ravel(), 1)[:, None]
    for _ in range(rounds):
        for step in (0.5, -0.52):
            p = p + step * (link @ p / degree - p)
    return p


def subdivide(p: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pairs = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    edges, index = np.unique(pairs, axis=0, return_inverse=True)
    middle = index.reshape(-1, 3) + len(p)
    a, b, c = faces.T
    ab, bc, ca = middle.T
    new = np.concatenate(
        [np.stack(t, 1) for t in ((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))]
    )
    return np.concatenate([p, p[edges].mean(1)]), new


def look(camera: dict, p: np.ndarray, n: np.ndarray, cell: int = 4):
    """Pixel position, facing cosine and visibility of each vertex in one view."""
    K, R, t = (np.array(camera[k]) for k in ("K", "R", "t"))
    local = p @ R.T + t
    depth = local[:, 2]
    pixel = local @ K.T
    pixel = pixel[:, :2] / pixel[:, 2:]
    width, height = camera["size"]
    ok = (depth > 0) & (pixel > 1).all(1) & (pixel[:, 0] < width - 2) & (pixel[:, 1] < height - 2)
    grid = np.full((height // cell + 1, width // cell + 1), np.inf)
    at = (pixel[ok] // cell).astype(int)
    np.minimum.at(grid, (at[:, 1], at[:, 0]), depth[ok])
    grid = cv2.erode(grid.astype(np.float32), np.ones((3, 3), np.uint8))
    view = -local / np.linalg.norm(local, axis=1, keepdims=True)
    facing = np.sum((n @ R.T) * view, axis=1)
    visible = ok & (facing > 0.15)
    index = np.flatnonzero(visible)
    at = (pixel[index] // cell).astype(int)
    visible[index] = depth[index] < grid[at[:, 1], at[:, 0]] + 0.025
    return pixel, facing, visible, R


def sample(image: np.ndarray, pixel: np.ndarray) -> np.ndarray:
    # OpenCV limits each side of the sampling grid, so sample in short rows and pad the last.
    width = 4096
    rows = -(-len(pixel) // width)
    grid = np.full((rows * width, 2), -10, np.float32)
    grid[: len(pixel)] = pixel - 0.5
    x, y = grid.reshape(rows, width, 2).transpose(2, 0, 1)
    found = cv2.remap(image.astype(np.float32), x, y, cv2.INTER_LINEAR)
    return found.reshape(rows * width, *image.shape[2:])[: len(pixel)]


def convention(cameras, maps, p, n) -> np.ndarray:
    """Find the predicted axes from the measured surface: a signed diagonal, by agreement."""
    votes = np.zeros((3, 3))
    for camera in cameras[::4]:
        pixel, facing, visible, R = look(camera, p, n)
        use = visible & (facing > 0.5)
        votes += sample(maps[camera["name"]][0], pixel[use]).T @ (n[use] @ R.T)
    best = np.sign(np.diag(votes))
    off = np.abs(votes - np.diag(np.diag(votes))).max()
    print(f"RESULT normal axes signs {best.astype(int).tolist()}, off-axis share "
          f"{off / np.abs(np.diag(votes)).min():.2f}")  # fmt: skip
    return best


def gather(cameras, maps, signs, p, n) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average predicted normals per vertex, down-weighting views that disagree."""
    rows = []
    for camera in cameras:
        pixel, facing, visible, R = look(camera, p, n)
        index = np.flatnonzero(visible)
        normal, mask = maps[camera["name"]]
        value = sample(normal, pixel[index]) * signs @ R
        value /= np.linalg.norm(value, axis=1, keepdims=True) + 1e-8
        weight = facing[index] ** 2 * (sample(mask, pixel[index]) > 0.9)
        rows.append((index, value, weight))
    mean = n.copy()
    for limit in (None, 30, 20):
        total, amount, spread = np.zeros_like(p), np.zeros(len(p)), np.zeros(len(p))
        for index, value, weight in rows:
            w = weight
            angle = np.degrees(np.arccos(np.clip(np.sum(value * mean[index], 1), -1, 1)))
            if limit:
                w = weight / (1 + (angle / limit) ** 2)
            np.add.at(total, index, value * w[:, None])
            np.add.at(amount, index, w)
            np.add.at(spread, index, angle * w)
        known = amount > 0.3
        length = np.linalg.norm(total, axis=1, keepdims=True)
        mean = np.where(known[:, None], total / (length + 1e-9), n)
    return mean, np.where(known, np.minimum(amount, 4) / 4, 0), spread / (amount + 1e-9)


def disagreement(cameras, maps, signs, p, n) -> np.ndarray:
    result = []
    for camera in cameras:
        pixel, facing, visible, R = look(camera, p, n)
        normal, mask = maps[camera["name"]]
        use = visible & (facing > 0.4) & (p[:, 1] > -0.12)
        use[use] = sample(mask, pixel[use]) > 0.9
        value = sample(normal, pixel[use]) * signs @ R
        result.append(np.degrees(np.arccos(np.clip(np.sum(value * n[use], 1), -1, 1))))
    return np.concatenate(result)


def measured_detail(p, faces, edges) -> np.ndarray:
    """0 on even areas such as cheeks, 1 where the measured surface has strong relief.

    Relief is the angle between lightly and strongly smoothed normals, averaged nearby. Stereo
    noise on skin has some relief too. On the first capture, cheeks lay near the 20th percentile
    of the head, and eyes and hair near the 50th.
    """
    fine = vertex_normals(smooth(p, edges, 3), faces)
    broad = vertex_normals(smooth(p, edges, 40), faces)
    relief = np.degrees(np.arccos(np.clip(np.sum(fine * broad, 1), -1, 1)))
    a, b = edges.T
    amount = np.bincount(edges.ravel(), minlength=len(p)) + 1
    for _ in range(12):
        total = np.bincount(a, relief[b], len(p)) + np.bincount(b, relief[a], len(p))
        relief = (relief + total) / amount
    low, high = np.percentile(relief[p[:, 1] > -0.12], [20, 50])
    x = np.clip((relief - low) / (high - low), 0, 1)
    print(f"RESULT measured detail kept between {low:.1f} and {high:.1f} deg of relief")
    return x * x * (3 - 2 * x)


def solve(p, n, edges, target, trust, scale, tie):
    """Move vertices along their normals so that edges follow the target normals."""
    a, b = edges.T
    length = np.median(np.linalg.norm(p[a] - p[b], axis=1))
    direction = target[a] + target[b]
    direction /= np.linalg.norm(direction, axis=1, keepdims=True) + 1e-9
    weight = np.sqrt(np.minimum(trust[a], trust[b]))
    rows = np.arange(len(edges))
    count = len(p)
    guide = sparse.coo_matrix(
        (
            np.concatenate(
                [weight * np.sum(direction * n[a], 1), -weight * np.sum(direction * n[b], 1)]
            ),
            (np.concatenate([rows, rows]), np.concatenate([a, b])),
        ),
        (len(edges), count),
    ).tocsr()
    goal = -weight * np.sum(direction * (p[a] - p[b]), axis=1)
    ones = np.full(len(edges), 0.15)
    even = sparse.coo_matrix(
        (np.concatenate([ones, -ones]), (np.concatenate([rows, rows]), np.concatenate([a, b]))),
        (len(edges), count),
    ).tocsr()
    keep = 3 * (2 * np.pi * length / scale) ** 2 * tie
    system = guide.T @ guide + even.T @ even + sparse.diags(keep)
    move, state = cg(system, guide.T @ goal, rtol=1e-6, maxiter=4000)
    if state:
        print("RESULT warning: solver stopped early")
    return p + np.clip(move, -0.02, 0.02)[:, None] * n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", type=Path, required=True, help="output of pilot_base.py")
    parser.add_argument("--david", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--scale-mm", type=float, default=25.0)
    parser.add_argument("--detail", action="store_true",
                        help="base is already fine: keep measured relief such as hair")  # fmt: skip
    parser.add_argument("--height-mm", type=float, default=180.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    cameras = json.loads((args.base / "cameras.json").read_text())
    maps = {
        c["name"]: (
            np.load(args.david / "normals" / f"{c['name']}.npy").astype(np.float32),
            cv2.imread(str(args.david / "masks" / f"{c['name']}.png"), 0) / 255,
        )
        for c in cameras
    }
    held, used = cameras[2::5], [c for i, c in enumerate(cameras) if i % 5 != 2]
    vertices, faces = read_ply(args.base / "base.ply")
    faces = faces[large_pieces(len(vertices), faces, 0.02)]
    index, faces = np.unique(faces, return_inverse=True)
    p, faces = positions(vertices)[index], faces.reshape(-1, 3)
    if np.sum(vertex_normals(p, faces) * (p - p.mean(0))) < 0:
        faces = faces[:, ::-1]
    before, before_faces = p.copy(), faces.copy()
    keep = None
    if args.detail:
        edges = edges_of(faces)
        keep = measured_detail(p, faces, edges)
        if "inferred" in vertices.dtype.names:  # closed holes hold no measured detail
            keep[vertices["inferred"][index] > 0] = 0
        p = smooth(p, edges, 2)
        own = vertex_normals(smooth(p, edges, 3), faces)
    else:
        p = smooth(p, edges_of(faces), 8)
        p, faces = subdivide(p, faces)
        p = smooth(p, edges_of(faces), 3)
    n = vertex_normals(p, faces)
    signs = convention(cameras, maps, p, n)
    for label, q, f in (("measured", before, before_faces), ("smoothed", p, faces)):
        angle = disagreement(held, maps, signs, q, vertex_normals(q, f))
        print(f"RESULT held-out normal difference, {label}: median {np.median(angle):.1f} deg")
    edges = edges_of(faces)
    for turn in range(3):
        n = vertex_normals(p, faces)
        target, trust, spread = gather(used, maps, signs, p, n)
        if keep is not None:
            target = target * (1 - keep[:, None]) + own * keep[:, None]
            target /= np.linalg.norm(target, axis=1, keepdims=True) + 1e-9
            trust = np.maximum(trust, keep)
        p = solve(p, n, edges, target, trust, args.scale_mm / UNIT_MM, np.ones(len(p)))
        angle = disagreement(held, maps, signs, p, vertex_normals(p, faces))
        print(f"RESULT held-out normal difference, round {turn + 1}: median "
              f"{np.median(angle):.1f} deg", flush=True)  # fmt: skip
    head = p[:, 1] > -0.12
    points = positions(read_ply(args.base / "points.ply")[0])
    points = points[points[:, 1] > -0.12]
    gap = cKDTree(p).query(points, workers=-1)[0]
    moved = cKDTree(before).query(p[head], workers=-1)[0]
    lowest = p[:, 1].min()
    mm = (p - [0, lowest, 0]) * args.height_mm / np.ptp(p[:, 1])
    table = np.zeros(len(mm), [(k, "<f4") for k in ("x", "y", "z", "normal_trust", "spread_deg")])
    table["x"], table["y"], table["z"] = mm.T
    table["normal_trust"], table["spread_deg"] = trust, spread
    write_ply(args.output / "refined_model.ply", table, faces)
    write_stl(args.output / "refined_model.stl", mm, faces)
    title = "AI 去噪 + 保留实测细节版" if args.detail else "AI 修整版（DAViD，细节含推测）"
    write_preview(args.output, mm, faces, title)
    middle = np.median(p[head], 0)
    front = (p[:, 2] > middle[2]) & (p[:, 1] > -0.1) & (p[:, 1] < 0.17)
    front &= np.linalg.norm(p[:, [0, 2]] - middle[[0, 2]], axis=1) < 0.2
    add_closeups(args.output, mm, faces, front)
    if keep is not None:
        for label, area in (
            ("lower face", front & (p[:, 1] < 0.03)),
            ("eyes", front & (np.abs(p[:, 1] - 0.065) < 0.025)),
            ("upper head", p[:, 1] > 0.16),
        ):
            print(f"RESULT measured detail weight, {label}: mean {keep[area].mean():.2f}")
    summary = {
        "faces": len(faces),
        "measured_points_to_surface_percent_of_camera_distance": {
            "median": round(float(np.median(gap)) * 100, 3),
            "p95": round(float(np.percentile(gap, 95)) * 100, 3),
        },
        "head_moved_from_base_percent_of_camera_distance_p95": round(
            float(np.percentile(moved, 95)) * 100, 3
        ),
        "view_spread_deg_median": round(float(np.median(spread[head & (trust > 0)])), 1),
        "head_vertices_with_predicted_normals": round(float((trust[head] > 0).mean()), 3),
        "provenance": "strong relief measured by stereo; even areas follow DAViD normals; "
        "closed holes are inferred, see the base"
        if args.detail
        else f"shape above about {args.scale_mm:g} mm measured by stereo; finer detail "
        "inferred by DAViD normals averaged over views",
        "scale": f"arbitrary; height set to {args.height_mm:g} mm",
        "printable": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("RESULT", json.dumps(summary))


if __name__ == "__main__":
    main()
