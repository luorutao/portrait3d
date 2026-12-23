"""Experimental: one clean base mesh from the head, body and rear clouds.

Differences from pilot_complete.py:
- A fused point needs a minimum number of different images, not pixels.
- Head and body meet by region (chin and jaw always come from the head), not at a height.
- In the neck overlap, distance and normal agreement are measured both ways, and the body is bent
  smoothly onto the head before the clouds are joined.
- The bust is cut to an ellipse and ends in a flat floor, which is artificial and marked as such.

Vertices store the distance to the nearest measurement. More than `--reach` counts as inferred.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap
from meshio_lite import large_pieces, positions, read_ply, write_ply
from pilot_base import follow, fuse
from pilot_complete import cloud, match_surface, open_edges, upright
from pilot_dense import largest_model
from scipy.ndimage import (
    gaussian_filter,
    map_coordinates,
)
from scipy.spatial import ConvexHull, Delaunay, cKDTree

BODY_PARTS = ("neck", "shoulders", "clothing")
DETAILED = ("eyes", "nose", "lips", "forehead", "ears", "hair")


def distinct_views(path: Path) -> np.ndarray:
    """Number of different images behind each fused point, from COLMAP's .vis file."""
    data = path.read_bytes()
    count = int(np.frombuffer(data, "<u8", 1)[0])
    values = np.frombuffer(data, "<u4", offset=8)
    items = values.tolist()
    result, at = np.zeros(count, np.int32), 0
    for i in range(count):
        length = items[at]
        result[i] = len(set(items[at + 1 : at + 1 + length]))
        at += length + 1
    return result


def agreement(a, na, b, nb, limit: float) -> dict[str, float]:
    """Distances both ways between two overlapping clouds, along the normal, and their angle."""
    result = {}
    for label, (p, n, q, m) in {"a_to_b": (a, na, b, nb), "b_to_a": (b, nb, a, na)}.items():
        gap, index = cKDTree(q).query(p, workers=-1)
        ok = gap < limit
        along = np.abs(np.sum((q[index[ok]] - p[ok]) * m[index[ok]], 1))
        angle = np.degrees(np.arccos(np.clip(np.sum(n[ok] * m[index[ok]], 1), -1, 1)))
        result[label] = {
            "overlapping": round(float(ok.mean()), 3),
            "median_percent": round(float(np.median(along)) * 100, 3),
            "p95_percent": round(float(np.percentile(along, 95)) * 100, 3),
            "normals_within_30_deg": round(float((angle < 30).mean()), 3),
        }
    return result


def bend(p, n, head, head_n, near: float = 0.02, width: float = 0.025, fade: float = 0.07):
    """Move `p` along a smooth field that closes its gap to `head`, fading out with distance."""
    gap, index = cKDTree(head).query(p, workers=-1)
    ok = (gap < near) & (np.sum(n * head_n[index], 1) > 0.7)
    if ok.sum() < 50:
        return p, np.zeros(len(p))
    pull = np.sum((head[index[ok]] - p[ok]) * n[ok], 1)[:, None] * n[ok]
    pick = np.random.default_rng(0).permutation(ok.sum())[:6000]
    anchor, pull = p[ok][pick], pull[pick]
    distance, nearest = cKDTree(anchor).query(p, k=60, workers=-1)
    weight = np.exp(-(distance**2) / (2 * width**2)) + 1e-9
    # Medians would leave steps, so use a mean of pulls after clipping the largest tenth.
    limit = np.percentile(np.linalg.norm(pull, axis=1), 90)
    pull = pull * np.minimum(1, limit / (np.linalg.norm(pull, axis=1, keepdims=True) + 1e-12))
    field = np.einsum("ij,ijk->ik", weight, pull[nearest]) / weight.sum(1, keepdims=True)
    field *= np.exp(-(distance[:, :1] ** 2) / (2 * fade**2))
    return p + field, np.linalg.norm(field, axis=1)


def drop_strays(p: np.ndarray, n: np.ndarray, neighbours: int = 16) -> np.ndarray:
    """Keep points that lie on the plane of their neighbours and share their direction."""
    distance, index = cKDTree(p).query(p, k=neighbours + 1, workers=-1)
    index, distance = index[:, 1:], distance[:, -1]
    offset = np.median(np.abs(np.einsum("ijk,ik->ij", p[index] - p[:, None], n)), 1)
    alike = (np.einsum("ijk,ik->ij", n[index], n) > 0.5).mean(1)
    return (
        (distance < 6 * np.median(distance))
        & (offset < np.percentile(offset, 98) + 1e-12)
        & (alike > 0.5)
    )


def covered(p, n, better, height: float = 0.035, width: float = 0.006) -> np.ndarray:
    """Points that lie above or below surface already given by a better cloud.

    Clouds from different runs differ by more than their noise. Keeping both would make two sheets
    with a pocket between them. The test column stands on the point, along its normal.
    """
    thin = better[np.unique(np.round(better / 0.003).astype(int), axis=0, return_index=True)[1]]
    tree = cKDTree(thin)
    result = np.zeros(len(p), bool)
    for level in np.arange(-height, height + 1e-9, width):
        result |= tree.query(p + level * n, workers=-1)[0] < width
    return result


def one_layer(p, n, height: float = 0.03, width: float = 0.008) -> np.ndarray:
    """Points close to the middle of all points in their column, so one sheet remains."""
    tree = cKDTree(p)
    offset = np.zeros(len(p))
    index = tree.query(p, k=300, distance_upper_bound=height, workers=-1)[1]
    for start in range(0, len(p), 20000):
        i = index[start : start + 20000]
        own = slice(start, start + len(i))
        gap = p[np.minimum(i, len(p) - 1)] - p[own, None]
        along = np.einsum("ijk,ik->ij", gap, n[own])
        aside = np.linalg.norm(gap - along[..., None] * n[own, None], axis=2)
        along = np.where((i < len(p)) & (aside < width), along, np.nan)
        offset[own] = np.nanmedian(along, axis=1)
    return np.abs(offset) < 0.004


def plane_normals(p: np.ndarray, n: np.ndarray, neighbours: int = 40) -> np.ndarray:
    """Normals of the local plane through neighbouring points, facing the same side as `n`.

    Fused stereo normals come from single matching windows and are far noisier than positions.
    """
    result = np.empty_like(p)
    tree = cKDTree(p)
    for start in range(0, len(p), 200000):
        part = slice(start, start + 200000)
        index = tree.query(p[part], k=neighbours, workers=-1)[1]
        near = p[index] - p[index].mean(1, keepdims=True)
        vectors = np.linalg.eigh(np.einsum("ijk,ijl->ikl", near, near))[1][:, :, 0]
        side = np.sign(np.einsum("ij,ij->i", vectors, n[index].sum(1)))
        result[part] = vectors * np.where(side == 0, 1, side)[:, None]
    return result


def bust_middle(p: np.ndarray, floor: float) -> np.ndarray:
    low = p[p[:, 1] < floor + 0.12][:, [0, 2]]
    return (np.percentile(low, 3, 0) + np.percentile(low, 97, 0)) / 2


def bust_frame(p: np.ndarray, floor: float, a: float, b: float, step: float = 0.002):
    """Flat floor under the bust, cut to an ellipse. Returns the inside test, points and normals.

    There is no wall on purpose: where clothing ends before the ellipse, a wall stands free and
    the closed surface grew a second sheet behind it, 40% more area in total (E012).
    """
    inside = np.linalg.norm((p[:, [0, 2]] - bust_middle(p, floor)) / [a, b], axis=1) < 1
    ring = p[inside & (p[:, 1] < floor + 0.03)][:, [0, 2]]
    outline = ring[ConvexHull(ring).vertices]
    axis = np.arange(-0.6, 0.6, step)
    grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    grid = grid[Delaunay(outline).find_simplex(grid) >= 0]
    ground = np.stack([grid[:, 0], np.full(len(grid), floor), grid[:, 1]], 1)
    return inside, ground, np.tile([0.0, -1.0, 0.0], (len(ground), 1))


def outline_points(cameras: list[dict], folder: Path, floor: float, level=0.3, step=0.005):
    """Boundary of the space that the photo outlines allow, with outward normals.

    A place that falls on the background in more than `level` of the views cannot be part of the
    head. The tolerance absorbs small head movements and wrong masks.
    """
    axes = [
        np.arange(-0.32, 0.32, step),
        np.arange(floor, 0.42, step),
        np.arange(-0.32, 0.32, step),
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    p = grid.reshape(-1, 3)
    out, total = np.zeros(len(p), np.float32), np.zeros(len(p), np.float32)
    for camera in cameras:
        path = folder / f"{camera['name']}.npz"
        if not path.exists():
            continue
        data = np.load(path)
        ground = data["parts"][0]
        local = p @ np.array(camera["R"]).T + camera["t"]
        image = local @ np.array(camera["K"]).T
        pixel = image[:, :2] / image[:, 2:]
        inside = (
            (local[:, 2] > 0) & (pixel >= 2).all(1) & (pixel < np.array(camera["size"]) - 2).all(1)
        )
        x, y = (pixel[inside] / int(data["step"])).astype(int).T
        x, y = x.clip(0, ground.shape[1] - 1), y.clip(0, ground.shape[0] - 1)
        out[inside] += ground[y, x] > 200
        total[inside] += 1
    share = np.where(total >= 10, out / np.maximum(total, 1), 0).reshape(grid.shape[:3])
    share = gaussian_filter(share, 1)
    slope = np.stack(np.gradient(share, step), -1)
    size = np.linalg.norm(slope, axis=-1)
    near = (np.abs(share - level) < size * step) & (size > 0.5)
    normal = slope[near] / size[near][:, None]

    def look(q):
        return map_coordinates(share, ((q - grid[0, 0, 0]) / step).T, order=1, mode="nearest")

    return grid[near] - ((share[near] - level) / size[near])[:, None] * normal, normal, look


def camera_list(model: pycolmap.Reconstruction, S: float, Q: np.ndarray, c: np.ndarray) -> list:
    """Cameras for points mapped by x' = S Q x + c. Depths grow by S, pixels stay the same."""
    result = []
    for image in sorted(model.images.values(), key=lambda i: i.name):
        camera, pose = model.cameras[image.camera_id], image.cam_from_world()
        R = pose.rotation.matrix() @ Q.T
        result.append(
            {
                "name": image.name,
                "size": [camera.width, camera.height],
                "K": camera.calibration_matrix().tolist(),
                "R": R.tolist(),
                "t": (S * pose.translation - R @ c).tolist(),
            }
        )
    return result


def similarity(function) -> tuple[float, np.ndarray, np.ndarray]:
    """Scale, rotation and shift of a function that is a similarity."""
    c = function(np.zeros((1, 3)))[0]
    A = (function(np.eye(3)) - c).T
    S = float(np.cbrt(np.linalg.det(A)))
    return S, A / S, c


def same_video(source: pycolmap.Reconstruction, target: pycolmap.Reconstruction, first: int):
    """Similarity between two pose sets of one video, from camera places at the same time.

    `first`: images of `target` with a lower index belong to that video.
    """

    def track(model, limit):
        found = []
        for image in model.images.values():
            index, frame = image.name.split(".")[0].split("_v")
            if int(index) < limit:
                R = image.cam_from_world().rotation.matrix()
                found.append((int(frame), image.projection_center(), R))
        found.sort(key=lambda x: x[0])
        return np.array([x[0] for x in found]), *(np.array([x[k] for x in found]) for k in (1, 2))

    frame, place, look = track(source, 10**9)
    other, there, view = track(target, first)
    inside = (other >= frame[0]) & (other <= frame[-1])
    other, there, view = other[inside], there[inside], view[inside]
    here = np.stack([np.interp(other, frame, place[:, k]) for k in range(3)], 1)
    nearest = np.abs(frame[:, None] - other).argmin(0)
    u, _, v = np.linalg.svd(np.einsum("nji,njk->ik", view, look[nearest]))
    Q = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    a, b = here - here.mean(0), there - there.mean(0)
    scale = float(np.sum((a @ Q.T) * b) / np.sum(a * a))
    shift = there.mean(0) - scale * Q @ here.mean(0)
    error = np.linalg.norm(scale * here @ Q.T + shift - there, axis=1)
    print(f"RESULT same video: {len(other)} shared views, camera error median "
          f"{np.median(error) / np.median(np.linalg.norm(b, axis=1)):.2%} of path radius")  # fmt: skip  # noqa: E501
    return scale, Q, shift


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--head", type=Path, required=True, help="output of pilot_base.py")
    parser.add_argument("--head-dense", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--body-poses", type=Path, required=True)
    parser.add_argument("--rear", type=Path, help="dense folder of extra views from behind")
    parser.add_argument("--rear-poses", type=Path, help="poses behind --rear")
    parser.add_argument("--rear-images", type=int, help="number of images of that video in --body")
    parser.add_argument("--regions", type=Path, required=True, help="npz of --regions-mesh")
    parser.add_argument("--regions-mesh", type=Path, required=True)
    parser.add_argument("--prior", type=Path, help="earlier closed mesh that fills gaps")
    parser.add_argument("--outlines", type=Path, help="part masks of the head views")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--images", type=int, default=4, help="different images per head point")
    parser.add_argument("--floor", type=float, default=-0.40)
    parser.add_argument("--ellipse", type=float, nargs=2, default=(0.36, 0.25))
    parser.add_argument("--reach", type=float, default=0.008)
    parser.add_argument("--depth", type=int, default=9)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    report: dict = {}
    model = largest_model(args.poses)[1]
    place, _ = upright(model)
    S0, Q0, c0 = similarity(place)

    head, head_n = cloud(read_ply(args.head / "fused_head.ply")[0])
    images = distinct_views(args.head / "fused_head.ply.vis")
    enough = images >= args.images
    report["head_points_with_enough_images"] = round(float(enough.mean()), 3)
    head, head_n = place(head[enough]), head_n[enough] @ Q0.T
    near = (np.abs(head[:, [0, 2]]) < 0.4).all(1) & (np.abs(head[:, 1]) < 0.45)
    head, head_n = head[near], head_n[near]
    solid = drop_strays(head, head_n)
    head, head_n = head[solid], head_n[solid]

    part = np.load(args.regions)
    names = ("forehead", "cheeks", "chin", "jawline", "eyes", "nose", "lips", "ears", "hair",
             "neck", "shoulders", "clothing")  # fmt: skip
    share = part["weights"][:, [names.index(k) for k in BODY_PARTS]].sum(1)
    fine = part["weights"][:, [names.index(k) for k in DETAILED]].sum(1)
    lookup = cKDTree(positions(read_ply(args.regions_mesh)[0]))

    def belongs_to_body(p):
        return share[lookup.query(p, k=5, workers=-1)[1]].mean(1)

    head_body = belongs_to_body(head)
    skull, skull_n = head[head_body < 0.5], head_n[head_body < 0.5]
    rng = np.random.default_rng(0)
    some = rng.permutation(len(skull))[:300000]

    def lay_on_head(poses: Path, sector: float, dense: Path, label: str, tolerance, views):
        source = largest_model(poses)[1]
        table, n = cloud(fuse(dense, args.output / f"fused_{label}.ply", tolerance, 2, None))
        good = distinct_views(args.output / f"fused_{label}.ply.vis") >= views
        table, n = table[good], n[good]
        move, _ = follow(source, model, sector)
        S, Q, c = similarity(lambda x: place(move(x)))
        p, n = S * table @ Q.T + c, n @ Q.T
        return p, n, (S, Q, c)

    body, body_n, (S1, Q1, c1) = lay_on_head(args.body_poses, 60, args.body, "body", 0.006, 3)
    close = np.flatnonzero((np.linalg.norm(body[:, [0, 2]], axis=1) < 0.3) & (body[:, 1] > -0.15))
    close = close[body[close, 1] < 0.4]
    close = rng.permutation(close)[:30000]
    s, R, t = match_surface(body[close], body_n[close], skull[some], skull_n[some], -0.06)
    body, body_n = s * body @ R.T + t, body_n @ R.T
    S1, Q1, c1 = s * S1, R @ Q1, s * R @ c1 + t
    near = (np.linalg.norm(body[:, [0, 2]], axis=1) < 0.5) & (body[:, 1] > args.floor - 0.02)
    body, body_n = body[near], body_n[near]
    solid = drop_strays(body, body_n)
    body, body_n = body[solid], body_n[solid]

    # Overlap: neck surface that both the head run and the body run measured.
    body_share = belongs_to_body(body)
    band_head = (head_body > 0.2) & (head[:, 1] > -0.30)
    band_body = (body_share > 0.2) & (body[:, 1] > -0.30)
    report["neck_before"] = agreement(
        head[band_head], head_n[band_head], body[band_body], body_n[band_body], 0.03
    )
    upper = head_body < 0.7  # the upper neck follows the head; the lower neck follows the body
    body, moved = bend(body, body_n, head[upper], head_n[upper])
    upper_band = band_head & upper
    report["neck_after"] = agreement(
        head[upper_band], head_n[upper_band], body[band_body], body_n[band_body], 0.03
    )
    report["body_bending_percent"] = {
        "median": round(float(np.median(moved[band_body])) * 100, 3),
        "max": round(float(moved.max()) * 100, 3),
    }

    keep_head = upper
    keep_body = ~covered(body, plane_normals(body, body_n, 80), head[keep_head])
    report["body_points_covered_by_head"] = round(float(1 - keep_body.mean()), 3)
    clouds = [(head[keep_head], head_n[keep_head], 0), (body[keep_body], body_n[keep_body], 1)]
    cameras = {"head": args.head / "cameras.json"}
    (args.output / "cameras.json").write_text(cameras["head"].read_text())
    (args.output / "cameras_body.json").write_text(
        json.dumps(camera_list(pycolmap.Reconstruction(args.body / "sparse"), S1, Q1, c1))
    )

    if args.rear:
        table, rear_n = cloud(fuse(args.rear, args.output / "fused_rear.ply", 0.006, 2, None))
        # Smooth dark hair matches in few views. Two images are accepted here, with low trust.
        support = distinct_views(args.output / "fused_rear.ply.vis")
        good = support >= 2
        support = support[good]
        s, R, t = same_video(
            largest_model(args.rear_poses)[1], largest_model(args.body_poses)[1], args.rear_images
        )
        S2, Q2, c2 = S1 * s, Q1 @ R, S1 * Q1 @ t + c1  # rear run, body run, upright frame
        rear, rear_n = S2 * table[good] @ Q2.T + c2, rear_n[good] @ Q2.T
        # Both ears are visible, so the sides tie the rear to the head.
        ties = np.concatenate([skull[some], body[body_share < 0.3]])
        ties_n = np.concatenate([skull_n[some], body_n[body_share < 0.3]])
        high = np.flatnonzero(
            (rear[:, 1] > -0.15) & (np.linalg.norm(rear[:, [0, 2]], axis=1) < 0.3)
        )
        high = rng.permutation(high)[:40000]
        s, R, t = match_surface(rear[high], rear_n[high], ties, ties_n, -0.1)
        report["rear_correction"] = {
            "scale": round(float(s), 4),
            "degrees": round(float(np.degrees(np.arccos((np.trace(R) - 1) / 2))), 2),
        }
        rear, rear_n = s * rear @ R.T + t, rear_n @ R.T
        S2, Q2, c2 = s * S2, R @ Q2, s * R @ c2 + t
        report["rear_overlap"] = agreement(
            rear[(rear[:, 1] > -0.1)], rear_n[rear[:, 1] > -0.1], ties, ties_n, 0.01
        )
        low, high = np.percentile(skull, [1, 99], axis=0)
        middle = (low + high) / 2
        near = np.linalg.norm((rear - middle)[:, [0, 2]], axis=1) < 0.32
        near &= rear[:, 1] > -0.3
        rear, rear_n, support = rear[near], rear_n[near], support[near]
        solid = drop_strays(rear, rear_n)
        rear, rear_n, support = rear[solid], rear_n[solid], support[solid]
        rear, _ = bend(rear, rear_n, skull, skull_n)
        flat = plane_normals(rear, rear_n, 150)
        single = one_layer(rear, flat)
        new = single & ~covered(rear, flat, np.concatenate([c[0] for c in clouds]))
        report["rear_points_in_one_layer"] = round(float(single.mean()), 3)
        # Behind the head the dense rear views replace the few points of the body run.
        clouds.append((rear[new], rear_n[new], np.where(support[new] >= 3, 2, 3)))
        (args.output / "cameras_rear.json").write_text(
            json.dumps(camera_list(pycolmap.Reconstruction(args.rear / "sparse"), S2, Q2, c2))
        )

    p = np.concatenate([c[0] for c in clouds])
    n = np.concatenate([c[1] for c in clouds])
    source = np.concatenate([np.broadcast_to(c[2], len(c[0])).astype(np.uint8) for c in clouds])
    # Between halves of the photos, plane normals agree better on plain skin and worse on eyes,
    # nose and forehead (E012), so stereo normals stay there.
    plain = (source > 0) | (fine[lookup.query(p, workers=-1)[1]] < 0.5)
    n = np.where(plain[:, None], plane_normals(p, n), n)
    inside, frame, frame_n = bust_frame(p, args.floor, *args.ellipse)
    inside |= p[:, 1] > -0.2  # never cut the head
    inside &= p[:, 1] > args.floor + 0.002
    p, n, source = p[inside], n[inside], source[inside]
    report["points"] = {
        k: int((source == i).sum())
        for i, k in enumerate(("head", "body", "rear", "rear_two_images"))
    }
    np.savez_compressed(args.output / "points.npz", p=p.astype(np.float32),
                        n=n.astype(np.float32), source=source)  # fmt: skip

    if args.prior:
        # Open gaps let the closed surface dive deep inside. An earlier closed model without such
        # pockets fills them. It is a guess there too, so it never counts as measured.
        table, prior_f = read_ply(args.prior)
        prior = positions(table)
        corner = prior[prior_f]
        cross = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        prior_n = np.stack(
            [np.bincount(prior_f.ravel(), np.repeat(cross[:, k], 3), len(prior)) for k in range(3)],
            1,
        )
        prior_n /= np.linalg.norm(prior_n, axis=1, keepdims=True) + 1e-20
        if np.sum(prior_n * (prior - prior.mean(0))) < 0:
            prior_n = -prior_n
        use = (prior[:, 1] > args.floor + 0.02) & (cKDTree(p).query(prior, workers=-1)[0] > 0.008)
        prior, prior_n = prior[use], prior_n[use]
        plan = np.abs(prior[:, [0, 2]] - bust_middle(p, args.floor)) / args.ellipse
        use = ((plan**2).sum(1) < 0.95) | (prior[:, 1] > -0.2)
        use[use] = ~covered(prior[use], prior_n[use], p)
        prior, prior_n = prior[use], prior_n[use]
        report["prior_points"] = len(prior)
        frame, frame_n = np.concatenate([frame, prior]), np.concatenate([frame_n, prior_n])

    def close(where, facing, label):
        """Watertight surface through the points."""
        names = ("x", "y", "z", "nx", "ny", "nz")
        table = np.zeros(len(where), [(k, "<f4") for k in names])
        for k, column in zip(names, np.concatenate([where, facing], 1).T, strict=True):
            table[k] = column
        write_ply(args.output / f"points{label}.ply", table)
        options = pycolmap.PoissonMeshingOptions()
        options.depth, options.trim, options.color = args.depth, 0, False
        target = args.output / f"closed{label}.ply"
        pycolmap.poisson_meshing(args.output / f"points{label}.ply", target, options)
        vertices, faces = read_ply(target)
        faces = faces[large_pieces(len(vertices), faces, 0.1)]
        used, faces = np.unique(faces, return_inverse=True)
        shape = positions(vertices)[used]
        shape[:, 1] = np.maximum(shape[:, 1], args.floor)
        return shape, faces.reshape(-1, 3)

    shape, faces = close(np.concatenate([p, frame]), np.concatenate([n, frame_n]), "")
    if args.outlines:
        # Guessed surface may not stick out of the photo outlines. Where it does, replace it by the
        # outline. That bounds the shape but does not measure it, so it still counts as inferred.
        limit, limit_n, outside = outline_points(
            json.loads(cameras["head"].read_text()), args.outlines, -0.2
        )
        guessed = cKDTree(p).query(shape, workers=-1)[0] > args.reach
        wrong = guessed & (outside(shape) > 0.33) & (shape[:, 1] > -0.18)
        nearest = cKDTree(shape).query(limit, workers=-1)[1]
        apart = cKDTree(p).query(limit, workers=-1)[0] > 0.012
        use = apart & wrong[nearest]
        report["outline_points"] = int(use.sum())
        report["guess_outside_outline_before"] = round(float(wrong.sum() / guessed.sum()), 3)
        shape, faces = close(
            np.concatenate([p, frame, limit[use]]),
            np.concatenate([n, frame_n, limit_n[use]]),
            "2",
        )
        guessed = cKDTree(p).query(shape, workers=-1)[0] > args.reach
        wrong = guessed & (outside(shape) > 0.33) & (shape[:, 1] > -0.18)
        report["guess_outside_outline_after"] = round(float(wrong.sum() / guessed.sum()), 3)
    gap = cKDTree(p).query(shape, workers=-1)[0]
    frame_gap = cKDTree(frame[: len(frame) - report.get("prior_points", 0)]).query(
        shape, workers=-1
    )[0]
    kind = np.where(gap <= args.reach, 0, np.where(frame_gap < 0.004, 2, 1)).astype(np.uint8)
    table = np.zeros(
        len(shape),
        [(k, "<f4") for k in ("x", "y", "z", "gap")] + [("inferred", "u1"), ("kind", "u1")],
    )
    table["x"], table["y"], table["z"] = shape.T
    table["gap"], table["inferred"], table["kind"] = gap, kind > 0, kind
    write_ply(args.output / "base.ply", table, faces)
    corner = shape[faces]
    area = np.linalg.norm(
        np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1
    )
    guess = (kind[faces] == 1).mean(1) > 0.5
    top = corner[:, :, 1].mean(1) > -0.12
    report |= {
        "faces": len(faces),
        "bad_edges": open_edges(faces),
        "inferred_share_of_head": round(float(area[guess & top].sum() / area[top].sum()), 3),
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("RESULT", json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
