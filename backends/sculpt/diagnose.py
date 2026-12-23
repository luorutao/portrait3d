"""Attribute surface artifacts to their source, per region, from existing results.

Compares single depth maps, pairs of depth maps, the fused cloud, and meshes before and after
AI refinement. Lengths are percent of the camera distance, because the capture has no metric scale.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from geometry import View, edges_of, face_normals, link_matrix, spread, to_surface, vertex_normals
from regions import REGIONS, load_cameras
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "colmap"))
from meshio_lite import positions, read_ply


def load_mesh(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    table, f = read_ply(path)
    p, f = positions(table), f.astype(np.int64)
    if np.sum(vertex_normals(p, f) * (p - p.mean(0))) < 0:
        f = f[:, ::-1].copy()
    return p, f, table


def relief(p: np.ndarray, f: np.ndarray, rounds: int = 12) -> np.ndarray:
    """Signed height of each vertex above its smoothed surroundings: the fine texture."""
    link = link_matrix(len(p), edges_of(f))
    broad = spread(p, link, rounds)
    return np.sum((p - broad) * vertex_normals(broad, f), 1)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def read_depth(path: Path) -> np.ndarray:
    width, height, _, body = path.read_bytes().split(b"&", 3)
    return np.frombuffer(body, "<f4").reshape(int(height), int(width))


def depth_noise(dense: Path, cameras: list[dict], unit: float, p, f, label) -> dict[str, dict]:
    """Fine error inside single depth maps, and broad disagreement between neighbouring views."""
    views = [View(c) for c in cameras]
    maps = {}
    for view in views[::3]:
        depth = read_depth(dense / "stereo/depth_maps" / f"{view.name}.geometric.bin") / unit
        model, owner = view.raster(p, f)
        valid = (depth > 0) & (owner >= 0) & (np.abs(depth / model - 1) < 0.02)
        gap = np.where(valid, depth - model, 0).astype(np.float32)
        weight = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), 6)
        broad = cv2.GaussianBlur(gap, (0, 0), 6) / np.maximum(weight, 1e-6)
        maps[view.name] = (gap - broad, broad, valid & (weight > 0.6), owner)
    fine, coarse = {r: [] for r in REGIONS}, {r: [] for r in REGIONS}
    for residual, broad, valid, owner in maps.values():
        where = label[f[owner[valid], 0]]
        a, b = residual[valid], broad[valid]
        for i, region in enumerate(REGIONS):
            take = where == i
            if take.sum() > 200:
                fine[region].append(rms(a[take]))
                coarse[region].append(float(np.median(np.abs(b[take] - np.median(b)))))
    return {
        r: {
            "single_depth_map_noise": round(float(np.median(fine[r])) * 100, 3)
            if fine[r]
            else None,
            "view_misalignment": round(float(np.median(coarse[r])) * 100, 3) if coarse[r] else None,
        }
        for r in REGIONS
    }


def cloud_noise(points: np.ndarray, normals: np.ndarray, at: np.ndarray, radius: float = 0.006):
    """Scatter of fused points about their local plane, at the given positions."""
    tree = cKDTree(points)
    result = np.full(len(at), np.nan)
    for i, index in enumerate(tree.query_ball_point(at, radius, workers=-1)):
        if len(index) >= 8:
            q = points[index]
            result[i] = np.linalg.svd(q - q.mean(0), compute_uv=False)[-1] / np.sqrt(len(q))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--measured", type=Path, required=True, help="completed measured mesh")
    parser.add_argument("--refined", type=Path, required=True, help="same mesh after AI (mm, ply)")
    parser.add_argument("--regions", type=Path, required=True, help="npz for the measured mesh")
    parser.add_argument("--dense", type=Path, required=True)
    parser.add_argument("--unit", type=float, required=True, help="camera distance in the poses")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    p, f, table = load_mesh(args.measured / "base.ply")
    cameras = load_cameras(args.measured / "cameras.json")
    label = np.load(args.regions)["weights"].argmax(1)
    floor = p[:, 1] < p[:, 1].min() + 2e-3
    label[floor] = -1

    after = positions(read_ply(args.refined)[0])
    fit = np.linalg.lstsq(np.c_[after[:, 1], np.ones(len(after))], p[:, 1], rcond=None)[0]
    after = after * fit[0] + [0, fit[1], 0]  # undo the print scaling, using matching vertices

    cloud, _ = read_ply(args.measured / "points.ply")
    cloud_p = positions(cloud)
    cloud_n = np.stack([cloud[k] for k in ("nx", "ny", "nz")], 1)
    rng = np.random.default_rng(0)
    texture_before, texture_after = relief(p, f), relief(after, f)
    moved = np.linalg.norm(after - p, axis=1)
    flat, _ = face_normals(p, f)
    smooth = vertex_normals(p, f)
    faceting = np.degrees(np.arccos(np.clip(np.sum(flat * smooth[f[:, 0]], 1), -1, 1)))
    depth = depth_noise(args.dense, cameras, args.unit, p, f, label)
    report = {}
    for i, region in enumerate(REGIONS):
        own = np.flatnonzero(label == i)
        if len(own) < 100:
            continue
        chosen = rng.choice(own, min(1500, len(own)), replace=False)
        noise = cloud_noise(cloud_p, cloud_n, p[chosen])
        supported = table["gap"][own] < 0.003
        gap = to_surface(p[chosen], p, f)[0]  # zero by definition; a check of the measure itself
        assert gap.max() < 1e-9
        report[region] = {
            **depth[region],
            "fused_cloud_scatter": round(float(np.nanmedian(noise)) * 100, 3),
            "mesh_relief_before_ai": round(rms(texture_before[own]) * 100, 3),
            "mesh_relief_after_ai": round(rms(texture_after[own]) * 100, 3),
            "ai_displacement_p95": round(float(np.percentile(moved[own], 95)) * 100, 3),
            "flat_shading_angle_deg": round(float(np.median(faceting[label[f[:, 0]] == i])), 1),
            "relief_where_unsupported": round(rms(texture_before[own[~supported]]) * 100, 3)
            if (~supported).sum() > 50
            else None,
            "unsupported_share": round(float((table["gap"][own] > 0.008).mean()), 3),
        }
        print(f"RESULT {region}: {report[region]}", flush=True)
    (args.output / "diagnosis.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez(args.output / "fields.npz", relief_before=texture_before.astype(np.float32),
             relief_after=texture_after.astype(np.float32), label=label.astype(np.int8),
             gap=table["gap"], moved=moved.astype(np.float32))  # fmt: skip


if __name__ == "__main__":
    main()
