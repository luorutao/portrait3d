"""Check that this environment performs real GPU dense reconstruction.

Renders a textured ellipsoid, roughly head sized, in front of a textured wall. Runs feature
extraction, matching, mapping, undistortion, patch-match stereo and fusion, then compares the
result with the known shape. Camera poses are estimated, not given; the true camera centres
only set the scale and frame for the comparison.

    uv run --locked --project backends/colmap python backends/colmap/verify_dense.py --output DIR

Exit code 0 means every check passed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from lens import mapping_options

WIDTH, HEIGHT, FOCAL = 640, 480, 740.0
RADII = np.array([0.075, 0.115, 0.095])  # metres
WALL_Z = -0.25
DISTANCE = 0.50
VIEWS = 9
ARC_DEGREES = 64


def noise(points: np.ndarray, cell: float, grid: np.ndarray) -> np.ndarray:
    """Trilinear value noise fixed to the object, so that all views agree."""
    scaled = points / cell
    base = np.floor(scaled).astype(int)
    part = scaled - base
    size = grid.shape[0]
    total = np.zeros(points.shape[:-1])
    for corner in np.ndindex(2, 2, 2):
        weight = np.prod(np.where(corner, part, 1 - part), axis=-1)
        i, j, k = np.moveaxis((base + corner) % size, -1, 0)
        total += weight * grid[i, j, k]
    return total


def camera(angle: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera rotation and camera centre, looking at the origin (x right, y down)."""
    centre = np.array([DISTANCE * np.sin(angle), height, DISTANCE * np.cos(angle)])
    forward = -centre / np.linalg.norm(centre)
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(forward, right), forward]), centre


def render(rotation: np.ndarray, centre: np.ndarray, grid: np.ndarray) -> np.ndarray:
    u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
    rays = np.stack([(u - WIDTH / 2) / FOCAL, (v - HEIGHT / 2) / FOCAL, np.ones_like(u)], -1)
    rays = rays @ rotation
    a = np.sum((rays / RADII) ** 2, -1)
    b = 2 * np.sum(rays / RADII * (centre / RADII), -1)
    c = np.sum((centre / RADII) ** 2) - 1
    disc = b * b - 4 * a * c
    hit = disc > 0
    near = np.where(hit, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        wall = (WALL_Z - centre[2]) / rays[..., 2]
    visible_wall = np.isfinite(wall) & (wall > 0) & (wall < 5)
    depth = np.where(hit, near, np.where(visible_wall, wall, 0))
    points = centre + rays * depth[..., None]
    value = sum(w * noise(points, s, grid) for s, w in ((0.02, 0.4), (0.007, 0.35), (0.0025, 0.25)))
    image = np.where(hit | visible_wall, 30 + 200 * np.clip(value * 1.4 - 0.2, 0, 1), 0)
    return image.astype(np.uint8)


def completeness(points: np.ndarray, view: np.ndarray, tolerance: float) -> float:
    """Share of the body surface facing `view` that has a fused point within `tolerance`."""
    normal = np.random.default_rng(1).normal(size=(3000, 3))
    surface = normal / np.linalg.norm(normal, axis=1, keepdims=True) * RADII
    outward = surface / RADII**2
    outward /= np.linalg.norm(outward, axis=1, keepdims=True)
    towards = view - surface
    towards /= np.linalg.norm(towards, axis=1, keepdims=True)
    surface = surface[np.sum(outward * towards, axis=1) > 0.5]
    nearest = [np.min(np.sum((points - s) ** 2, axis=1)) for s in surface]
    return float(np.mean(np.sqrt(nearest) < tolerance))


class GpuMonitor(threading.Thread):
    """Samples this process's own GPU memory, and overall utilisation."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.stop, self.memory, self.utilisation = threading.Event(), 0, 0

    def run(self) -> None:
        import os

        while not self.stop.is_set():
            apps = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
            ).stdout
            for line in apps.splitlines():
                pid, used = (part.strip() for part in line.split(","))
                if pid == str(os.getpid()) and used.isdigit():
                    self.memory = max(self.memory, int(used))
            load = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
            ).stdout.split()
            if load and load[0].isdigit():
                self.utilisation = max(self.utilisation, int(load[0]))
            self.stop.wait(0.2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    root: Path = parser.parse_args().output
    images = root / "images"
    images.mkdir(parents=True)  # fails rather than reuse old results
    times: dict[str, float] = {}

    def timed(name, function, *args, **kwargs):
        start = time.monotonic()
        value = function(*args, **kwargs)
        times[name] = round(time.monotonic() - start, 1)
        return value

    if not pycolmap.has_cuda:
        print("FAIL: this pycolmap build has no CUDA support")
        return 1
    pycolmap.set_random_seed(0)
    grid = np.random.default_rng(0).random((64, 64, 64))
    centres = {}

    def render_all() -> None:
        angles = np.radians(np.linspace(-ARC_DEGREES / 2, ARC_DEGREES / 2, VIEWS))
        for i, angle in enumerate(angles):
            rotation, centre = camera(angle, 0.05 * (-1) ** i)
            name = f"{i:03d}.png"
            cv2.imwrite(str(images / name), render(rotation, centre, grid))
            centres[name] = centre

    timed("render", render_all)
    monitor = GpuMonitor()
    monitor.start()
    database, sparse, dense = root / "database.db", root / "sparse", root / "dense"
    sparse.mkdir()
    timed(
        "features",
        pycolmap.extract_features,
        database,
        images,
        camera_mode=pycolmap.CameraMode.SINGLE,
        device=pycolmap.Device.cuda,
    )
    timed("matching", pycolmap.match_exhaustive, database, device=pycolmap.Device.cuda)
    models = timed(
        "mapping",
        pycolmap.incremental_mapping,
        database,
        images,
        sparse,
        options=mapping_options("free"),
    )
    if not models:
        print("FAIL: no sparse model")
        return 1
    best = max(models, key=lambda k: models[k].num_reg_images())
    timed("undistort", pycolmap.undistort_images, dense, sparse / str(best), images)
    options = pycolmap.PatchMatchOptions()
    options.num_iterations = 3  # enough for a check; keeps the run under a minute
    timed("patch_match_cuda", pycolmap.patch_match_stereo, dense, options=options)
    (dense / "fused").mkdir()
    fused = timed("fusion", pycolmap.stereo_fusion, dense / "fused", dense)
    monitor.stop.set()
    monitor.join()

    names = list(centres)
    align = pycolmap.RANSACOptions()
    align.max_error = 0.005
    sim3 = pycolmap.align_reconstruction_to_locations(
        models[best], names, np.array([centres[n] for n in names]), 3, align
    )
    depth_maps = len(list((dense / "stereo" / "depth_maps").glob("*.geometric.bin")))
    xyz = np.array([p.xyz for p in fused.points3D.values()])
    if sim3 is None or not len(xyz):
        print("FAIL: alignment failed or no fused points")
        return 1
    matrix = sim3.matrix()
    xyz = xyz @ matrix[:3, :3].T + matrix[:3, 3]
    # First-order distance to the ellipsoid, valid close to its surface.
    level = np.linalg.norm(xyz / RADII, axis=1)
    distance = level * (level - 1) / np.linalg.norm(xyz / RADII**2, axis=1)
    wall = np.abs(xyz[:, 2] - WALL_Z)
    body = np.abs(distance) < wall
    error_mm = np.abs(distance[body]) * 1000
    covered = completeness(xyz[body], centres[f"{VIEWS // 2:03d}.png"], 0.002)
    registered = models[best].num_reg_images()
    result = {
        "pycolmap": pycolmap.__version__,
        "registered_views": f"{registered}/{VIEWS}",
        "mean_reprojection_error_px": round(models[best].compute_mean_reprojection_error(), 3),
        "geometric_depth_maps": depth_maps,
        "fused_points_on_body": int(body.sum()),
        "facing_surface_covered_within_2_mm": round(covered, 3),
        "body_error_mm": {
            "median": round(float(np.median(error_mm)), 3),
            "p95": round(float(np.percentile(error_mm, 95)), 3),
        },
        "gpu_memory_peak_mib": monitor.memory,
        "gpu_utilisation_peak_percent": monitor.utilisation,
        "seconds": times,
    }
    checks = {
        "all_views_registered": registered == VIEWS,
        "depth_map_for_every_view": depth_maps == VIEWS,
        "gpu_used_by_this_process": monitor.memory > 0,
        "facing_surface_covered": covered > 0.9,
        "median_error_below_0.5_mm": float(np.median(error_mm)) < 0.5,
    }
    result["checks"] = checks
    (root / "verify_dense.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
