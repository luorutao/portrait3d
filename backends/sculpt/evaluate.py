"""Measure every model per region: roughness, movement, landmarks, outlines and support.

Lengths are millimetres in a print 180 mm tall (common scale for all models), not real head
millimetres. Distances are from points to triangles.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from geometry import View, edges_of, link_matrix, spread, to_surface, vertex_normals
from regions import KEY_POINTS, REGIONS
from scipy.spatial import cKDTree

sys.path.append(str(Path(__file__).parents[1] / "colmap"))
from meshio_lite import positions, read_ply  # noqa: E402


def outward(p, f):
    f = f.astype(np.int64)
    return f if np.sum(vertex_normals(p, f) * (p - p.mean(0))) > 0 else f[:, ::-1].copy()


def roughness(p, f, chosen, width: float) -> np.ndarray:
    """Height above the surface averaged over about `width`, whatever the triangle size."""
    e = edges_of(f)
    step = np.median(np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)[chosen[e[:, 0]]])
    rounds = max(2, round(2 * (width / step) ** 2))
    broad = spread(p, link_matrix(len(p), e), rounds)
    return np.sum((p - broad) * vertex_normals(broad, f), 1)


def looking(azimuth: float, elevation: float, size: int = 900) -> View:
    """Distant camera, y up, that shows the whole bust."""
    a, e = np.radians([azimuth, elevation])
    back = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    right = np.array([np.cos(a), 0, -np.sin(a)])
    R = np.stack([right, -np.cross(back, right), -back])
    K = [[10 * size, 0, size / 2], [0, 10 * size, size / 2], [0, 0, 1]]
    return View({"name": "", "size": [size, size], "K": K, "R": R, "t": -R @ (back * 12)})


def outline_gap(p, f, q, g, cut: float) -> tuple[float, float]:
    """Mean and 95th percentile distance between head outlines, in model units, over 12 views."""
    gaps = []
    for azimuth in range(0, 360, 30):
        view = looking(azimuth, 0)
        lines = []
        for x, faces in ((p, f), (q, g)):
            solid = np.isfinite(view.raster(x, faces)[0]).astype(np.uint8)
            solid[int(view.project(np.array([[0, cut, 0.0]]))[0][0, 1]) :] = 0
            lines.append(solid)
        rows = slice(0, int(view.project(np.array([[0, cut, 0.0]]))[0][0, 1]) - 3)
        edge = [s - cv2.erode(s, np.ones((3, 3), np.uint8)) for s in lines]
        away = cv2.distanceTransform(1 - edge[1], cv2.DIST_L2, 5)
        gaps.append(away[rows][edge[0][rows] > 0] * 12 / view.K[0, 0])
    gaps = np.concatenate(gaps)
    return float(gaps.mean()), float(np.percentile(gaps, 95))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True, help="ply in the upright frame")
    parser.add_argument("--refined", type=Path, required=True, help="same mesh after AI, in mm")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    start = dict(np.load(args.start / "start.npz"))
    mm = json.loads((args.variants / "settings.json").read_text())["mm_per_unit"]
    p, f = start["p"], start["f"]
    table, g = read_ply(args.original)
    q = positions(table)
    g = outward(q, g)
    ai = positions(read_ply(args.refined)[0])
    fit = np.linalg.lstsq(np.c_[ai[:, 1], np.ones(len(ai))], q[:, 1], rcond=None)[0]
    ai = ai * fit[0] + [0, fit[1], 0]
    nearest = cKDTree(p).query(q, workers=-1)[1]
    trust_q = np.clip((0.010 - table["gap"]) / 0.006, 0, 1)
    models = {
        "original": (q, g, start["weights"][nearest], trust_q),
        "ai": (ai, g, start["weights"][nearest], trust_q),
        "start": (p, f, start["weights"], start["trust"]),
    }
    for path in sorted(args.variants.glob("v*.npy")):
        models[path.stem] = (np.load(path).astype(float), f, start["weights"], start["trust"])
    marks = start["landmarks"]
    report, fields = {}, {}
    for name, (x, faces, weights, trust) in models.items():
        label = weights.argmax(1)
        floor = x[:, 1] < x[:, 1].min() + 3e-3
        texture = roughness(x, faces, ~floor & (label < 9), 1.5 / mm)
        far = to_surface(x, q, g)[0]
        corner = x[faces]
        area = (
            np.linalg.norm(
                np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1
            )
            / 2
        )
        area = np.bincount(faces.ravel(), np.repeat(area / 3, 3), len(x)) * mm**2
        own = None
        if name.startswith("v"):
            own = np.linalg.norm(x - p, axis=1)
        elif name == "ai":
            own = np.linalg.norm(x - q, axis=1)
        rows = {}
        for i, region in enumerate(REGIONS):
            m = (label == i) & ~floor
            good = m & (trust > 0.5)
            if not good.any():
                raise SystemExit(f"{name}: region {region} has no measured surface")
            rows[region] = {
                "roughness_um": round(1000 * mm * float(np.sqrt(np.mean(np.minimum(np.abs(texture[good]), 0.01) ** 2)))),  # noqa: E501
                "from_original_mm": [round(float(v) * mm, 3) for v in (np.median(far[good]), np.percentile(far[good], 95), far[good].max())],  # noqa: E501
                "supported_share": round(float(area[good].sum() / area[m].sum()), 3),
                "unsupported_mm2": round(float(area[m & (trust < 0.05)].sum())),
            }  # fmt: skip
            if own is not None:
                rows[region]["moved_mm"] = [round(float(v) * mm, 3) for v in (np.median(own[m]), np.percentile(own[m], 95), own[m].max())]  # fmt: skip  # noqa: E501
        entry = {"regions": rows}
        if own is not None:
            base, moved = (p, x) if name.startswith("v") else (q, x)
            at = cKDTree(base).query(np.nan_to_num(marks), k=6)[1]
            shift = np.linalg.norm((moved[at] - base[at]).mean(1), axis=1) * mm
            entry["landmarks_mm"] = {
                k: round(float(shift[v].max()), 3) for k, v in KEY_POINTS.items()
            }
            cut = marks[152, 1] - 0.02
            entry["outline_mm"] = [
                round(v * mm, 3) for v in outline_gap(x, faces, base, faces, cut)
            ]
        report[name] = entry
        fields[f"{name}_moved"] = (own if own is not None else far).astype(np.float32) * mm
        fields[f"{name}_trust"] = trust.astype(np.float32)
        fields[f"{name}_label"] = label.astype(np.uint8)
    np.savez(args.output / "fields.npz", ai=ai, **fields)
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=1) + "\n")
    print("roughness (print micrometres) / supported share")
    for region in REGIONS:
        print(f"{region:10s}", *(f"{n}:{e['regions'][region]['roughness_um']}" for n, e in report.items()),  # noqa: E501
              "moved p95", *(e["regions"][region]["moved_mm"][1] for n, e in report.items() if "moved_mm" in e["regions"][region]),  # noqa: E501
              "sup", report["original"]["regions"][region]["supported_share"], report["start"]["regions"][region]["supported_share"])  # fmt: skip  # noqa: E501
    for name, e in report.items():
        if "outline_mm" in e:
            print(name, "outline", e["outline_mm"], "landmarks", e["landmarks_mm"])


if __name__ == "__main__":
    main()
