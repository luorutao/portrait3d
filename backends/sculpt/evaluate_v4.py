"""Compare V3, V4A, V4B and V4C per region, and write the local comparison page.

Lengths are millimetres in a print 180 mm tall. Defect counts depend on the limits in defects.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from compare import PLACES, model_script, page_info, text
from defects import curvatures, detect
from evaluate import outline_gap, outward, roughness
from geometry import View, edges_of, to_surface, vertex_normals
from regions import KEY_POINTS, REGIONS, load_cameras
from restore import load_half
from scipy.spatial import cKDTree

sys.path.append(str(Path(__file__).parents[1] / "colmap"))
from meshio_lite import positions, read_ply  # noqa: E402

NAMES = {"v0": "原始版", "v3": "V3 雕塑", "v4a": "V4A 几何修复", "v4b": "V4B AI 辅助",
         "v4c": "V4C 专业雕塑"}  # fmt: skip


def photo_outline(p, f, cameras, folder: Path, cut: float, mm: float) -> float:
    """Median distance between the head outline and the person outline in the photos."""
    gaps = []
    for camera in cameras[::6]:
        path = folder / f"{camera['name']}.npz"
        if not path.exists():
            continue
        data = np.load(path)
        step = int(data["step"])
        ground = data["parts"][0]
        view = View(camera)
        solid = np.isfinite(view.raster(p, f)[0]).astype(np.uint8)
        photo = cv2.resize((ground < 128).astype(np.uint8), (view.width, view.height),
                           interpolation=cv2.INTER_NEAREST)  # fmt: skip
        row = int(view.project(np.array([[0, cut, 0.0]]))[0][0, 1])
        border = 3 * step
        rows, columns = slice(border, max(row, border)), slice(border, view.width - border)
        edge = photo - cv2.erode(photo, np.ones((3, 3), np.uint8))
        mine = solid - cv2.erode(solid, np.ones((3, 3), np.uint8))
        away = cv2.distanceTransform(1 - mine, cv2.DIST_L2, 5)
        value = away[rows, columns][edge[rows, columns] > 0]
        gaps.append(np.median(value) / view.K[0, 0] * np.linalg.norm(view.centre) * mm)
    return round(float(np.median(gaps)), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--v3", type=Path, required=True)
    parser.add_argument("--v4a", type=Path, required=True)
    parser.add_argument("--v4", type=Path, required=True)
    parser.add_argument("--halves", type=Path, nargs=2, required=True)
    parser.add_argument("--cameras", type=Path, required=True)
    parser.add_argument("--outlines", type=Path, required=True)
    parser.add_argument("--mm", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    start, mm = dict(np.load(args.start / "start.npz")), args.mm
    a, v4 = np.load(args.v4a), np.load(args.v4)
    halves = [load_half(x) for x in args.halves]
    cameras = load_cameras(args.cameras)
    p0, f0 = start["p"], start["f"]
    v3 = np.load(args.v3).astype(float)
    table, g = read_ply(args.original)
    original = positions(table)
    g = outward(original, g)
    near = cKDTree(p0).query(original, workers=-1)[1]
    none = np.zeros(len(original))
    zero = np.zeros(len(v4["f"]) and len(v4["v4a"]))
    models = {
        "v0": (original, g, start["weights"][near],
               np.clip((0.010 - table["gap"]) / 0.006, 0, 1), none, none),
        "v3": (v3, f0, start["weights"], start["trust"], np.zeros(len(v3)), np.zeros(len(v3))),
        "v4a": (v4["v4a"], v4["f"], a["weights"], a["trust"], zero, zero),
        "v4b": (v4["v4b"], v4["f"], a["weights"], a["trust"], v4["predicted"], zero),
        "v4c": (v4["v4c"], v4["f"], a["weights"], a["trust"], v4["predicted"], v4["artistic"]),
    }  # fmt: skip
    marks = start["landmarks"]
    cut = marks[152, 1] - 0.02
    report, scripts = {}, {}
    for name, (p, f, weights, trust, ai, art) in models.items():
        weights = weights.astype(float) / weights.sum(1, keepdims=True)
        found = detect(p, f, weights, mm, halves)
        label, area = weights.argmax(1), found["area"]
        floor = p[:, 1] < p[:, 1].min() + 3e-3
        grain = roughness(p, f, ~floor & (label < 9), 1.5 / mm) * mm
        from_v3 = to_surface(p, v3, f0)[0] * mm
        from_raw = to_surface(p, p0, f0)[0] * mm
        mean, gauss = (np.abs(x) for x in curvatures(p, f))
        rows = {}
        for i, region in enumerate(REGIONS):
            m = (label == i) & ~floor

            def three(x, m=m):
                return [round(float(v), 3) for v in (*np.percentile(x[m], [50, 95]), x[m].max())]

            rows[region] = {
                **found["table"][region],
                "roughness_um": round(
                    1000 * float(np.sqrt(np.mean(np.minimum(np.abs(grain[m]), 2.5) ** 2)))
                ),
                "from_v3_mm": three(from_v3),
                "from_measured_mm": three(from_raw),
                "unsupported_mm2": round(float(area[m & (trust < 0.05)].sum())),
                "median_mean_curvature_per_mm": round(float(np.median(mean[m])) / mm, 4),
                "median_gauss_curvature_per_mm2": round(float(np.median(gauss[m])) / mm**2, 5),
            }
        edges = edges_of(f)
        pairs, shared = np.unique(
            np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0, return_counts=True
        )
        at_floor = floor[pairs].all(1)
        known = start["scatter"] * mm < 2.5  # the others are not placed well enough to compare
        gap, where, _ = to_surface(np.nan_to_num(marks), p, f)
        raw = to_surface(np.nan_to_num(marks), p0, f0)[1]
        shift = np.where(known, np.linalg.norm(where - raw, axis=1), 0) * mm
        report[name] = {
            "regions": rows,
            "landmarks_mm": {
                k: round(float(shift[v].max()), 3) if known[v].any() else None
                for k, v in KEY_POINTS.items()
            },
            "landmarks_used": {k: int(known[v].sum()) for k, v in KEY_POINTS.items()},
            "outline_from_v3_mm": [round(v * mm, 3) for v in outline_gap(p, f, v3, f0, cut)],
            "outline_from_photos_mm": photo_outline(p, f, cameras, args.outlines, cut, mm),
            "edges_with_more_than_two_faces": int((shared > 2).sum()),
            "open_edges_above_floor": int(((shared == 1) & ~at_floor).sum()),
            "euler_number": len(p) - len(edges) + len(f),
        }
        key = {"v0": "old", "v3": "v3"}.get(name, "v4")
        script = model_script(NAMES[name], key, p, from_v3, trust, label)
        entry = json.loads(script[len("MODELS.push(") : -1])
        values = np.zeros((len(p), 4), np.uint8)
        values[:, 0], values[:, 1] = np.clip(from_v3 / 2, 0, 1) * 255, np.clip(trust, 0, 1) * 255
        values[:, 2] = label
        values[:, 3] = np.clip(128 + 42 * found["score"], 0, 255)
        extra = np.zeros((len(p), 4), np.uint8)
        extra[:, 0], extra[:, 1] = np.clip(ai, 0, 1) * 255, np.clip(art, 0, 1) * 255
        entry |= {"a": text(values), "b": text(extra)}
        scripts[name] = f"MODELS.push({json.dumps(entry)})"
        print(name, {k: (r["pits"], r["bumps"], r["roughness_um"]) for k, r in rows.items()},
              {k: v for k, v in report[name].items() if k != "regions"}, flush=True)  # fmt: skip
        assert vertex_normals(p, f).shape == p.shape
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=1) + "\n")
    info = page_info(start, below(report)) | {
        "heat": 2, "heatNote": "这里显示的是到 V3 表面的距离。",
        "modes": [["中性灰", 0], ["MatCap", 1], ["侧光", 2], ["平面着色", 6], ["侧光+平面", 7],
                  ["缺陷热力图", 8], ["位移热力图", 3], ["来源", 9], ["可信度", 4], ["分区", 5]],
    }  # fmt: skip
    files = {"info.js": f"INFO={json.dumps(info)}"}
    for key, f in {"old": g, "v3": f0, "v4": v4["f"]}.items():
        files[f"faces_{key}.js"] = f"BUFFERS[{key!r}]={text(f.astype('<u4'))!r}"
    files |= {f"model_{k}.js": v for k, v in scripts.items()}
    for name, body in files.items():
        (args.output / name).write_text(body)
    tags = "".join(f'<script src="{name}"></script>' for name in files)
    page = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")
    (args.output / "compare.html").write_text(page.replace("<!--DATA-->", tags), encoding="utf-8")
    print("RESULT page:", args.output / "compare.html")


def below(report: dict) -> str:
    head = "".join(f"<th>{NAMES[k]}</th>" for k in report)

    def rows(value):
        return "".join(
            f"<tr><td>{place}</td>"
            + "".join(f"<td>{value(e['regions'][r])}</td>" for e in report.values())
            + "</tr>"
            for r, place in zip(REGIONS, PLACES, strict=True)
        )

    def block(title, value):
        return f"<h3>{title}</h3><table><tr><th>区域</th>{head}</tr>{rows(value)}</table>"

    return (
        "<p>拖动旋转，滚轮缩放，按住 Shift 拖动平移，所有版本同步。毫米数按打印高度 180 毫米计算，"
        "不是真人尺寸。选“来源”可以看哪里是实测、AI 参考或艺术加工。</p>"
        + block("检测到的缺陷（凹坑 + 凸起）", lambda r: f"{r['pits']} + {r['bumps']}")
        + block("表面起伏（微米）", lambda r: r["roughness_um"])
        + block(
            "与 V3 的距离（毫米，中位数 / 95% / 最大）",
            lambda r: " / ".join(f"{v:.2f}" for v in r["from_v3_mm"]),
        )
        + block(
            "与实测表面的距离（毫米，中位数 / 95% / 最大）",
            lambda r: " / ".join(f"{v:.2f}" for v in r["from_measured_mm"]),
        )
    )


if __name__ == "__main__":
    main()
