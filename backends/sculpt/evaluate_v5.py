# ruff: noqa: E501
"""Check that V5 changed only the approved places, simulate printing, and write the local page.

Lengths are millimetres in a print 180 mm tall.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from compare import model_script, page_info, text
from evaluate import outline_gap
from eyes import QUIET, REACH, Eye, height_of
from geometry import edges_of, face_normals, vertex_normals
from local_repair import lower_cheeks, spots
from regions import KEY_POINTS, REGIONS
from scipy.ndimage import grey_closing, grey_opening

NAMES = {"v4c": "V4C 基准", "v5a": "V5A 自然写实", "v5b": "V5B 含蓄眼神", "v5c": "V5C 古典雕塑",
         "v5d1": "V5D1 自然眼睛", "v5d2": "V5D2 极淡虹膜", "v5d3": "V5D3 柔和虹膜"}  # fmt: skip
HEAT = 0.5  # full colour of the displacement map
NOZZLES = {"0.4": (0.42, 0.12), "0.2": (0.22, 0.08)}  # line width and layer height


def print_shape(height, step: float, line: float, layer: float):
    """What a nozzle leaves of a front surface, printed upright.

    `height` has rows from bottom to top. Each layer takes the outline at its middle, and a round
    nozzle cannot follow corners sharper than itself. Plastic is assumed to close every gap that
    half a line width cannot enter.
    """
    rows = np.arange(len(height))
    per = layer / step
    middle = np.clip(((rows // per + 0.5) * per).astype(int), 0, len(height) - 1)
    r = line / 2
    k = np.arange(-int(r / step), int(r / step) + 1) * step
    disc = np.sqrt(np.maximum(r**2 - k**2, 0)) - r

    def press(row):
        shape = {"footprint": np.ones(len(k), bool), "structure": disc}
        return grey_closing(grey_opening(row, **shape), **shape)

    done = {m: press(height[m]) for m in np.unique(middle)}
    return np.stack([done[m] for m in middle])


def code_of(f) -> np.ndarray:
    a, b, c = f.astype(np.int64).T
    return (a * 2**21 + b) * 2**21 + c


def load_eyes(path: Path, mm: float) -> list[Eye]:
    z = np.load(path)
    return [
        Eye(z[f"origin{i}"], z[f"axes{i}"], mm, z[f"outline{i}"], np.zeros((16, 3)), z[f"iris{i}"],
            float(z[f"iris_radius{i}"]), depth=float(z[f"depth{i}"]), height=float(z[f"height{i}"]),
            side=float(z[f"side{i}"]))
        for i in (0, 1)
    ]  # fmt: skip


def kind_of(name: str) -> str:
    """Versions of one kind share their triangles."""
    return "v5d" if name in QUIET else "v4c" if name == "v4c" else "v5"


def printability(models: dict, found: list[Eye], step: float = 0.04) -> dict:
    """How much of the relief in the eyes survives each nozzle, against V5D1 (or V5A)."""
    x, y = np.meshgrid(np.arange(-7, 7, step), np.arange(-3, 4.5, step))
    report = {}
    for eye in found:
        out = eye.outside(x.ravel(), y.ravel()).reshape(x.shape)
        dx, dy = x - eye.iris[0], y - eye.iris[1]
        r = np.hypot(dx, dy) / eye.iris_radius
        level = (out < -0.6) & (np.abs(dy) < 0.8)
        maps = {k: height_of(eye, *m)(x, y) for k, m in models.items()}
        for name, height in maps.items():
            if name == "v4c":
                continue
            first = "v5d1" if name in QUIET else "v5a"
            for nozzle, (line, layer) in {"design": (0, 0), **NOZZLES}.items():
                row = report.setdefault(name, {}).setdefault(nozzle, {})
                if nozzle != "design":
                    hang = np.maximum(np.diff(height[:: max(1, round(layer / step))], axis=0), 0)
                    near = out[:: max(1, round(layer / step))][1:] < 0.6
                    row.setdefault("widest_overhang_per_layer", []).append(
                        round(float(np.nanmax(np.where(near, hang, 0))), 2)
                    )
                if first not in maps or name == first:
                    continue
                d = height - maps[first]
                if nozzle != "design":
                    d = print_shape(height, step, line, layer)
                    d = d - print_shape(maps[first], step, line, layer)
                ring = d[level & (r > 0.65) & (r < 1.05)]
                row.setdefault("iris_depth", []).append(round(float(-np.percentile(ring, 10)), 3))
                pupil = d[(out < -0.6) & (r < 0.08)]
                row.setdefault("pupil_depth", []).append(round(float(-np.median(pupil)), 3))
    return report


def around_eyes(p, found, reach: float) -> np.ndarray:
    zone = np.zeros(len(p), bool)
    for eye in found:
        q = eye.local(p)
        i = np.flatnonzero((np.abs(q) < [10, 7, 8]).all(1))
        zone[i] |= eye.outside(q[i, 0], q[i, 1]) < reach
    return zone


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--v5", type=Path, required=True, nargs="+", help="v5*.npz files")
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    expected = (args.baseline.parent / "SHA256SUMS").read_text().split()[0]
    if hashlib.sha256(args.baseline.read_bytes()).hexdigest() != expected:
        raise SystemExit("The frozen baseline has changed")
    base = dict(np.load(args.baseline))
    p0, f0, mm, marks = base["p"], base["f"], float(base["mm"]), base["landmarks"]
    weights = base["weights"].astype(float)
    label = weights.argmax(1)
    found = load_eyes(args.v5[-1].parent / "eyes.npz", mm)  # the newest measurement
    allowed = lower_cheeks(p0, weights, marks, mm) > 0
    tip = np.minimum(*(np.linalg.norm(p0 - marks[k], axis=1) for k in (1, 4))) * mm < 4.0
    models, report, scripts = {"v4c": (p0, f0)}, {}, {}
    fields = {"v4c": (base["trust"], base["predicted"], base["artistic"], 0 * base["trust"], label)}
    moved = {"v4c": np.zeros(len(p0))}
    old = len(p0)
    for path in args.v5:
        name, z = path.stem, np.load(path)
        # V5D may move points inside the eyelid opening only, but adds points just beside it.
        own, quiet = load_eyes(path.parent / "eyes.npz", mm), path.stem in QUIET
        eye_zone = around_eyes(p0, own, 0.0 if quiet else REACH)
        split_zone = around_eyes(p0, own, 1.5 if quiet else REACH)
        models[name] = p, f = z["p"], z["f"]
        columns = [base["trust"], base["predicted"], base["artistic"], z["repaired"]]
        columns = [np.r_[c, np.zeros(len(p) - old)] for c in columns]
        kind = np.r_[label, np.zeros(len(p) - old, int)]
        away = np.r_[np.linalg.norm(p[:old] - p0, axis=1) * mm, np.zeros(len(p) - old)]
        # New vertices lie on edges, so their parents tell how the baseline looked there.
        flat = np.concatenate([p0, np.zeros((len(p) - old, 3))])
        for k, (a, b) in enumerate(z["parents"], old):
            flat[k] = (flat[a] + flat[b]) / 2
            for c in columns:
                c[k] = (c[a] + c[b]) / 2
            kind[k] = kind[a]
        away[old:] = np.linalg.norm(p[old:] - flat[old:], axis=1) * mm
        moved[name] = away
        fields[name] = (*columns[:2], np.maximum(columns[2], z["sculpted"]), columns[3], kind)
        changed = away[:old] > 0
        gone = ~np.isin(code_of(f0), code_of(f))
        report[name] = {
            "baseline_vertices_moved_outside_approved": int((changed & ~(allowed | tip | eye_zone)).sum()),
            "baseline_triangles_split_outside_eyes": int((~split_zone[f0[gone]].any(1)).sum()),
            "moved_mm": {
                place: [round(float(v), 3) for v in (*np.percentile(away[:old][m], [50, 95]), away[:old][m].max())]
                for place, m in (("lower cheeks", allowed), ("nose tip", tip), ("eyes", eye_zone))
            },
            "moved_vertices_per_region": {
                r: int((changed & (label == i)).sum()) for i, r in enumerate(REGIONS)
            },
        }  # fmt: skip
    cut = marks[152, 1] - 0.02
    interior = lower_cheeks(p0, weights, marks, mm) > 0.98
    side = (p0 - marks[4]) @ (marks[454] - marks[234]) < 0
    near_tip = tip & (
        np.minimum(*(np.linalg.norm(p0 - marks[k], axis=1) for k in (1, 4))) * mm < 2.5
    )
    for name, (p, f) in models.items():
        row = report.setdefault(name, {})
        # Measured on vertex positions, so shading cannot flatter the result.
        q = p[:old]
        row["cheek_one"], row["cheek_two"] = (
            spots(q, f0, interior & s, mm)[1] for s in (side, ~side)
        )
        row["nose_tip"] = spots(q, f0, near_tip, mm, {1.5: 0.02, 2.5: 0.04})[1]
        edges = edges_of(f)
        pairs = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
        use = np.unique(pairs, axis=0, return_counts=True)[1]
        front = face_normals(p, f)[0]
        turned = 0
        for eye in found:
            c = eye.local(p[f].mean(1))
            i = np.flatnonzero((np.abs(c) < [10, 7, 8]).all(1))
            i = i[eye.outside(c[i, 0], c[i, 1]) < REACH]
            turned += int((front[i] @ eye.axes[2] <= 0).sum())
        gap = outline_gap(p, f, p0, f0, cut) if name != "v4c" else (0, 0)
        row |= {
            "head_outline_change_mm": [round(v * mm, 4) for v in gap],
            "euler_number": len(p) - len(edges) + len(f),
            "edges_with_more_than_two_faces": int((use > 2).sum()), "open_edges": int((use == 1).sum()),
            "triangles_facing_backwards_at_the_eyes": turned,
        }  # fmt: skip
        if name != "v4c":
            row["key_points_moved_mm"] = {
                k: round(float(max(moved[name][:old][np.linalg.norm(p0 - marks[v], axis=1).argmin()]
                                   for v in points)), 3)
                for k, points in KEY_POINTS.items()
            }  # fmt: skip
        trust, ai, art, fixed, kind = fields[name]
        key = kind_of(name)
        script = model_script(NAMES[name], key, p, moved[name], trust, kind)
        entry = json.loads(script[len("MODELS.push(") : -1])
        values = np.zeros((len(p), 4), np.uint8)
        values[:, 0], values[:, 1] = (
            np.clip(moved[name] / HEAT, 0, 1) * 255,
            np.clip(trust, 0, 1) * 255,
        )
        values[:, 2] = kind
        extra = np.zeros((len(p), 4), np.uint8)
        for k, v in enumerate((ai, art, fixed)):
            extra[:, k] = np.clip(v, 0, 1) * 255
        n = np.zeros((len(p), 4), np.int8)
        n[:, :3] = np.round(vertex_normals(p, f) * 127)
        scripts[name] = (
            f"MODELS.push({json.dumps(entry | {'a': text(values), 'b': text(extra), 'n': text(n)})})"
        )
    report["printing"] = printability(models, found)
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=1) + "\n")
    print("RESULT", json.dumps(report))
    write_page(args, base, found, report, models, scripts)


def write_page(args, base, found, report, models, scripts) -> None:
    marks = base["landmarks"]
    info = page_info(
        {"p": base["p"], "weights": base["weights"], "landmarks": marks}, notes(report)
    )
    across = marks[454] - marks[234]
    across = across / np.linalg.norm(across)
    corner = {s: marks[k] for s, k in (("左", 172), ("右", 397))}
    if (marks[397] - marks[172]) @ across < 0:
        corner = {"左": corner["右"], "右": corner["左"]}
    eyes = sorted(found, key=lambda e: e.origin @ across)
    both = (eyes[0].origin + eyes[1].origin) / 2
    places = [("双眼", both, 0, 0, 5.5), ("眼睛（画面左）", eyes[0].origin, 0, 0, 12),
              ("眼睛（画面右）", eyes[1].origin, 0, 0, 12), ("眼睛侧看", both, 40, 0, 6),
              ("眼睛俯看", both, 0, 35, 5.5), ("鼻尖", marks[4], 0, 0, 14), ("鼻尖侧面", marks[4], 70, 0, 12)]  # fmt: skip
    for name, turn in (("左", -1), ("右", 1)):
        at = (
            corner[name] * 0.6
            + marks[205 if (marks[205] - marks[4]) @ across * turn > 0 else 425] * 0.4
        )
        places += [(f"脸颊下部（画面{name}）", at, 50 * turn, 0, 5),
                   (f"下颌仰视（画面{name}）", at, 45 * turn, -30, 4)]  # fmt: skip
    info |= {
        "closeups": [{"name": n, "at": np.asarray(at).tolist(), "az": a, "el": e, "zoom": z}
                     for n, at, a, e, z in places],
        "views": [["正面", 0, 5], ["左 30°", -30, 5], ["右 30°", 30, 5], ["左 60°", -60, 5],
                  ["右 60°", 60, 5], ["左侧面", -90, 5], ["右侧面", 90, 5], ["左低角度", -45, -25],
                  ["右低角度", 45, -25], ["背面", 180, 5], ["头顶", 0, 80], ["下巴下方", 0, -45]],
        "modes": [["中性灰", 0], ["侧光", 2], ["侧光+平面", 7], ["平面着色", 6], ["MatCap", 1],
                  ["位移热力图", 3], ["来源", 9]],
        "heat": HEAT, "heatNote": "这里显示的是相对 V4C 的移动；没有变色的地方完全没动。",
        "title": "V4C 与 V5 眼睛对比",
    }  # fmt: skip
    files = {"info.js": f"INFO={json.dumps(info)}"}
    for key, name in {kind_of(k): k for k in models}.items():
        files[f"faces_{key}.js"] = f"BUFFERS[{key!r}]={text(models[name][1].astype('<u4'))!r}"
    files |= {f"model_{k}.js": v for k, v in scripts.items()}
    for name, body in files.items():
        (args.output / name).write_text(body)
    tags = "".join(f'<script src="{name}"></script>' for name in files)
    page = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")
    page = page.replace("五个版本对比", info["title"], 1)
    (args.output / "compare.html").write_text(page.replace("<!--DATA-->", tags), encoding="utf-8")
    print("RESULT page:", args.output / "compare.html")


def notes(report: dict) -> str:
    def total(row):
        return sum(v["dents"] + v["bumps"] for v in row.values())

    def table(rows):
        return "<table>" + "".join(
            "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in row) + "</tr>"
            for k, row in enumerate(rows) for tag in ("th" if k == 0 else "td",)
        ) + "</table>"  # fmt: skip

    names = [k for k in NAMES if k in report]
    changes = [["", *(NAMES[k] for k in names)]]
    for title, key in (("一侧脸颊下部：坑和包", "cheek_one"), ("另一侧：坑和包", "cheek_two"),
                       ("鼻尖：坑和包", "nose_tip")):  # fmt: skip
        changes.append([title, *(total(report[k][key]) for k in names)])
    moves = [["移动（毫米，中位数 / 95% / 最大）", *(NAMES[k] for k in names[1:])]]
    for title, key in (("脸颊下部", "lower cheeks"), ("鼻尖", "nose tip"), ("眼睛", "eyes")):
        moves.append(
            [
                title,
                *(" / ".join(f"{v:.2f}" for v in report[k]["moved_mm"][key]) for k in names[1:]),
            ]
        )
    moves.append(["其他部位移动的顶点数",
                  *(report[k]["baseline_vertices_moved_outside_approved"] for k in names[1:])])  # fmt: skip
    ink = [["刻痕深度（毫米，两只眼）", "设计", "0.4 喷嘴", "0.2 喷嘴"]]
    for k, row in report["printing"].items():
        for title, key in (("虹膜", "iris_depth"), ("瞳孔", "pupil_depth")):
            if key in row["design"]:
                cells = (row[n][key] for n in ("design", "0.4", "0.2"))
                ink.append(
                    [f"{NAMES[k]} {title}", *(" / ".join(f"{v:.2f}" for v in c) for c in cells)]
                )
    return (
        "<p>拖动旋转，滚轮缩放，按住 Shift 拖动平移，所有版本同步。毫米数按打印高度 180 毫米计算。"
        "选“来源”：紫色是雕刻出来的眼睛，橙色是修补过的皮肤。</p>"
        + table(changes) + table(moves) + table(ink)
        + "<p>喷嘴一栏是理想情况的模拟，没有实际打印验证。</p>"
    )  # fmt: skip


if __name__ == "__main__":
    main()
