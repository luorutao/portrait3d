"""Local page that shows all models side by side with synchronised rotation and zoom.

Everything is written as files next to the page. It loads nothing from the network.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
from regions import EYES, REGIONS

sys.path.append(str(Path(__file__).parents[1] / "colmap"))
from evaluate import outward  # noqa: E402
from meshio_lite import positions, read_ply  # noqa: E402

NAMES = {"original": "原始版", "ai": "当前 AI 版", "v1-conservative": "V1 保守",
         "v2-balanced": "V2 平衡", "v3-sculpture": "V3 雕塑"}  # fmt: skip
PLACES = (
    "额头",
    "脸颊",
    "下巴",
    "下颌线",
    "眼睛",
    "鼻子",
    "嘴唇",
    "耳朵",
    "头发",
    "脖子",
    "肩膀",
    "衣服",
)
HEAT_MM = 1.0


def text(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode()


def model_script(name: str, faces: str, p, moved, trust, label) -> str:
    low, span = p.min(0), np.ptp(p, axis=0)
    values = np.zeros((len(p), 4), np.uint8)
    values[:, 0] = np.clip(moved / HEAT_MM, 0, 1) * 255
    values[:, 1] = np.clip(trust, 0, 1) * 255
    values[:, 2] = label
    entry = {
        "name": name, "f": faces, "lo": low.tolist(), "span": span.tolist(),
        "p": text(np.round((p - low) / span * 65535).astype("<u2")), "a": text(values),
    }  # fmt: skip
    return f"MODELS.push({json.dumps(entry)})"


def notes(report: dict) -> str:
    shown = [k for k in NAMES if k in report]
    head = "".join(f"<th>{NAMES[k]}</th>" for k in shown)
    rows = ""
    for region, place in zip(REGIONS, PLACES, strict=True):
        cells = "".join(f"<td>{report[k]['regions'][region]['roughness_um']}</td>" for k in shown)
        rows += f"<tr><td>{place}</td>{cells}</tr>"
    result = (
        "<p>拖动旋转，滚轮缩放，按住 Shift 拖动平移。所有版本同步。"
        "毫米数按统一打印高度 180 毫米计算，"
        "不是真人的尺寸。选“可信度”时，红色区域没有拍到，是补上的，不代表真实形状。</p>"
        f"<h3>表面起伏（打印微米，越小越平滑）</h3><table><tr><th>区域</th>{head}</tr>{rows}</table>"
    )
    changed = [k for k in shown if "outline_mm" in report[k]]
    rows = ""
    for region, place in zip(REGIONS, PLACES, strict=True):
        cells = ""
        for k in changed:
            a = report[k]["regions"][region]["moved_mm"]
            cells += f"<td>{a[0]:.2f} / {a[1]:.2f} / {a[2]:.2f}</td>"
        rows += f"<tr><td>{place}</td>{cells}</tr>"
    head = "".join(f"<th>{NAMES[k]}</th>" for k in changed)
    result += (
        "<h3>移动距离（打印毫米，中位数 / 95% / 最大）</h3>"
        f"<table><tr><th>区域</th>{head}</tr>{rows}"
        "<tr><td>头部轮廓（平均 / 95%）</td>"
        + "".join("<td>{:.2f} / {:.2f}</td>".format(*report[k]["outline_mm"]) for k in changed)
        + "</tr><tr><td>五官关键点（最大）</td>"
        + "".join(f"<td>{max(report[k]['landmarks_mm'].values()):.2f}</td>" for k in changed)
        + "</tr></table>"
    )
    return result


def page_info(start, text_below: str) -> dict:
    """Centre, front direction and close-up views, from the landmarks and regions."""
    marks, p = start["landmarks"], start["p"]
    label = start["weights"].argmax(1)
    height = float(np.ptp(p[:, 1]))
    eyes = np.nanmean(marks[EYES[0] + EYES[1]], 0)
    ahead = marks[1] - (marks[234] + marks[454]) / 2
    front = float(np.degrees(np.arctan2(ahead[0], ahead[2])))
    turn = np.radians(front)
    right = np.array([np.cos(turn), 0, -np.sin(turn)])
    hair, ear, shoulder = (REGIONS.index(k) for k in ("hair", "ears", "shoulders"))
    side = (p - marks[1]) @ right

    def middle(mask):
        return np.median(p[mask], 0)

    chin = marks[152]
    places = [
        ("皮肤", marks[425], 25, 0, 4), ("眼睛", eyes, 0, 0, 5), ("鼻子", marks[1], 30, 0, 6),
        ("嘴唇", (marks[13] + marks[14]) / 2, 0, 0, 7), ("刘海", middle((label == hair) & (p[:, 1] > eyes[1]) & (np.abs(side) < 0.05) & (p[:, 2] > marks[10][2] - 0.08)), 0, 10, 3),  # noqa: E501
        ("头发侧面", middle((label == hair) & (side > 0.08)), 80, 10, 2.5),
        ("耳朵（画面右侧）", middle((label == ear) & (side > 0)), 90, 0, 5), ("耳朵（画面左侧）", middle((label == ear) & (side < 0)), -90, 0, 5),  # noqa: E501
        ("脖子", chin - [0, 0.05, 0.05], 0, -10, 3.5),
        ("脖子侧面", chin - [0, 0.05, 0.08], 70, 0, 3.5),
        ("肩膀", middle((label == shoulder) & (side > 0)), 30, 20, 2.5),
    ]  # fmt: skip
    info = {
        "centre": ((p.max(0) + p.min(0)) / 2).tolist(), "height": height, "front": front,
        "heat": HEAT_MM, "notes": text_below,
        "closeups": [
            {"name": n, "at": np.asarray(at).tolist(), "az": a, "el": e, "zoom": z}
            for n, at, a, e, z in places
        ],
    }  # fmt: skip
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    start = np.load(args.start / "start.npz")
    fields = np.load(args.evaluation / "fields.npz")
    report = json.loads((args.evaluation / "evaluation.json").read_text())
    table, g = read_ply(args.original)
    q = positions(table)
    faces = {"old": outward(q, g), "new": start["f"]}
    shapes = {"original": (q, "old"), "ai": (fields["ai"], "old")}
    for name in list(NAMES)[2:]:
        shapes[name] = (np.load(args.variants / f"{name}.npy").astype(float), "new")
    info = page_info(start, notes(report))
    files = {"info.js": f"INFO={json.dumps(info)}"}
    for key, f in faces.items():
        files[f"faces_{key}.js"] = f"BUFFERS[{key!r}]={text(f.astype('<u4'))!r}"
    for name, (x, key) in shapes.items():
        moved = 0 * fields["original_moved"] if name == "original" else fields[f"{name}_moved"]
        files[f"model_{name}.js"] = model_script(
            NAMES[name], key, x, moved, fields[f"{name}_trust"], fields[f"{name}_label"]
        )
    for name, body in files.items():
        (args.output / name).write_text(body)
    tags = "".join(f'<script src="{name}"></script>' for name in files)
    page = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")
    (args.output / "compare.html").write_text(page.replace("<!--DATA-->", tags), encoding="utf-8")
    print("RESULT page:", args.output / "compare.html")


if __name__ == "__main__":
    main()
