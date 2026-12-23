"""Small mesh helpers that need only numpy and OpenCV, shared by the pilot backends."""

from __future__ import annotations

import struct
from pathlib import Path

import cv2
import numpy as np

PLY_TYPES = {
    "float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4", "float32": "<f4",
    "uint8": "u1", "int32": "<i4",
}  # fmt: skip


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    data = path.read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode().splitlines()
    if "format binary_little_endian 1.0" not in header:
        raise SystemExit("Unexpected PLY format")
    counts, fields, current = {}, [], ""
    for line in header:
        words = line.split()
        if words[0] == "element":
            current = words[1]
            counts[current] = int(words[2])
        elif words[:2] == ["property", "list"] and current == "face":
            count_size = {"uchar": 1, "uint8": 1, "int": 4, "int32": 4, "uint": 4}[words[2]]
        elif words[0] == "property" and current == "vertex":
            fields.append((words[2], PLY_TYPES[words[1]]))
    vertices = np.frombuffer(data, np.dtype(fields), counts["vertex"], end)
    if not counts.get("face"):
        return vertices, None
    # Poisson trimming cuts triangles into polygons, so split those into triangle fans.
    triangles, position = [], end + vertices.nbytes
    for _ in range(counts["face"]):
        count = int.from_bytes(data[position : position + count_size], "little")
        corners = struct.unpack_from(f"<{count}i", data, position + count_size)
        position += count_size + 4 * count
        triangles += [(corners[0], *corners[k : k + 2]) for k in range(1, len(corners) - 1)]
    return vertices, np.array(triangles, np.int32)


def write_ply(path: Path, vertices: np.ndarray, faces: np.ndarray | None = None) -> None:
    names = {"<f4": "float", "|u1": "uchar", "<f8": "double"}
    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {len(vertices)}"]
    lines += [f"property {names[vertices.dtype[n].str]} {n}" for n in vertices.dtype.names]
    body = vertices.tobytes()
    if faces is not None:
        lines += [f"element face {len(faces)}", "property list uchar int vertex_indices"]
        table = np.empty(len(faces), np.dtype([("n", "u1"), ("v", "<i4", 3)]))
        table["n"], table["v"] = 3, faces
        body += table.tobytes()
    path.write_bytes("\n".join([*lines, "end_header", ""]).encode() + body)


def write_stl(path: Path, points: np.ndarray, faces: np.ndarray) -> None:
    """Binary STL in millimetres, turned from y up to z up for slicers."""
    corner = (points @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]))[faces]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    table = np.zeros(len(faces), [("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    table["n"], table["v"] = normal, corner
    path.write_bytes(bytes(80) + struct.pack("<I", len(faces)) + table.tobytes())


PAGE = """<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><title>模型预览</title>
<style>body{font:16px system-ui;margin:1.5rem;color:#222;background:#fff}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1rem}
img{width:100%}figure{margin:0}</style>
<p>私人内容，请勿分享。白色为没有数据的区域，黑色为表面的背面。0° 是视频开头的方向。</p><main>"""


def positions(vertices: np.ndarray) -> np.ndarray:
    return np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1).astype(float)


def large_pieces(count: int, faces: np.ndarray, share: float) -> np.ndarray:
    """Mask of faces in connected pieces that hold at least `share` of all faces."""
    label = np.arange(count)
    while True:
        low = label[faces].min(axis=1)
        new = label.copy()
        for column in range(3):
            np.minimum.at(new, faces[:, column], low)
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    piece = label[faces[:, 0]]
    return np.bincount(piece)[piece] >= share * len(faces)


def draw(points, faces, azimuth: float, elevation: float, size: int = 900, dark=None):
    """Matte gray orthographic view. `points` are x right, y up, z towards azimuth zero.

    Faces in the optional mask `dark` are drawn black, to find where they are visible.
    """
    a, e = np.radians([azimuth, elevation])
    out = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    right = np.array([np.cos(a), 0, -np.sin(a)])
    up = np.cross(out, right)
    centre = (points.max(0) + points.min(0)) / 2
    scale = 0.92 * size / np.linalg.norm(np.ptp(points, axis=0)) * 1.2
    p = points - centre
    screen = np.stack([size / 2 + scale * p @ right, size / 2 - scale * p @ up], 1)
    corner = p[faces]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    light = out + 0.6 * up - 0.5 * right
    light /= np.linalg.norm(light)
    shade = np.where(normal @ out > 0, 45 + 190 * np.clip(normal @ light, 0, 1), 25)
    if dark is not None:
        shade = np.where(dark, 0, shade)
    image = np.full((size, size), 255, np.uint8)
    polygon = np.round(screen[faces] * 16).astype(np.int32)
    for i in np.argsort((corner @ out).mean(1)):
        cv2.fillConvexPoly(image, polygon[i], int(shade[i]), shift=4)
    return image


def write_preview(folder: Path, points: np.ndarray, faces: np.ndarray, title: str) -> None:
    """Gray views from ten directions and a local page showing them."""
    page = PAGE.replace("<p>", f"<h1>{title}</h1><p>", 1)
    for azimuth, elevation in (
        (0, 5), (30, 5), (330, 5), (0, -20), (0, 30), (90, 5), (270, 5), (135, 5),
        (180, 5), (225, 5),
    ):  # fmt: skip
        name = f"gray_{azimuth:03d}_{elevation:+03d}.png"
        cv2.imwrite(str(folder / name), draw(points, faces, azimuth, elevation, 1200))
        page += f"<figure><img src='{name}' alt=''>"
        page += f"<figcaption>水平 {azimuth}°，俯仰 {elevation}°</figcaption></figure>"
    (folder / "preview.html").write_text(page + "</main></html>", encoding="utf-8")


def add_closeups(folder: Path, points: np.ndarray, faces: np.ndarray, face: np.ndarray) -> None:
    """Add large views of the vertices selected by `face` to an existing preview page."""
    used, index = np.unique(faces[face[faces].all(1)], return_inverse=True)
    page = (folder / "preview.html").read_text(encoding="utf-8")
    for azimuth in (0, 35, 325):
        name = f"face_{azimuth:03d}.png"
        view = draw(points[used], index.reshape(-1, 3), azimuth, 5, 1600)
        cv2.imwrite(str(folder / name), view)
        note = f"脸部放大，水平 {azimuth}°"
        figure = f"<figure><img src='{name}' alt=''><figcaption>{note}</figcaption></figure>"
        page = page.replace("</main>", figure + "</main>")
    (folder / "preview.html").write_text(page, encoding="utf-8")
