"""Project 2D person parts and face landmarks from many views onto a mesh.

Each vertex collects votes from the views that really see it (triangle z-buffer), weighted by how
squarely they see it. Weights are continuous and sum to one, so later steps blend smoothly.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from geometry import View, edges_of, link_matrix, spread, vertex_normals

REGIONS = (
    "forehead", "cheeks", "chin", "jawline", "eyes", "nose", "lips", "ears", "hair", "neck",
    "shoulders", "clothing",
)  # fmt: skip
FACE = REGIONS[:7]
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]  # fmt: skip  # noqa: E501
JAW = OVAL[OVAL.index(361) : OVAL.index(132) + 1]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
EYES = (
    [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
)
NOSE = [168, 193, 417, 48, 115, 64, 98, 97, 2, 326, 327, 294, 344, 278, 1, 4, 19]
CHIN = [18, 83, 182, 106, 204, 211, 32, 176, 148, 152, 377, 400, 262, 431, 424, 335, 406, 313]
BROWS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
# Points used to check that identity-critical positions stay in place.
KEY_POINTS = {
    "eye corners": [33, 133, 362, 263],
    "eyelids": [159, 145, 386, 374],
    "nose tip and bridge": [1, 4, 168],
    "nostrils": [48, 278, 2],
    "mouth": [61, 291, 0, 17, 13],
    "chin and jaw": [152, 172, 397, 136, 365],
    "brows": [105, 334, 107, 336],
}


def face_layers(marks: np.ndarray, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Soft images of facial regions in one view, from its landmarks."""
    width = np.linalg.norm(marks[454] - marks[234])
    height = np.linalg.norm(marks[10] - marks[152])
    soft = 0.02 * height

    def fill(points, grow: float = 0.0) -> np.ndarray:
        image = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(image, cv2.convexHull(points.astype(np.float32)).astype(np.int32), 1)
        if grow:
            size = 2 * round(grow * height) + 1
            image = cv2.dilate(image, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        return cv2.GaussianBlur(image.astype(np.float32), (0, 0), soft)

    eyes = np.maximum(*(fill(marks[e], 0.035) for e in EYES))
    jaw = np.zeros(shape, np.uint8)
    line = marks[JAW].astype(np.int32)[:, None]
    cv2.polylines(jaw, [line], False, 1, max(1, round(0.07 * height)))
    top = marks[[10, 338, 297, 332, 284, 251, 21, 54, 103, 67, 109]]
    return {
        "eyes": eyes,
        "nose": fill(marks[NOSE], 0.012),
        "lips": fill(marks[LIPS], 0.012),
        "forehead": fill(np.concatenate([top, marks[BROWS]])),
        "chin": fill(marks[CHIN]),
        "jawline": cv2.GaussianBlur(jaw.astype(np.float32), (0, 0), soft),
        "face": fill(marks[OVAL]) if width > 0 else np.zeros(shape, np.float32),
    }


def sample(image: np.ndarray, pixel: np.ndarray) -> np.ndarray:
    u = np.clip(pixel[:, 0].astype(int), 0, image.shape[1] - 1)
    v = np.clip(pixel[:, 1].astype(int), 0, image.shape[0] - 1)
    return image[v, u]


def crossing(centres: np.ndarray, rays: np.ndarray, rounds: int = 30) -> tuple[np.ndarray, float]:
    """Point closest to most of the viewing rays, and its median distance to them."""
    rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    across = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    weight = np.ones(len(rays))
    for _ in range(rounds):
        A = np.einsum("i,ijk->jk", weight, across)
        point = np.linalg.lstsq(A, np.einsum("i,ijk,ik->j", weight, across, centres), rcond=None)[0]
        miss = np.linalg.norm(np.einsum("ijk,ik->ij", across, point - centres), axis=1)
        weight = 1 / np.maximum(miss, 1e-4)  # least absolute distance, so outliers hardly count
    return point, float(np.median(miss))


def vote(p, f, sets: list[tuple], smooth_rounds: int = 6) -> dict:
    """Region weights, 3D landmarks with their spread, and per-vertex evidence.

    Each set is (cameras, folder) or (cameras, folder, weight, faces). Runs that are aligned less
    exactly than the head run get a low weight and must not place facial landmarks.
    """
    n = vertex_normals(p, f)
    count = len(p)
    parts, layers = np.zeros((count, 6)), {k: np.zeros(count) for k in (
        "eyes", "nose", "lips", "forehead", "chin", "jawline", "face")}  # fmt: skip
    seen_total, seen_face, views = np.zeros(count), np.zeros(count), np.zeros(count, np.int32)
    hits: list[list[tuple[np.ndarray, float]]] = [[] for _ in range(478)]
    looks: list[list[np.ndarray]] = [[] for _ in range(478)]
    for cameras, folder, share, faces in ((*s, 1.0, True)[:4] for s in sets):
        for camera in cameras:
            data = np.load(folder / f"{camera['name']}.npz")
            view = View(camera)
            raster = view.raster(p, f)
            pixel, facing, seen = view.visible(p, n, f, raster=raster)
            i = np.flatnonzero(seen)
            weight = share * facing[i] ** 2
            step = int(data["step"])
            scores = data["parts"].astype(np.float32) / 255
            small = pixel[i] / step
            parts[i] += weight[:, None] * np.stack([sample(s, small) for s in scores], 1)
            seen_total[i] += weight
            views[i] += 1
            marks = data["landmarks"]
            if not faces or not len(marks) or abs(float(data["turn"])) > 50:
                continue
            frontal = np.cos(np.radians(float(data["turn"]))) ** 2
            for name, image in face_layers(marks, (view.height, view.width)).items():
                layers[name][i] += weight * frontal * sample(image, pixel[i])
            seen_face[i] += weight * frontal
            inside = (marks > 1).all(1) & (marks < [view.width - 2, view.height - 2]).all(1)
            depth, owner = raster
            u, v = marks[:, 0].astype(int), marks[:, 1].astype(int)
            # Landmarks on an outline can fall just beside it, so take the nearest surface close by.
            reach = np.linalg.norm(marks[10] - marks[152]) * np.where(
                np.isin(range(478), OVAL), 0.03, 0.008
            )
            for k in np.flatnonzero(inside):
                ray = np.linalg.solve(view.K, [*marks[k], 1.0]) @ view.R
                looks[k].append(np.concatenate([view.centre, ray]))
                r = max(1, int(reach[k]))
                y0, x0 = max(0, v[k] - r), max(0, u[k] - r)
                patch = depth[y0 : v[k] + r + 1, x0 : u[k] + r + 1]
                y, x = np.unravel_index(np.argmin(patch), patch.shape)
                y, x = y + y0, x + x0
                if depth[v[k], u[k]] < patch.min() * 1.02:
                    y, x = v[k], u[k]
                face = owner[y, x]
                if face < 0:
                    continue
                corner = f[face, 0]
                if facing[corner] < (0.1 if k in OVAL else 0.35):  # far side is only guessed
                    continue
                ray = np.linalg.solve(view.K, [x + 0.5, y + 0.5, 1.0])
                point = (ray * depth[y, x] - view.t) @ view.R
                hits[k].append((point, facing[corner] ** 2))
    parts /= seen_total[:, None] + 1e-9
    for name in layers:
        layers[name] /= seen_face + 1e-9

    landmarks, scatter = np.full((478, 3), np.nan), np.full(478, np.nan)
    for k, found in enumerate(hits):
        if len(found) >= 5:
            points = np.array([q for q, _ in found])
            landmarks[k] = np.median(points, 0)
            scatter[k] = np.median(np.linalg.norm(points - landmarks[k], axis=1))
    # Next to an outline (chin tip, brows under hair) many rays pass the edge and hit whatever is
    # behind it, so the surface points disagree. The rays themselves still cross at the landmark.
    for k in np.flatnonzero(~(scatter < 0.008)):
        if len(looks[k]) >= 5:
            table = np.array(looks[k])
            point, miss = crossing(table[:, :3], table[:, 3:])
            if not miss > scatter[k]:
                landmarks[k], scatter[k] = point, miss
    weights = combine(p, parts, layers, seen_total, landmarks)
    link = link_matrix(count, edges_of(f))
    table = np.stack([weights[k] for k in REGIONS], 1)
    unknown = seen_total < 0.005
    table[unknown] = 0
    # Surface that no view shows takes the regions around it.
    known = (~unknown).astype(float)
    for _ in range(400):
        if known.min() > 0:
            break
        grown = link @ known
        table = np.where(known[:, None] > 0, table, (link @ table) / (grown[:, None] + 1e-12))
        known = np.maximum(known, grown > 0)
    table = spread(table, link, smooth_rounds)
    table /= table.sum(1, keepdims=True) + 1e-12
    return {
        "weights": table.astype(np.float32),
        "landmarks": landmarks,
        "scatter": scatter,
        "views": views,
        "evidence": seen_total.astype(np.float32),
    }


def combine(p, parts, layers, evidence, marks) -> dict[str, np.ndarray]:
    """Turn part scores and facial layers into twelve weights that sum to one."""
    background, hair, body, face, clothes, other = parts.T
    skin = face + body
    total = hair + skin + clothes + other + 1e-9
    hair, skin, clothes = hair / total, skin / total, (clothes + other) / total
    chin, brow = marks[152], np.nanmean(marks[BROWS], 0)
    left, right = marks[234], marks[454]  # in front of each ear
    side = np.sign((p - (left + right) / 2) @ (right - left))
    outer = np.where(side[:, None] > 0, right, left)
    behind = outer[:, 2] - p[:, 2]
    size = abs(brow[1] - chin[1])

    def ramp(x, low, high):
        t = np.clip((x - low) / (high - low), 0, 1)
        return t * t * (3 - 2 * t)

    ear = skin * ramp(behind, 0.0, 0.06 * size)
    ear *= 1 - ramp(behind, 0.28 * size, 0.4 * size)
    ear *= ramp(p[:, 1], chin[1] + 0.5 * size, chin[1] + 0.62 * size)
    ear *= 1 - ramp(p[:, 1], brow[1] + 0.1 * size, brow[1] + 0.25 * size)
    in_face = np.clip(np.maximum(layers["face"], layers["jawline"]), 0, 1) * (1 - ear)
    below = 1 - ramp(p[:, 1], chin[1] - 0.05 * size, chin[1] + 0.35 * size)
    # Skin behind the ears is neck, not cheek.
    back = ramp(behind, 0.05 * size, 0.2 * size)
    neck = (skin - ear) * np.maximum(below, back) * (1 - in_face)
    rest = np.clip(skin - ear - neck, 0, 1)
    result = {"ears": ear, "neck": neck, "hair": hair}
    left_over = rest.copy()
    for name in ("eyes", "lips", "nose", "forehead", "jawline", "chin"):
        share = np.clip(layers[name], 0, 1) * left_over
        result[name] = share
        left_over = left_over - share
    result["cheeks"] = left_over
    # Shoulders are the clothed parts far from the middle; the hood and front are clothing.
    middle = (left[0] + right[0]) / 2
    outward = ramp(np.abs(p[:, 0] - middle), 0.45 * size, 0.65 * size)
    result["shoulders"], result["clothing"] = clothes * outward, clothes * (1 - outward)
    return result


def load_cameras(path: Path) -> list[dict]:
    return json.loads(path.read_text())
