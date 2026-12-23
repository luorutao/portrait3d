"""Hair direction on the surface, measured from the photos.

In each view the structure tensor gives the direction in which the image changes least. Together
with the camera centre this line spans a plane, and the plane cuts the surface in the direction of
the strands. Directions have no sign, so they are added up as tensors t t^T.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from geometry import View, vertex_normals


def flow(gray: np.ndarray, fine: float = 1.2, wide: float = 4.0):
    """Direction of least change (x, y), and how clear it is (0..1)."""
    image = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), fine)
    gx, gy = cv2.Sobel(image, cv2.CV_32F, 1, 0), cv2.Sobel(image, cv2.CV_32F, 0, 1)
    xx, yy, xy = (cv2.GaussianBlur(m, (0, 0), wide) for m in (gx * gx, gy * gy, gx * gy))
    angle = 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
    clear = np.sqrt((xx - yy) ** 2 + 4 * xy**2) / (xx + yy + 1e-3)
    clear *= (xx + yy) / (xx + yy + 25.0)  # flat, dark patches have no direction
    return np.stack([np.cos(angle), np.sin(angle)], -1), clear


def surface_direction(view: View, p, n, pixel, line):
    """Direction in the tangent plane at `p` that is seen as the image direction `line`."""
    inverse = np.linalg.inv(view.K)
    ones = np.ones((len(pixel), 1))
    a = np.hstack([pixel, ones]) @ inverse.T @ view.R
    b = np.hstack([pixel + line, ones]) @ inverse.T @ view.R
    t = np.cross(np.cross(a, b), n)
    return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-20)


def measure(p, f, cameras: list[dict], images: Path, hair: np.ndarray) -> tuple:
    """Per-vertex strand direction and agreement between views (0..1)."""
    n = vertex_normals(p, f)
    total, weight, views = np.zeros((len(p), 3, 3)), np.zeros(len(p)), np.zeros(len(p), int)
    for camera in cameras:
        gray = cv2.imread(str(images / camera["name"]), 0)
        if gray is None:
            raise SystemExit("An image is missing")
        view = View(camera)
        if gray.shape != (view.height, view.width):
            raise SystemExit("Image and camera sizes differ")
        pixel, facing, seen = view.visible(p, n, f)
        i = np.flatnonzero(seen & hair & (facing > 0.4))
        direction, clear = flow(gray)
        u, v = pixel[i].astype(int).T
        t = surface_direction(view, p[i], n[i], pixel[i], direction[v, u])
        w = facing[i] * clear[v, u]
        total[i] += w[:, None, None] * t[:, :, None] * t[:, None, :]
        weight[i] += w
        views[i] += 1
    values, vectors = np.linalg.eigh(total / (weight[:, None, None] + 1e-9))
    # Two for a tangent plane: random directions average to (1/2, 1/2), one direction to (1, 0).
    agreement = np.clip(values[:, 2] - values[:, 1], 0, 1) * np.clip(views / 4, 0, 1)
    return vectors[:, :, 2], agreement
