"""Clean solid from a messy closed mesh: no thin flaps, spikes, tunnels or slits.

Moving vertices cannot remove a flap or a tunnel. Here the mesh becomes a signed distance on a
grid. Opening with a ball removes what is thinner than the ball, closing fills what is narrower.
Everywhere else the input surface is kept exactly, because its vertices are put back on it.
"""

from __future__ import annotations

import gpu
import numpy as np
from geometry import to_surface
from numba import njit, prange
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter, label
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes


@njit(cache=True, parallel=True)
def _crossings(p, f, shape, count):
    """Parity along the last axis. Shared edges are counted once by a half-open rule."""
    odd = np.zeros(shape, np.uint8)
    for part in prange(count):  # each part owns its own rows, so threads never collide
        for i in range(len(f)):
            a, b, c = p[f[i, 0]], p[f[i, 1]], p[f[i, 2]]
            x0 = max(int(np.ceil(min(a[0], b[0], c[0]))), 0)
            x1 = min(int(np.floor(max(a[0], b[0], c[0]))), shape[0] - 1)
            y0 = max(int(np.ceil(min(a[1], b[1], c[1]))), 0)
            y1 = min(int(np.floor(max(a[1], b[1], c[1]))), shape[1] - 1)
            for x in range(x0, x1 + 1):
                if x % count != part:
                    continue
                for y in range(y0, y1 + 1):
                    w = np.zeros(3)
                    inside = True
                    sign = 0
                    for k in range(3):
                        s = p[f[i, (k + 1) % 3]]
                        e = p[f[i, (k + 2) % 3]]
                        w[k] = (e[0] - s[0]) * (y - s[1]) - (e[1] - s[1]) * (x - s[0])
                        if w[k] == 0:
                            inside = False
                            break
                        now = 1 if w[k] > 0 else -1
                        if sign == 0:
                            sign = now
                        elif sign != now:
                            inside = False
                            break
                    if not inside:
                        continue
                    z = (w[0] * a[2] + w[1] * b[2] + w[2] * c[2]) / (w[0] + w[1] + w[2])
                    for k in range(max(int(np.ceil(z)), 0), shape[2]):
                        odd[x, y, k] ^= 1
    return odd


def occupancy(p, f, low, step: float, shape) -> np.ndarray:
    """Inside test by majority of three ray directions, so one bad ray does no harm."""
    votes = np.zeros(shape, np.uint8)
    # A tiny irrational shift keeps grid lines off vertices and edges.
    q = (p - low) / step + np.array([1.13e-5, 2.37e-5, 3.71e-5])
    for axis in range(3):
        order = [(axis + 1) % 3, (axis + 2) % 3, axis]
        odd = _crossings(q[:, order], f, tuple(shape[k] for k in order), 12)
        votes += odd.transpose(np.argsort(order))
    return votes >= 2


def distance_to(solid: np.ndarray) -> np.ndarray:
    """Distance of every cell to the nearest True cell, in cells."""
    return gpu.distance_to(solid) if gpu.READY else distance_transform_edt(~solid)


def signed_distance(p, f, low, step, shape, band: float = 3.0) -> np.ndarray:
    """Negative inside. Exact near the surface, grid distance elsewhere."""
    solid = binary_fill_holes(occupancy(p, f, low, step, shape))
    field = (distance_to(solid) - distance_to(~solid)).astype(np.float32)
    near = np.argwhere(np.abs(field) <= band)
    exact = to_surface(low + near * step, p, f)[0] / step
    at = tuple(near.T)
    field[at] = np.where(solid[at], -exact, exact)
    return field * step


def morph(field: np.ndarray, step: float, opening: float, closing: float) -> np.ndarray:
    """Signed distance after opening and then closing with balls of these radii."""
    if opening:
        inner = -field >= opening
        field = distance_to(inner) * step - opening
        inside = distance_to(field > 0) * step
        field = np.where(field > 0, field, -inside)
    if closing:
        outer = field > closing
        gap = distance_to(outer) * step
        field = np.where(gap > 0, closing - gap, field)
    return gaussian_filter(field.astype(np.float32), 0.7)


def largest(solid: np.ndarray) -> np.ndarray:
    parts, count = label(solid)
    if count > 1:
        size = np.bincount(parts.ravel())
        size[0] = 0
        solid = parts == size.argmax()
    return binary_fill_holes(solid)


def remodel(p, f, weights, radii: list[tuple[np.ndarray, float, float]], step: float):
    """New mesh and the distance by which it left the old surface.

    radii: (share per vertex, opening, closing). Shares add up to one.
    """
    margin = 8
    low = p.min(0) - margin * step
    shape = tuple(np.ceil(np.ptp(p, axis=0) / step).astype(int) + 2 * margin)
    field = signed_distance(p, f, low, step, shape)
    near = np.argwhere(np.abs(field) < 12 * step)
    _, index = cKDTree(p).query(low + near * step, workers=-1)
    result = np.zeros(len(near), np.float32)
    at = tuple(near.T)
    for share, opening, closing in radii:
        result += share[index] * morph(field, step, opening, closing)[at]
    change = np.abs(result - field[at]) / step
    blend = np.clip((change - 0.8) / 0.8, 0, 1)
    new = field.copy()
    new[at] = field[at] * (1 - blend) + result * blend
    solid = largest(new < 0)
    # Dropped pieces and filled hollows must not leave a zero crossing.
    new = np.where(solid, np.minimum(new, -0.02 * step), np.maximum(new, 0.02 * step))
    q, g, _, _ = marching_cubes(new, 0.0)
    q = q.astype(float) * step + low
    corner = q[g]
    volume = np.sum(corner[:, 0] * np.cross(corner[:, 1], corner[:, 2]))
    g = (g if volume > 0 else g[:, ::-1]).astype(np.int64)
    gap, where, _ = to_surface(q, p, f)
    q = np.where((gap < 0.6 * step)[:, None], where, q)
    return q, g, np.where(gap < 0.6 * step, 0, gap)
