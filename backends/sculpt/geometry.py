"""Mesh measurements: triangle visibility, point-to-triangle distance, normals and smoothing."""

from __future__ import annotations

import gpu
import numpy as np
from numba import njit, prange
from scipy import sparse
from scipy.spatial import cKDTree


def face_normals(p: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals and areas."""
    cross = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    length = np.linalg.norm(cross, axis=1)
    return cross / (length[:, None] + 1e-20), length / 2


def vertex_normals(p: np.ndarray, f: np.ndarray, faces=None) -> np.ndarray:
    normal, area = face_normals(p, f)
    if faces is not None:
        normal = faces
    total = np.stack(
        [np.bincount(f.ravel(), np.repeat(normal[:, k] * area, 3), len(p)) for k in range(3)], 1
    )
    return total / (np.linalg.norm(total, axis=1, keepdims=True) + 1e-20)


def edges_of(f: np.ndarray) -> np.ndarray:
    pairs = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1).astype(np.int64)
    code = np.unique(pairs[:, 0] * (f.max() + 1) + pairs[:, 1])
    return np.stack([code // (f.max() + 1), code % (f.max() + 1)], 1)


def refine(p, f, wanted, rounds: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split the edges that `wanted(a, b)` selects at their middle, without leaving T-junctions.

    Old vertices keep their number and position. Also returns the two parents of each vertex,
    which are the vertex itself for the old ones.
    """
    parents = np.stack([np.arange(len(p))] * 2, 1)
    for _ in range(rounds):
        edges = edges_of(f)
        cut = np.flatnonzero(wanted(p[edges[:, 0]], p[edges[:, 1]]))
        if not len(cut):
            break
        count = int(f.max()) + 1
        code = edges[:, 0] * count + edges[:, 1]
        number = np.full(len(edges), -1)
        number[cut] = len(p) + np.arange(len(cut))
        sides = np.stack([f, np.roll(f, -1, 1)], -1)
        m = number[np.searchsorted(code, sides.min(-1).astype(np.int64) * count + sides.max(-1))]
        split = (m >= 0).sum(1)
        pieces = [f[split == 0]]
        for turn in range(3):
            g, h = np.roll(f, -turn, 1), np.roll(m, -turn, 1)
            one = (split == 1) & (h[:, 0] >= 0)
            a, b, c = g[one].T
            k = h[one, 0]
            pieces += [np.stack([a, k, c], 1), np.stack([k, b, c], 1)]
            two = (split == 2) & (h[:, 2] < 0)
            a, b, c = g[two].T
            k, j = h[two, 0], h[two, 1]
            pieces += [np.stack(t, 1) for t in ((k, b, j), (a, k, j), (a, j, c))]
        a, b, c = f[split == 3].T
        i, j, k = m[split == 3].T
        pieces += [np.stack(t, 1) for t in ((a, i, k), (i, b, j), (k, j, c), (i, j, k))]
        f = np.concatenate(pieces)
        p = np.concatenate([p, p[edges[cut]].mean(1)])
        parents = np.concatenate([parents, edges[cut]])
    return p, f, parents


def link_matrix(count: int, edges: np.ndarray, weight=None) -> sparse.csr_matrix:
    """Row-normalised neighbour averaging. Weights are per undirected edge."""
    w = np.ones(len(edges)) if weight is None else weight
    a, b = edges.T
    m = sparse.csr_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (count, count))
    total = np.asarray(m.sum(1)).ravel()
    return sparse.diags(1 / np.maximum(total, 1e-12)) @ m


def spread(values: np.ndarray, link: sparse.csr_matrix, rounds: int) -> np.ndarray:
    """Average a per-vertex field over its neighbourhood."""
    if gpu.READY and rounds >= 10 and len(values) > 20000:
        return gpu.spread(np.asarray(values), link.tocsr(), rounds)
    for _ in range(rounds):
        values = 0.5 * values + 0.5 * (link @ values)
    return values


@njit(cache=True)
def _raster(x, y, z, faces, width, height):
    depth = np.full((height, width), np.inf, np.float32)
    owner = np.full((height, width), -1, np.int32)
    for i in range(len(faces)):
        a, b, c = faces[i]
        if z[a] <= 0 or z[b] <= 0 or z[c] <= 0:
            continue
        left = max(0, int(np.ceil(min(x[a], x[b], x[c]) - 0.5)))
        right = min(width - 1, int(np.floor(max(x[a], x[b], x[c]) - 0.5)))
        top = max(0, int(np.ceil(min(y[a], y[b], y[c]) - 0.5)))
        bottom = min(height - 1, int(np.floor(max(y[a], y[b], y[c]) - 0.5)))
        area = (x[b] - x[a]) * (y[c] - y[a]) - (x[c] - x[a]) * (y[b] - y[a])
        if left > right or top > bottom or abs(area) < 1e-12:
            continue
        for v in range(top, bottom + 1):
            for u in range(left, right + 1):
                px, py = u + 0.5, v + 0.5
                wa = ((x[b] - px) * (y[c] - py) - (x[c] - px) * (y[b] - py)) / area
                wb = ((x[c] - px) * (y[a] - py) - (x[a] - px) * (y[c] - py)) / area
                wc = 1 - wa - wb
                if wa < -1e-6 or wb < -1e-6 or wc < -1e-6:
                    continue
                d = 1 / (wa / z[a] + wb / z[b] + wc / z[c])  # perspective-correct depth
                if d < depth[v, u]:
                    depth[v, u], owner[v, u] = d, i
    return depth, owner


class View:
    """A pinhole camera in the upright frame, with pixel centres at half integers."""

    def __init__(self, camera: dict) -> None:
        self.name = camera["name"]
        self.K, self.R, self.t = (np.array(camera[k], float) for k in ("K", "R", "t"))
        self.width, self.height = camera["size"]
        self.centre = -self.R.T @ self.t

    def project(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        local = p @ self.R.T + self.t
        image = local @ self.K.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return image[:, :2] / image[:, 2:], local[:, 2]

    def raster(self, p: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Depth and visible triangle for each pixel."""
        pixel, depth = self.project(p)
        return _raster(pixel[:, 0], pixel[:, 1], depth, f, self.width, self.height)

    def visible(self, p, n, f, tolerance: float = 0.003, raster=None):
        """Vertices not hidden behind any triangle, with pixel position and facing cosine.

        The tolerance is relative to depth and grows for slanted surface, where one pixel
        spans a larger range of depth.
        """
        depth, _ = raster if raster is not None else self.raster(p, f)
        pixel, z = self.project(p)
        toward = self.centre - p
        facing = np.sum(toward * n, 1) / np.linalg.norm(toward, axis=1)
        inside = (z > 0) & (pixel >= 1).all(1)
        inside &= (pixel[:, 0] < self.width - 1) & (pixel[:, 1] < self.height - 1)
        seen = np.zeros(len(p), bool)
        i = np.flatnonzero(inside & (facing > 0.1))
        u, v = pixel[i].astype(int).T
        slack = z[i] * tolerance + 2 * z[i] / self.K[0, 0] / np.maximum(facing[i], 0.1)
        seen[i] = z[i] <= depth[v, u] + slack
        return pixel, facing, seen


@njit(cache=True, parallel=True)
def _nearest(q, p, f, candidates):
    count = len(q)
    best = np.full(count, np.inf)
    where = np.zeros((count, 3))
    owner = np.zeros(count, np.int64)
    for i in prange(count):
        x = q[i]
        for face in candidates[i]:
            a, b, c = p[f[face, 0]], p[f[face, 1]], p[f[face, 2]]
            # Closest point on a triangle (Ericson, Real-Time Collision Detection, 5.1.5).
            ab, ac, ap = b - a, c - a, x - a
            d1, d2 = np.sum(ab * ap), np.sum(ac * ap)
            bp = x - b
            d3, d4 = np.sum(ab * bp), np.sum(ac * bp)
            cp = x - c
            d5, d6 = np.sum(ab * cp), np.sum(ac * cp)
            va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
            if d1 <= 0 and d2 <= 0:
                s = a
            elif d3 >= 0 and d4 <= d3:
                s = b
            elif d6 >= 0 and d5 <= d6:
                s = c
            elif vc <= 0 and d1 >= 0 and d3 <= 0:
                s = a + ab * (d1 / (d1 - d3 + 1e-30))
            elif vb <= 0 and d2 >= 0 and d6 <= 0:
                s = a + ac * (d2 / (d2 - d6 + 1e-30))
            elif va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0:
                s = b + (c - b) * ((d4 - d3) / (d4 - d3 + d5 - d6 + 1e-30))
            else:
                total = va + vb + vc + 1e-30
                s = a + ab * (vb / total) + ac * (vc / total)
            d = np.sum((x - s) ** 2)
            if d < best[i]:
                best[i], owner[i] = d, face
                where[i] = s
    return np.sqrt(best), where, owner


def to_surface(q: np.ndarray, p: np.ndarray, f: np.ndarray, near: int = 12):
    """Distance, closest point and triangle, among the triangles with the nearest centres.

    Exact when triangles have similar size, as on these Poisson meshes.
    """
    _, index = cKDTree(p[f].mean(1)).query(q, k=range(1, near + 1), workers=-1)
    return _nearest(np.ascontiguousarray(q, float), np.ascontiguousarray(p, float), f, index)
