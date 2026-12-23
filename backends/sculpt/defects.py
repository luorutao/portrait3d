"""Find pits, bumps, spikes and grain on a mesh before anything is changed.

Every vertex is compared with a robust quadratic patch through its surroundings at three sizes.
A patch follows natural curvature, so what is left is relief of about that size. Plain skin has no
relief there. On eyes, nose, lips and ears relief is real unless the two halves of the photos
disagree about it.
"""

from __future__ import annotations

import gpu
import numpy as np
from geometry import edges_of, link_matrix, spread, to_surface, vertex_normals
from regions import REGIONS
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SIZES_MM = (1.5, 3.0, 6.0)
# Height in print millimetres above which relief counts as a defect, for the three sizes.
LIMITS = {
    "forehead": (0.05, 0.09, 0.25), "cheeks": (0.04, 0.08, 0.25), "chin": (0.06, 0.12, 0.40),
    "jawline": (0.05, 0.10, 0.30), "eyes": (0.20, 0.40, 9.0), "nose": (0.18, 0.35, 9.0),
    "lips": (0.18, 0.35, 9.0), "ears": (0.15, 0.35, 9.0), "hair": (0.18, 0.40, 1.00),
    "neck": (0.05, 0.10, 0.30), "shoulders": (0.10, 0.20, 0.60), "clothing": (0.10, 0.20, 0.60),
}  # fmt: skip
# On plain skin these heights tilt the surface by about 5 degrees, visible in grazing light.
DETAILED = ("eyes", "nose", "lips", "ears")


def patch_height(q, n, p, size: float, normals=None) -> np.ndarray:
    """Signed height of points `q` above a robust quadratic patch through nearby points of `p`.

    `n` belongs to `q`. `normals` belongs to `p` and may be left out if `p` is `q`.
    """
    normals = n if normals is None else normals
    cell = size / 3
    keys = np.floor(p / cell).astype(np.int64)
    _, inverse, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    sites = np.stack([np.bincount(inverse, p[:, k]) for k in range(3)], 1) / count[:, None]
    site_n = np.stack([np.bincount(inverse, normals[:, k]) for k in range(3)], 1)
    site_n /= np.linalg.norm(site_n, axis=1, keepdims=True) + 1e-20
    tree = cKDTree(sites)
    result = np.zeros(len(q))
    for start in range(0, len(q), 100000):
        x, m = q[start : start + 100000], n[start : start + 100000]
        gap, index = tree.query(x, k=48, workers=-1)
        side = np.where(np.abs(m[:, :1]) < 0.8, [[1.0, 0, 0]], [[0, 1.0, 0]])
        u = np.cross(m, side)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        rel = sites[index] - x[:, None]
        a, b, c = (np.einsum("ijk,ik->ij", rel, e) / size for e in (u, np.cross(m, u), m))
        basis = np.stack([np.ones_like(a), a, b, a * a, a * b, b * b], 2)
        base = np.exp(-(gap**2) / (2 * size**2)) * (np.einsum("ijk,ik->ij", site_n[index], m) > 0.2)
        if gpu.READY:
            result[start : start + 100000] = -gpu.quadric(a, b, c, base) * size
            continue
        weight = base
        for _ in range(3):
            left = np.einsum("ij,ijk,ijl->ikl", weight, basis, basis) + 1e-5 * np.eye(6)
            fit = np.linalg.solve(left, np.einsum("ij,ijk,ij->ik", weight, basis, c)[..., None])
            miss = np.abs(np.einsum("ijk,ik->ij", basis, fit[..., 0]) - c)
            spread_ = np.median(miss, 1, keepdims=True) * 1.5 + 1e-4
            weight = base / (1 + (miss / (2 * spread_)) ** 2)
        result[start : start + 100000] = -fit[:, 0, 0] * size
    return result


def curvatures(p, f) -> tuple[np.ndarray, np.ndarray]:
    """Mean and Gaussian curvature per vertex (cotangent and angle-defect formulas)."""
    corner = p[f]
    sides = np.stack([corner[:, 2] - corner[:, 1], corner[:, 0] - corner[:, 2],
                      corner[:, 1] - corner[:, 0]], 1)  # fmt: skip
    length = np.linalg.norm(sides, axis=2)
    area = np.linalg.norm(np.cross(sides[:, 0], sides[:, 1]), axis=1) / 2 + 1e-20
    cosine = np.stack(
        [-np.sum(sides[:, (k + 1) % 3] * sides[:, (k + 2) % 3], 1)
         / (length[:, (k + 1) % 3] * length[:, (k + 2) % 3] + 1e-20) for k in range(3)], 1
    )  # fmt: skip
    angle = np.arccos(np.clip(cosine, -1, 1))
    mass = np.bincount(f.ravel(), np.repeat(area / 3, 3), len(p)) + 1e-20
    gauss = (2 * np.pi - np.bincount(f.ravel(), angle.ravel(), len(p))) / mass
    cot = np.clip(1 / np.tan(np.clip(angle, 1e-3, np.pi - 1e-3)), -20, 20) / 2
    row, col = f[:, [1, 2, 0]].ravel(), f[:, [2, 0, 1]].ravel()
    m = sparse.csr_matrix((cot.ravel(), (row, col)), (len(p), len(p)))
    m = m + m.T
    lap = (m @ p - np.asarray(m.sum(1)) * p) / mass[:, None]
    return -np.sum(lap * vertex_normals(p, f), 1) / 2, gauss


def patches(mask: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, int]:
    """Number the connected patches of `mask`; -1 elsewhere."""
    label = np.full(len(mask), -1)
    where = np.flatnonzero(mask)
    if not len(where):
        return label, 0
    both = edges[mask[edges].all(1)]
    index = np.full(len(mask), -1)
    index[where] = np.arange(len(where))
    a, b = index[both].T
    graph = sparse.csr_matrix((np.ones(len(a)), (a, b)), (len(where), len(where)))
    count, part = connected_components(graph, directed=False)
    label[where] = part
    return label, count


def detect(p, f, weights, mm: float, halves=None, sizes=SIZES_MM) -> dict:
    """Score per vertex (1 is the limit), its sign (pit or bump), and counts per region.

    halves: two (vertices, faces) made from separate photos, to tell real detail from error.
    """
    n = vertex_normals(p, f)
    edges = edges_of(f)
    n = spread(n, link_matrix(len(p), edges), 6)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
    heights = np.stack([patch_height(p, n, p, s / mm) * mm for s in sizes], 1)
    limits = weights @ np.array([LIMITS[k] for k in REGIONS])
    ratio = heights / limits
    detailed = weights[:, [REGIONS.index(k) for k in DETAILED]].sum(1)
    if halves:
        agree = np.ones((len(p), len(sizes)), bool)
        for q, g in halves:
            gap, where, face = to_surface(p, q, g)
            m = vertex_normals(q, g)
            for k, s in enumerate(sizes):
                h = patch_height(where, m[g[face, 0]], q, s / mm, m) * mm
                agree[:, k] &= (gap * mm < 1.0) & (h * heights[:, k] > 0.25 * heights[:, k] ** 2)
        real = agree & (detailed[:, None] > 0.5)
        ratio = np.where(real, 0, ratio)
    worst = np.abs(ratio).argmax(1)
    score = ratio[np.arange(len(p)), worst]
    # A patch counts from half of its smallest size upwards; single noisy vertices do not.
    area = np.bincount(f.ravel(), np.repeat(np.linalg.norm(np.cross(
        p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1) / 6, 3), len(p)) * mm**2  # fmt: skip  # noqa: E501
    label = weights.argmax(1)
    table, mask = {}, np.zeros(len(p), bool)
    for kind, chosen in (("pits", score < -1), ("bumps", score > 1)):
        part, count = patches(chosen, edges)
        size = np.bincount(part[part >= 0], area[part >= 0], count)
        if not count:
            for region in REGIONS:
                table.setdefault(region, {})[kind] = 0
            continue
        good = size > 0.4
        keep = chosen & good[np.maximum(part, 0)]
        mask |= keep
        first = np.full(count, -1)
        first[part[keep]] = label[keep]
        for i, region in enumerate(REGIONS):
            table.setdefault(region, {})[kind] = int((first[good] == i).sum())
    for i, region in enumerate(REGIONS):
        own = label == i
        table[region]["defect_area_percent"] = round(
            float(100 * area[own & mask].sum() / max(area[own].sum(), 1e-9)), 2
        )
    return {"score": score, "mask": mask, "heights": heights, "table": table, "area": area}
