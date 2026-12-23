"""Region-aware mesh denoising that always refers back to the starting surface.

`fair` finds one displacement d per vertex, along fixed directions, that minimises

    sum area * cutoff^4 * trust * d^2  +  sum area * flat * (curvature of the moved surface)^2

This is a low-pass filter with a chosen wavelength: shape longer than the wavelength stays, shape
shorter than it goes. There is no chain of small steps, so nothing can drift, and large shape does
not shrink. The wavelength may vary over the surface and, for hair, with direction.
"""

from __future__ import annotations

import gpu
import numpy as np
from geometry import edges_of, face_normals, link_matrix, spread, to_surface, vertex_normals
from numba import njit, prange
from scipy import sparse
from scipy.spatial import cKDTree


def relax(p: np.ndarray, f: np.ndarray, rounds: int = 8) -> np.ndarray:
    """Even out triangles by sliding vertices inside the surface, then return them onto it."""
    link = link_matrix(len(p), edges_of(f))
    q = p
    for k in range(rounds):
        n = vertex_normals(q, f)
        step = link @ q - q
        q = q + 0.5 * (step - np.sum(step * n, 1, keepdims=True) * n)
        if k % 4 == 3 or k == rounds - 1:
            q = to_surface(q, p, f)[1]
    return q


def curvature_operator(p, f, n, strand=None, across=None):
    """Matrix B and vertex areas so that B @ d is the change of mean curvature caused by d.

    Finite-element Laplacian. With `strand` (a direction per face) and `across` (0..1 per face),
    curvature across the strands counts less, so clumps survive while strands become smooth.
    """
    a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    normal, area = face_normals(p, f)
    area = np.maximum(area, 0.05 * np.median(area))
    grad = (
        np.stack([np.cross(normal, e) for e in (c - b, a - c, b - a)], 1)
        / (2 * area)[:, None, None]
    )
    if strand is None:
        stiff = np.einsum("fik,fjk->fij", grad, grad)
    else:
        t = strand - np.sum(strand * normal, 1, keepdims=True) * normal
        length = np.linalg.norm(t, axis=1, keepdims=True)
        t = t / (length + 1e-12)
        share = np.where(length[:, 0] > 1e-6, across, 1.0)[:, None, None]
        along = np.einsum("fik,fk->fi", grad, t)
        stiff = share * np.einsum("fik,fjk->fij", grad, grad)
        stiff += (1 - share) * along[:, :, None] * along[:, None, :]
    stiff *= area[:, None, None]
    count = len(p)
    row, col = np.repeat(f, 3, axis=1).ravel(), np.tile(f, (1, 3)).ravel()
    K = sparse.csr_matrix((stiff.ravel(), (row, col)), (count, count))
    mass = np.bincount(f.ravel(), np.repeat(area / 3, 3), count)
    mass = np.maximum(mass, 0.2 * np.median(mass))
    L = (sparse.diags(1 / mass) @ K).tocoo()
    B = sparse.csr_matrix((L.data * np.sum(n[L.row] * n[L.col], 1), (L.row, L.col)), (count, count))
    bend = np.sum((L.tocsr() @ p) * n, 1)
    return B, mass, bend


@njit(cache=True, parallel=True)
def _times(indptr, indices, data, x, out):
    for i in prange(len(out)):
        total = 0.0
        for k in range(indptr[i], indptr[i + 1]):
            total += data[k] * x[indices[k]]
        out[i] = total


def solve(A: sparse.csr_matrix, b: np.ndarray, x=None, tolerance=1e-3, limit=20000) -> np.ndarray:
    """Conjugate gradients with a diagonal preconditioner."""
    x = np.zeros(len(b)) if x is None else x.copy()
    if gpu.READY and len(b) > 5000:
        found = gpu.solve(A, b, x, tolerance / 100, 10 * limit)  # precision is cheap there
        if found is None:
            raise RuntimeError("Smoothing did not converge")
        return found
    inverse = 1 / A.diagonal()
    y = np.empty(len(b))
    _times(A.indptr, A.indices, A.data, x, y)
    r = b - y
    z = inverse * r
    d, rz = z.copy(), r @ z
    goal = tolerance**2 * (b @ (inverse * b))
    for _ in range(limit):
        if rz <= goal:
            return x
        _times(A.indptr, A.indices, A.data, d, y)
        step = rz / (d @ y)
        x += step * d
        r -= step * y
        z = inverse * r
        new = r @ z
        d = z + (new / rz) * d
        rz = new
    raise RuntimeError("Smoothing did not converge")


def fair(
    p,
    f,
    wavelength,
    limit,
    trust=None,
    keep=None,
    spike=None,
    strand=None,
    across=None,
    rounds=2,
    target=None,
    loosest=0.002,
) -> tuple[np.ndarray, np.ndarray]:
    """Denoised vertices and signed displacements.

    wavelength: per vertex; shorter shape than this is removed.
    limit: per vertex; the displacement can never exceed it.
    trust: per vertex, 0..1; surface without measurements follows its surroundings.
    loosest: hold that remains at zero trust. Large repairs need far less than the default.
    keep: curvature (1/length) above which a crease is taken as real and smoothed less.
    target: curvature (as in `curvature_operator`) that filled-in surface should have. Without it
        large repairs on a round surface come out too flat.
    spike: displacement above which a vertex counts as an outlier and loses its hold.
    """
    n = vertex_normals(p, f)
    link = link_matrix(len(p), edges_of(f))
    # Noisy normals would make the movement itself noisy.
    n = spread(n, link, 4 if spike is None else 12)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
    B, mass, bend = curvature_operator(p, f, n, strand, across)
    if target is not None:
        bend = bend - target
    hold = (2 * np.pi / np.asarray(wavelength, float)) ** 4 * np.ones(len(p))
    if trust is not None:
        hold = hold * np.clip(trust, loosest, 1)
    d = np.zeros(len(p))
    flat, data = np.ones(len(p)), np.ones(len(p))
    for k in range(rounds):
        W = sparse.diags(mass * flat)
        A = (B.T @ W @ B + sparse.diags(mass * hold * data)).tocsr()
        d = solve(A, -(B.T @ (mass * flat * bend)), d)
        if k == rounds - 1:
            break
        if keep is not None:
            left = spread(np.abs(bend + B @ d), link, 2)
            flat = 1 / (1 + (left / keep) ** 4)
        if spike is not None:
            # Let go of the whole foot of the spike, not just its tip.
            free = np.abs(d) > spike
            for _ in range(3):
                free = free | (link @ free.astype(float) > 0)
            data = np.minimum(data, np.where(free, 1e-3, 1.0))
    d = limit * np.tanh(d / limit)
    return p + d[:, None] * n, d


def surrounding_curvature(p, f, bad: np.ndarray, near: int = 150) -> np.ndarray:
    """Curvature of the reliable surface, carried smoothly across the vertices marked `bad`."""
    link = link_matrix(len(p), edges_of(f))
    n = spread(vertex_normals(p, f), link, 4)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
    bend = curvature_operator(p, f, n)[2]
    if not bad.any() or bad.all():
        return 0 * bend
    limit = np.percentile(np.abs(bend[~bad]), 95)
    bend = np.clip(bend, -limit, limit)
    calm = spread(np.where(bad, 0, bend), link, 20) / np.maximum(
        spread((~bad).astype(float), link, 20), 1e-9
    )
    known = np.flatnonzero(~bad)[::5]
    gap, index = cKDTree(p[known]).query(p[bad], k=min(near, len(known)), workers=-1)
    weight = 1 / (gap**2 + (0.3 * gap[:, :1]) ** 2 + 1e-12)
    result = np.where(bad, 0, calm)
    result[bad] = np.sum(calm[known][index] * weight, 1) / weight.sum(1)
    return spread(result, link, 10)


def refill(p, f, bad, wavelength, limit, target=None, passes: int = 3, **options):
    """Replace the surface at the vertices `bad`, joining the rest in position and slope.

    Several passes, because the solver assumes small changes and a deep dent is not small. The
    reliable surface is the original one in every pass, so nothing accumulates there.
    """
    link = link_matrix(len(p), edges_of(f))
    soft = spread(bad.astype(float), link, 3)
    # The rim of a dent is bent as well, so curvature is read a little further out.
    rim = spread(bad.astype(float), link, 8) > 0.01
    if target is None:  # least bending; on a clamped rim this continues a round surface
        field = np.zeros(len(p))
    elif isinstance(target, str):
        field = surrounding_curvature(p, f, rim)
    else:
        field = target
    trust = np.where(bad, 0.0, 1.0)
    q = p
    for _ in range(passes):
        base = np.where(bad[:, None], q, p)
        q, _ = fair(base, f, wavelength, limit, trust=trust, target=field * soft, loosest=1e-7,
                    **options)  # fmt: skip
    away = q - p
    length = np.linalg.norm(away, axis=1)
    return p + away * np.minimum(1, limit / np.maximum(length, 1e-20))[:, None]


# Alternatives, kept for the comparison in the experiments.


def taubin(p, f, rounds: int, shrink=0.5, grow=-0.53) -> np.ndarray:
    link = link_matrix(len(p), edges_of(f))
    for _ in range(rounds):
        for step in (shrink, grow):
            p = p + step * (link @ p - p)
    return p


@njit(cache=True, parallel=True)
def _bilateral(normal, area, centre, indptr, indices, width, angle):
    out = np.empty_like(normal)
    for i in prange(len(normal)):
        total = normal[i] * area[i]
        for k in range(indptr[i], indptr[i + 1]):
            j = indices[k]
            gap = np.sum((centre[i] - centre[j]) ** 2)
            turn = np.sum((normal[i] - normal[j]) ** 2)
            total = total + normal[j] * area[j] * np.exp(
                -gap / (2 * width**2) - turn / (2 * angle**2)
            )
        out[i] = total / (np.sqrt(np.sum(total**2)) + 1e-20)
    return out


def bilateral(p, f, width: float, angle: float, rounds: int, hold: float = 0.05) -> np.ndarray:
    """Bilateral filtering of face normals, then vertices that fit them (Zheng et al. 2011)."""
    normal, area = face_normals(p, f)
    corner = sparse.csr_matrix(
        (np.ones(f.size), (np.repeat(np.arange(len(f)), 3), f.ravel())), (len(f), len(p))
    )
    ring = (corner @ corner.T).tocsr()
    centre = p[f].mean(1)
    for _ in range(rounds):
        normal = _bilateral(normal, area, centre, ring.indptr, ring.indices, width, angle)
    q, degree = p.copy(), np.bincount(f.ravel(), minlength=len(p))[:, None]
    for _ in range(40):
        gap = np.sum((q[f].mean(1)[:, None] - q[f]) * normal[:, None], 2)[:, :, None]
        push = (gap * normal[:, None]).reshape(-1, 3)
        move = np.stack([np.bincount(f.ravel(), push[:, k], len(p)) for k in range(3)], 1)
        q = q + move / degree + hold * (p - q)
    return q


def moving_planes(p, f, width: float, rounds: int = 2) -> np.ndarray:
    """Robust moving least squares with quadratic patches."""
    q = p.copy()
    for _ in range(rounds):
        n = vertex_normals(q, f)
        gap, index = cKDTree(q).query(q, k=64, workers=-1, distance_upper_bound=2.5 * width)
        ok = np.isfinite(gap)
        index = np.where(ok, index, 0)
        help_axis = np.where(np.abs(n[:, :1]) < 0.8, [[1.0, 0, 0]], [[0, 1.0, 0]])
        u = np.cross(n, help_axis)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.cross(n, u)
        rel = q[index] - q[:, None]
        x, y, z = (np.einsum("ijk,ik->ij", rel, e) / width for e in (u, v, n))
        basis = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 2)
        weight = np.where(ok, np.exp(-(gap**2) / (2 * width**2)), 0)
        weight = weight * np.exp(-(np.minimum(z, 50) ** 2) / 2)
        left = np.einsum("ij,ijk,ijl->ikl", weight, basis, basis) + 1e-6 * np.eye(6)
        right = np.einsum("ij,ijk,ij->ik", weight, basis, z)
        q = q + (np.linalg.solve(left, right[..., None])[:, 0] * width) * n
    return q
