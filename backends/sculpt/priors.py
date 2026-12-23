"""Two learned priors for the face, and a test of whether they help on this person.

- GNM Head (Google, Apache 2.0): a statistical head fitted to the measured surface and landmarks.
- DAViD (Microsoft, MIT): surface directions predicted from the photos of this person.

Neither replaces the face. A prior only says how a patch should curve inside a marked defect; the
position and slope at its rim come from the measured surface. Before a prior is used, reliable
patches are removed and rebuilt with each method, and the results are compared with the truth.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
from fairing import curvature_operator, refill
from geometry import edges_of, face_normals, link_matrix, spread, to_surface, vertex_normals
from regions import REGIONS
from scipy.spatial import cKDTree

sys.path.append(str(Path(__file__).parents[1] / "david"))
from refine import convention, gather  # noqa: E402

GNM = Path.home() / ".cache/portrait3d/gnm"
GNM_HASH = "89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44"
# MediaPipe landmarks in the order of the usual 68 points that GNM lists too.
SIXTY_EIGHT = [
    162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389, 71, 63, 105,
    66, 107, 336, 296, 334, 293, 301, 168, 197, 5, 4, 75, 97, 2, 326, 305, 33, 160, 158, 133, 153,
    144, 362, 385, 387, 263, 373, 380, 61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82,
    13, 312, 308, 317, 14, 87,
]  # fmt: skip


def similarity(a, b, w):
    """Scale, rotation and shift that take `a` to `b`, with weights."""
    w = w / w.sum()
    ca, cb = w @ a, w @ b
    u, d, v = np.linalg.svd((b - cb).T @ ((a - ca) * w[:, None]))
    sign = np.diag([1, 1, np.linalg.det(u @ v)])
    R = u @ sign @ v
    s = np.trace(np.diag(d) @ sign) / np.sum(w[:, None] * (a - ca) ** 2)
    return s, R, cb - s * R @ ca


class Head:
    def __init__(self, folder: Path = GNM):
        path = folder / "gnm_head.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != GNM_HASH:
            raise SystemExit("gnm_head.npz does not match the recorded hash")
        data = np.load(path)
        names = list(data["vertex_group_names"])
        group = {k: data["vertex_groups"][names.index(k)] > 0.5 for k in names}
        self.mean = data["template_vertex_positions"].astype(float)
        head = [i for i, k in enumerate(data["identity_names"]) if k.startswith("head")]
        shape = data["vertex_identity_basis"][head]
        labels = data["expression_names"]
        mimic = [i for i, k in enumerate(labels) if "eye_region" in k or "lower" in k]
        self.basis = np.concatenate([shape, data["expression_basis"][mimic]]).astype(float)
        self.identity = len(head)
        outside = group["skin_exterior"]
        faces = data["triangles"].astype(np.int64)
        self.faces = faces[outside[faces].all(1)]
        self.used = np.unique(self.faces)
        self.mask = group["hockey_mask"]
        self.group = group
        rows = np.loadtxt(folder / "head_sparse_68.txt")
        self.mark_index, self.mark_weight = rows[:, ::2].astype(int), rows[:, 1::2]

    def shape(self, code):
        return self.mean + np.tensordot(code, self.basis, 1)

    def marks(self, v):
        return np.einsum("ij,ijk->ik", self.mark_weight, v[self.mark_index])


def fit_head(head: Head, p, f, good, landmarks, mm: float, rounds: int = 14):
    """Fit the statistical head to reliable face surface. Returns vertices, coefficients, errors."""
    known = landmarks[SIXTY_EIGHT]
    use = np.isfinite(known[:, 0])
    # Outline points slide along the cheek with the view, so they count little.
    sure = np.where(np.arange(68) < 17, 0.1, 1.0) * use
    known = np.nan_to_num(known)
    code = np.zeros(len(head.basis))
    s, R, t = similarity(head.marks(head.mean), known, sure)
    n = vertex_normals(p, f)
    sites = np.flatnonzero(head.mask | head.group["ears"])
    ridge = np.where(np.arange(len(code)) < head.identity, 1.0, 1.5)
    tree = cKDTree(p)
    for k in range(rounds):
        v = head.shape(code)
        w = s * v @ R.T + t
        m = vertex_normals(w, head.faces)
        gap, index = tree.query(w[sites], workers=-1)
        reach = np.interp(k, [0, rounds - 1], [12, 3]) / mm
        ok = (gap < reach) & good[index] & (np.sum(m[sites] * n[index], 1) > 0.6)
        i, j = sites[ok], index[ok]
        # Points may slide on the surface, so only the distance along the normal counts.
        normal = n[j] @ R
        goal = ((p[j] - t) @ R) / s
        noise = 0.6 / mm / s
        A = np.einsum("kij,ij->ik", head.basis[:, i], normal) / noise
        b = np.sum((goal - head.mean[i]) * normal, 1) / noise
        miss = b - A @ code
        robust = np.sqrt(1 / (1 + (miss / 3) ** 2)) * np.sqrt(min(1, 4000 / max(len(i), 1)))
        mark_noise = 1.5 / mm / s
        basis = np.einsum("ij,kijl->kil", head.mark_weight, head.basis[:, head.mark_index])
        C = (basis * (np.sqrt(sure) / mark_noise)[None, :, None]).reshape(len(code), -1).T
        d = (((known - t) @ R) / s - head.marks(head.mean)) * (np.sqrt(sure) / mark_noise)[:, None]
        left = np.concatenate([A * robust[:, None], C])
        right = np.concatenate([b * robust, d.ravel()])
        code = np.linalg.solve(left.T @ left + np.diag(ridge**2), left.T @ right)
        v = head.shape(code)
        a = np.concatenate([v[i], head.marks(v)])
        goal = np.concatenate([p[j], known])
        # Pose from point pairs that are pulled onto the tangent plane.
        w = s * v[i] @ R.T + t
        goal[: len(i)] = w + np.sum((p[j] - w) * n[j], 1, keepdims=True) * n[j]
        s, R, t = similarity(a, goal, np.concatenate([robust**2, sure * 0.3 * len(i) / 68]))
    w = s * head.shape(code) @ R.T + t
    return w, code, ok, np.abs(np.sum((p[j] - w[i]) * n[j], 1)) * mm


def curvature_of(p, f, shape) -> np.ndarray:
    """Curvature of another surface at each vertex, on the triangles of (p, f)."""
    link = link_matrix(len(p), edges_of(f))
    n = spread(vertex_normals(shape, f), link, 4)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
    return curvature_operator(shape, f, n)[2]


def curvature_from_normals(p, f, n, directions) -> np.ndarray:
    """Curvature implied by a field of surface directions (its divergence)."""
    a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    normal, area = face_normals(p, f)
    area = np.maximum(area, 0.05 * np.median(area))
    grad = (
        np.stack([np.cross(normal, e) for e in (c - b, a - c, b - a)], 1)
        / (2 * area)[:, None, None]
    )
    flow = directions[f].mean(1)
    flow = flow - np.sum(flow * normal, 1, keepdims=True) * normal
    # Movement d along n tilts the surface by -grad d, so the wanted slope is -flow.
    part = -np.einsum("fik,fk->fi", grad, flow) * area[:, None]
    mass = np.bincount(f.ravel(), np.repeat(area / 3, 3), len(p))
    mass = np.maximum(mass, 0.2 * np.median(mass))
    flat = curvature_operator(p, f, n)[2]
    return flat + np.bincount(f.ravel(), part.ravel(), len(p)) / mass


def predicted_normals(p, f, cameras, folder: Path):
    """DAViD directions averaged over all views that see a vertex, with their reliability."""
    n = vertex_normals(p, f)
    maps = {}
    for camera in cameras:
        name = camera["name"]
        maps[name] = (
            np.load(folder / "normals" / f"{name}.npy").astype(np.float32),
            cv2.imread(str(folder / "masks" / f"{name}.png"), 0).astype(np.float32) / 255,
        )
    signs = convention(cameras, maps, p, n)
    return gather(cameras, maps, signs, p, n)


def holdout(
    p, f, weights, good, mm, targets: dict, radius_mm: float, truth, count: int = 24, seed=0
):
    """Remove reliable patches, rebuild them with each target, and measure the error in mm.

    truth: the raw measured surface (vertices, faces). A smoothed surface as the reference would
    favour the method that smoothed it.
    """
    names = ("forehead", "cheeks", "chin", "jawline", "nose", "eyes", "lips", "ears")
    rng = np.random.default_rng(seed)
    label = weights.argmax(1)
    tree = cKDTree(p)
    centres, owner = [], []
    pool = np.flatnonzero(good & np.isin(label, [REGIONS.index(k) for k in names]))
    for i in rng.permutation(pool):
        around = tree.query_ball_point(p[i], 1.6 * radius_mm / mm)
        if good[around].mean() < 0.97:
            continue
        if any(np.linalg.norm(p[i] - p[c]) < 3.4 * radius_mm / mm for c in centres):
            continue
        centres.append(i)
        owner.append(REGIONS[label[i]])
        if len(centres) == count:
            break
    away = np.min([np.linalg.norm(p - p[c], axis=1) for c in centres], 0) * mm
    hole = away < radius_mm
    result, details = {}, {}
    wavelength = np.full(len(p), 2.0 / mm)
    for name, target in targets.items():
        # "keep" leaves the patch alone and shows the noise of the comparison itself.
        q = (
            p
            if isinstance(target, str) and target == "keep"
            else refill(p, f, hole, wavelength, 10 / mm, target)
        )
        error = np.zeros(len(p))
        error[hole] = to_surface(q[hole], *truth)[0] * mm
        rows = {}
        for c, region in zip(centres, owner, strict=True):
            inside = np.linalg.norm(p - p[c], axis=1) * mm < radius_mm
            rows.setdefault(region, []).append(float(np.sqrt(np.mean(error[inside] ** 2))))
        result[name] = {k: round(float(np.median(v)), 3) for k, v in sorted(rows.items())}
        result[name]["all"] = round(float(np.median(sum(rows.values(), []))), 3)
        for region, v in rows.items():
            details.setdefault(name, {}).setdefault(region, []).extend(v)
    return result, details


def on_head(p, w, faces, limit: float):
    """Nearest point of the fitted head for each vertex, and whether it is close enough to use."""
    gap, where, face = to_surface(p, w, faces)
    return where, gap < limit
