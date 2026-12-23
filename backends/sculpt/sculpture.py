"""V4B and V4C, starting from V4A.

V4B (AI-assisted): the face is solved again from the raw measurement. Below a wavelength chosen
per region, the surface follows directions that DAViD predicted from the photos, instead of going
flat. Longer shape, and so the proportions of the face, stays measured.

V4C (sculpture): V4B plus stylised hair, neck and clothing. Hair relief is combed along the strand
directions seen in the photos. Where nothing was measured, relief is invented and marked `artistic`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from defects import detect
from fairing import fair, refill, solve
from geometry import edges_of, face_normals, link_matrix, spread, to_surface, vertex_normals
from priors import curvature_from_normals, predicted_normals
from regions import REGIONS
from restore import carry, load_half
from scipy import sparse

FACE = ("forehead", "cheeks", "chin", "jawline", "eyes", "nose", "lips", "ears")
# Print millimetres. Shape longer than this is measured; shorter shape is predicted.
FACE_WAVE = dict(forehead=12, cheeks=12, chin=9, jawline=11, eyes=4.5, nose=6.5, lips=5, ears=6,
                 hair=6, neck=12, shoulders=8, clothing=8)  # fmt: skip
FACE_LIMIT = dict(forehead=1.2, cheeks=1.2, chin=0.8, jawline=0.9, eyes=0.35, nose=0.45, lips=0.35,
                  ears=0.8, hair=0.01, neck=0.01, shoulders=0.01, clothing=0.01)  # fmt: skip


def table(weights, values: dict, mm: float) -> np.ndarray:
    return np.exp(weights @ np.log([values[k] for k in REGIONS])) / mm


def share_of(weights, *names) -> np.ndarray:
    return weights[:, [REGIONS.index(k) for k in names]].sum(1)


def ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def comb(p, f, height, strand, along: float, aside: float) -> np.ndarray:
    """Smooth a height field on the surface, much further along the strands than across them."""
    a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    normal, area = face_normals(p, f)
    area = np.maximum(area, 0.05 * np.median(area))
    grad = np.stack([np.cross(normal, e) for e in (c - b, a - c, b - a)], 1)
    grad /= (2 * area)[:, None, None]
    t = strand - np.sum(strand * normal, 1, keepdims=True) * normal
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    slope = np.einsum("fik,fk->fi", grad, t)
    stiff = aside**2 * np.einsum("fik,fjk->fij", grad, grad)
    stiff += (along**2 - aside**2) * slope[:, :, None] * slope[:, None, :]
    stiff *= area[:, None, None]
    row, col = np.repeat(f, 3, axis=1).ravel(), np.tile(f, (1, 3)).ravel()
    K = sparse.csr_matrix((stiff.ravel(), (row, col)), (len(p), len(p)))
    mass = np.bincount(f.ravel(), np.repeat(area / 3, 3), len(p))
    for _ in range(2):  # twice gives a smoother profile than once
        height = solve((sparse.diags(mass) + K).tocsr(), mass * height)
    return height


def face_strands(p, f, tensor, link, rounds: int = 400) -> np.ndarray:
    """Strand direction per face. Unknown areas take over the direction of their surroundings."""
    flat = tensor.reshape(len(p), 9)
    field = spread(flat, link, 10)
    total = field.copy()
    for k in (40, 150, rounds):  # wider and wider averages, with little weight
        field = spread(field, link, k)
        total += field * 0.02
    n = vertex_normals(p, f)
    T = total.reshape(-1, 3, 3)
    flatten = np.eye(3) - n[:, :, None] * n[:, None, :]
    T = flatten @ T @ flatten
    # Hair falls downwards where the photos say nothing at all.
    down = np.array([0.0, -1.0, 0.0]) - n * -n[:, 1:2]
    T += 1e-7 * down[:, :, None] * down[:, None, :]
    direction = np.linalg.eigh(T)[1][:, :, 2]
    corner = direction[f]
    sign = np.sign(np.sum(corner * corner[:, :1], 2, keepdims=True))
    return (corner * np.where(sign == 0, 1, sign)).sum(1)


def refine_face(v4a: dict, measured, cameras, david: Path, mm: float) -> tuple[np.ndarray, dict]:
    p, f, weights = v4a["p"], v4a["f"], v4a["weights"].astype(float)
    link = link_matrix(len(p), edges_of(f))
    # Back to the raw measurement, except where V4A repaired something.
    gap, raw, _ = to_surface(p, *measured)
    n = spread(vertex_normals(p, f), link, 4)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
    mended = spread(v4a["repaired"].astype(float), link, 6)
    use = (1 - ramp(mended, 0.05, 0.5)) * (gap * mm < 1.0)
    base = p + (use * np.sum((raw - p) * n, 1))[:, None] * n
    directions, known, _ = predicted_normals(p, f, cameras, david)
    n = spread(vertex_normals(base, f), link, 4)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
    target = curvature_from_normals(base, f, n, spread(directions, link, 2))
    sure = np.clip(spread(known, link, 4), 0, 1)
    face = ramp(share_of(weights, *FACE), 0.4, 0.9)
    trust = np.where(mended > 0.3, 0.02, 1.0)
    q, _ = fair(base, f, table(weights, FACE_WAVE, mm), 5 / mm, trust=trust,
                target=target * sure * face, loosest=1e-4)  # fmt: skip
    limit = table(weights, FACE_LIMIT, mm) * (1 + 1.5 * mended)
    away = (q - base) * face[:, None]
    away *= np.minimum(1, limit / np.maximum(np.linalg.norm(away, axis=1), 1e-20))[:, None]
    q = p + face[:, None] * (base + away - p)
    q[v4a["ground"]] = p[v4a["ground"]]
    return q, {"predicted": sure * face, "directions": directions}


def sculpt(v4b, v4a: dict, tensor, mm: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    f, weights = v4a["f"], v4a["weights"].astype(float)
    ground, trust = v4a["ground"], np.clip(v4a["trust"], 0, 1)
    link = link_matrix(len(v4b), edges_of(f))
    trust = spread(trust, link, 10)
    marks = v4a["landmarks"][np.isfinite(v4a["landmarks"][:, 0])]
    from scipy.spatial import cKDTree

    away = np.maximum(cKDTree(marks).query(v4b, workers=-1)[0] * mm - 3, 0)
    # Neck and clothing: strong smoothing of small shape; big folds and the collar stay.
    soft = {"neck": 28.0, "shoulders": 19.0, "clothing": 17.0, "hair": 22.0}
    wave = table(weights, {k: soft.get(k, 3.0) for k in REGIONS}, mm)
    limit = table(weights, {k: 5.0 if k in soft else 0.02 for k in REGIONS}, mm)
    limit = np.minimum(limit, (0.3 + 0.35 * away) / mm)
    limit[ground] = 1e-7
    broad, _ = fair(v4b, f, wave, limit, trust=np.maximum(trust, 0.05), rounds=1)
    hair = ramp(share_of(weights, "hair"), 0.45, 0.85)
    body = 1 - np.maximum(hair, share_of(weights, *FACE))
    q = v4b + np.clip(body + hair, 0, 1)[:, None] * (broad - v4b)

    n = spread(vertex_normals(q, f), link, 8)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
    strand = face_strands(q, f, tensor, link)
    relief = np.sum((v4b - q) * n, 1) * mm
    relief = np.clip(relief, -2.5, 2.5) * hair
    combed = comb(q, f, relief, strand, 9 / mm, 0.9 / mm)
    seen = hair * ramp(trust, 0.3, 0.8)
    # Clumps in three widths from noise combed along the same directions.
    rng = np.random.default_rng(seed)
    invented = np.zeros(len(q))
    for aside, along, size in ((2.2, 22, 1.0), (1.1, 14, 0.55), (0.6, 9, 0.25)):
        layer = comb(q, f, rng.normal(size=len(q)), strand, along / mm, aside / mm)
        layer -= comb(q, f, layer, strand, along / mm, 2.2 * aside / mm)
        invented += size * layer / layer[hair > 0.5].std()
    level = np.sqrt(np.average(combed**2, weights=seen + 1e-9))
    level = float(np.clip(level, 0.25, 0.6))
    invented *= level / invented[hair > 0.5].std()
    share = 0.25 * seen + (hair - seen)  # a little everywhere, all of it where nothing was seen
    lift = np.tanh((combed * seen + invented * share) / 1.6) * 1.6 * hair
    edge = ramp(away, 0, 4)  # never comb across the face
    q = q + (lift * edge / mm)[:, None] * n
    q[ground] = v4b[ground]
    q[:, 1] = np.maximum(q[:, 1], v4b[:, 1].min())
    return q, np.clip(share * edge, 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--v4a", type=Path, required=True)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--cameras", type=Path, required=True)
    parser.add_argument("--david", type=Path, required=True)
    parser.add_argument("--halves", type=Path, nargs=2, required=True)
    parser.add_argument("--mm", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    v4a, start, mm = dict(np.load(args.v4a)), np.load(args.start / "start.npz"), args.mm
    halves = [load_half(x) for x in args.halves]
    f, weights = v4a["f"], v4a["weights"].astype(float)
    cameras = json.loads(args.cameras.read_text())
    v4b, extra = refine_face(v4a, (start["p"], start["f"]), cameras, args.david, mm)
    t = start["strand"]
    tensor = start["agreement"][:, None, None] * t[:, :, None] * t[:, None, :]
    tensor = carry(v4b, start["p"], {"t": tensor.reshape(-1, 9)})["t"].reshape(-1, 3, 3)
    report = {}

    def finish(q, name, allowed):
        """Repair what is still marked, inside the regions that this variant may change."""
        for _ in range(2):
            found = detect(q, f, weights, mm, halves)
            link = link_matrix(len(q), edges_of(f))
            bad = spread((found["mask"] & allowed).astype(float), link, 8) > 0.02
            bad &= allowed & ~v4a["ground"]
            if bad.any():
                q = refill(q, f, bad, np.full(len(q), 1.5 / mm), 3 / mm)
        report[name] = detect(q, f, weights, mm, halves)["table"]
        print("RESULT", name, json.dumps(report[name]), flush=True)
        return q

    plain = share_of(weights, "forehead", "cheeks", "chin", "jawline") > 0.6
    v4b = finish(v4b, "v4b", plain)
    v4c, artistic = sculpt(v4b, v4a, tensor, mm)
    v4c = finish(v4c, "v4c", plain | (share_of(weights, "neck", "shoulders", "clothing") > 0.6))
    np.savez(args.output / "v4.npz", v4a=v4a["p"], v4b=v4b, v4c=v4c, f=f, artistic=artistic,
             predicted=extra["predicted"])  # fmt: skip
    (args.output / "defects.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
