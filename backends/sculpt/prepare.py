"""One common starting mesh for all variants: even triangles, regions, confidence, hair direction.

Surface without measurements is pulled inside the outline that the photos show (visual hull).
That outline is measured; the shape inside it stays a guess and is marked as one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from fairing import relax
from geometry import View, edges_of, link_matrix, spread, vertex_normals
from regions import REGIONS, load_cameras, vote
from scipy.spatial import cKDTree
from strands import measure

sys.path.append(str(Path(__file__).parents[1] / "colmap"))
from meshio_lite import positions, read_ply  # noqa: E402

TRUST = {0: 1.0, 1: 1.0, 2: 0.6, 3: 0.3}  # head, body, rear, rear seen in only two images


def outside_share(p, cameras, folder: Path, level: int = 200) -> np.ndarray:
    """Share of views in which each point falls on the background."""
    out, total = np.zeros(len(p)), np.zeros(len(p))
    for camera in cameras:
        path = folder / f"{camera['name']}.npz"
        if not path.exists():
            continue
        data = np.load(path)
        view, ground, step = View(camera), data["parts"][0], int(data["step"])
        pixel, z = view.project(p)
        ok = (z > 0) & (pixel >= 2).all(1)
        ok &= (pixel[:, 0] < view.width - 2) & (pixel[:, 1] < view.height - 2)
        i = np.flatnonzero(ok)
        x, y = (pixel[i] / step).astype(int).T
        x, y = x.clip(0, ground.shape[1] - 1), y.clip(0, ground.shape[0] - 1)
        out[i] += ground[y, x] > level
        total[i] += 1
    return out / np.maximum(total, 1) * (total >= 5)


def carve(p, f, free, sets, step=0.002, rounds=10, share=0.15):
    """Move unmeasured surface inwards until it no longer sticks out of the photo outlines."""
    link = link_matrix(len(p), edges_of(f))
    depth = np.zeros(len(p))
    n = spread(vertex_normals(p, f), link, 20)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
    active = np.flatnonzero(free)
    for _ in range(rounds):
        q = p[active] - depth[active, None] * n[active]
        out = np.max([outside_share(q, c, d) for c, d in sets], 0) > share
        if not out.any():
            break
        depth[active[out]] += step
        active = active[out]
    depth = spread(depth, link, 10) * free
    return p - depth[:, None] * n, depth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", type=Path, required=True, help="output of pilot_clean_base.py")
    parser.add_argument("--head-regions", type=Path, required=True)
    parser.add_argument("--body-regions", type=Path, required=True)
    parser.add_argument("--rear-regions", type=Path, required=True)
    parser.add_argument("--head-images", type=Path, required=True)
    parser.add_argument("--rear-images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    table, f = read_ply(args.base / "base.ply")
    p, f = positions(table), f.astype(np.int64)
    if np.sum(vertex_normals(p, f) * (p - p.mean(0))) < 0:
        f = f[:, ::-1].copy()
    floor = p[:, 1].min()
    ground = p[:, 1] < floor + 1e-4
    q = relax(p, f)
    q[ground, 1] = floor
    p = q
    points = np.load(args.base / "points.npz")
    gap, nearest = cKDTree(points["p"]).query(p, workers=-1)
    frame = table["kind"] == 2
    level = np.array([TRUST[k] for k in range(4)])[points["source"][nearest]]
    trust = level * np.clip((0.010 - gap) / 0.006, 0, 1)

    sets = []
    for name, folder in (("cameras", args.head_regions), ("cameras_body", args.body_regions),
                         ("cameras_rear", args.rear_regions)):  # fmt: skip
        cameras = load_cameras(args.base / f"{name}.json")
        sets.append(([c for c in cameras if (folder / f"{c['name']}.npz").exists()], folder))
    free = (trust < 0.05) & (p[:, 1] > -0.1)
    p, depth = carve(p, f, free, sets[:1])
    # Head and body moved a little between and during clips, so the other runs only fill in.
    result = vote(p, f, [(*sets[0], 1.0, True), (*sets[1], 0.02, False), (*sets[2], 0.05, False)])
    link = link_matrix(len(p), edges_of(f))
    trust = spread(trust, link, 6)
    hair = result["weights"][:, REGIONS.index("hair")]
    direction, agreement = measure(p, f, sets[0][0], args.head_images, hair > 0.3)
    behind, back = measure(p, f, sets[2][0], args.rear_images, hair > 0.3)
    use = back > agreement
    direction[use], agreement[use] = behind[use], back[use]
    # Neighbouring strands run alike, so average the tensors a little.
    tensor = (agreement[:, None, None] * direction[:, :, None] * direction[:, None, :]).reshape(
        -1, 9
    )
    tensor = spread(tensor, link, 8).reshape(-1, 3, 3)
    values, vectors = np.linalg.eigh(tensor)
    np.savez(args.output / "start.npz", p=p, f=f, trust=trust, gap=gap, frame=frame,
             ground=ground, strand=vectors[:, :, 2], agreement=values[:, 2] - values[:, 1],
             source=points["source"][nearest], **result)  # fmt: skip
    label = result["weights"].argmax(1)
    summary = {
        "vertices": len(p),
        "faces": len(f),
        "carved_vertices": int((depth > 1e-4).sum()),
        "carved_depth_p95_percent": round(float(np.percentile(depth[depth > 1e-4], 95)) * 100, 2)
        if (depth > 1e-4).any()
        else 0,
        "landmarks": int(np.isfinite(result["landmarks"][:, 0]).sum()),
        "landmark_scatter_median_percent": round(float(np.nanmedian(result["scatter"])) * 100, 3),
        "hair_direction_agreement_median": round(float(np.median(agreement[hair > 0.5])), 3),
        "regions": {
            name: {
                "vertices": int((label == i).sum()),
                "well_supported": round(float((trust[label == i] > 0.5).mean()), 3),
            }
            for i, name in enumerate(REGIONS)
        },
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("RESULT", json.dumps(summary))


if __name__ == "__main__":
    main()
