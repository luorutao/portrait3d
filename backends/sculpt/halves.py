"""How far to smooth: compare a denoised surface with one made from the other half of the photos.

Noise differs between the halves and true shape does not, so the error against the other half falls
while smoothing removes noise and rises once it removes shape. The halves share some source images
in stereo matching, so common errors stay invisible and the best wavelength is a lower bound.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from fairing import fair, relax
from geometry import to_surface, vertex_normals
from regions import REGIONS
from scipy.spatial import cKDTree

sys.path.append(str(Path(__file__).parents[1] / "colmap"))
from meshio_lite import large_pieces, positions, read_ply  # noqa: E402


def load(path: Path):
    vertices, faces = read_ply(path)
    faces = faces[large_pieces(len(vertices), faces, 0.1)]
    used, faces = np.unique(faces, return_inverse=True)
    return positions(vertices)[used], faces.reshape(-1, 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--regions-mesh", type=Path, required=True)
    parser.add_argument("--wavelengths", type=float, nargs="+", required=True)
    parser.add_argument("--keep", type=float, help="curvature kept as a real crease")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    p, f = load(args.first)
    q, g = load(args.second)
    p = relax(p, f, 4)
    nearest = cKDTree(positions(read_ply(args.regions_mesh)[0])).query(p, workers=-1)[1]
    weights = np.load(args.regions)["weights"][nearest]
    normal = vertex_normals(q, g)

    def gap(x):
        distance, where, owner = to_surface(x, q, g)
        return distance, np.sum(vertex_normals(x, f) * normal[g[owner, 0]], 1)

    distance, alike = gap(p)
    fair_area = (distance < 0.006) & (alike > 0.5)
    result: dict = {}
    for wavelength in (0.0, *args.wavelengths):
        x = p
        if wavelength:
            x, _ = fair(p, f, np.full(len(p), wavelength), 0.02, keep=args.keep)
        distance = gap(x)[0]
        for k, name in enumerate(REGIONS):
            inside = fair_area & (weights[:, k] > 0.6)
            if inside.sum() > 300:
                rms = float(np.sqrt(np.mean(np.minimum(distance[inside], 0.006) ** 2)))
                result.setdefault(name, {})[wavelength] = round(rms * 100, 4)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print("percent of camera distance;", args.first.name, "keep", args.keep)
    for name, row in result.items():
        print(f"{name:10s}", *(f"{k}:{v:.4f}" for k, v in row.items()))


if __name__ == "__main__":
    main()
