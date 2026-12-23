"""Turn the chosen sculpture into closed solids for printing: STL and 3MF, with checks.

The bottom is cut flat, as low as a stable stand allows, and the rest is scaled evenly to the wanted
height. Only places where the surface passes through itself are smoothed. Files are read again and
compared before they count as good. Printing is always started by a person.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from geometry import edges_of, face_normals, to_surface
from manifold3d import Manifold, ManifoldError, Mesh, triangulate
from numba import njit, prange
from regions import REGIONS
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.spatial import ConvexHull, cKDTree
from solid import occupancy

BED = (235.0, 256.0, 256.0)  # shared by both nozzles of the X2D
SPACE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"


def upright(p: np.ndarray, mm: float) -> np.ndarray:
    """Millimetres, z up, standing on z = 0, with the face towards the front of the bed."""
    q = np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1) * mm
    return q - [*(q[:, :2].min(0) + q[:, :2].max(0)) / 2, q[:, 2].min()]


def rim(f: np.ndarray) -> np.ndarray:
    """Vertices along the single open edge of a mesh, in order."""
    pairs = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).astype(np.int64)
    count = int(f.max()) + 1
    open_ = pairs[~np.isin(pairs[:, 0] * count + pairs[:, 1], pairs[:, 1] * count + pairs[:, 0])]
    after = dict(open_.tolist())
    if len(after) != len(open_) or not len(open_):
        raise ValueError("The mesh needs exactly one simple open edge at the bottom")
    loop = [int(open_[0, 0])]
    while (following := after[loop[-1]]) != loop[0]:
        loop.append(following)
    if len(loop) != len(open_):
        raise ValueError("The mesh has more than one opening")
    return np.array(loop)


def close_bottom(p, f) -> Manifold:
    """Extend the rim to one level and close it there."""
    loop = rim(f)
    level = p[loop, 2].min()
    low = p[loop].copy()
    low[:, 2] = level - 0.05
    first = len(p)
    ring = np.arange(first, first + len(loop))
    a, b = loop, np.roll(loop, -1)
    c, d = ring, np.roll(ring, -1)
    wall = np.concatenate([np.stack([b, a, c], 1), np.stack([b, c, d], 1)])
    outline = low[:, :2]
    area = np.sum(
        outline[:, 0] * np.roll(outline[:, 1], -1) - np.roll(outline[:, 0], -1) * outline[:, 1]
    )
    if area < 0:  # triangulate wants counterclockwise outlines
        flat = len(loop) - 1 - np.asarray(triangulate([outline[::-1]]))
    else:
        flat = np.asarray(triangulate([outline]))
    lid = ring[flat]
    solid = np.concatenate([f, wall, lid])
    points = np.concatenate([p, low])
    normal = np.cross(points[lid[:, 1]] - points[lid[:, 0]], points[lid[:, 2]] - points[lid[:, 0]])
    if normal[:, 2].sum() > 0:
        solid = np.concatenate([f, wall, lid[:, ::-1]])
    return to_solid(points, solid)


def to_solid(p, f) -> Manifold:
    """Only a closed, consistently oriented surface is accepted."""
    try:
        result = Manifold(Mesh(p.astype(np.float32), f.astype(np.uint32)))
        state = result.status().name
    except ManifoldError as error:
        raise ValueError(f"Not a closed solid: {error}") from error
    if state != "NoError" or result.volume() <= 0:
        raise ValueError(f"Not a closed solid: {state}, volume {result.volume():.3g}")
    return result


def tipping_margin(p, f) -> float:
    """Distance of the centre of mass from the nearest edge of the area it stands on."""
    foot = ConvexHull(p[p[:, 2] < p[:, 2].min() + 0.01][:, :2]).equations
    return float(-(foot[:, :2] @ centre_of_mass(p, f)[:2] + foot[:, 2]).max())


def contact(body: Manifold, level: float, above: float = 15.0) -> tuple[float, int]:
    """Share of the outline of the lowest part that a cut at this level touches, and its pieces."""
    cut = body.slice(level)
    low = body.trim_by_plane((0, 0, 1), level).trim_by_plane((0, 0, -1), -(level + above))
    return cut.area() / low.project().area(), len(cut.decompose())


def flatten(body: Manifold, share: float = 0.97, step: float = 0.5, most: float = 25.0):
    """The lowest flat cut where the whole bottom stands on the bed, in one piece."""
    bottom = body.bounding_box()[2]
    low = body.trim_by_plane((0, 0, -1), -(bottom + most + 20))
    for cut in np.arange(step, most + step, step):
        covered, pieces = contact(low, bottom + float(cut))
        if covered >= share and pieces == 1:
            whole = body.trim_by_plane((0, 0, 1), bottom + float(cut))
            whole = max(whole.decompose(), key=lambda part: part.volume())
            return whole, float(cut), covered
    raise ValueError(f"No flat cut within {most} mm lets the whole bottom touch the bed")


def arrays(solid: Manifold) -> tuple[np.ndarray, np.ndarray]:
    mesh = solid.to_mesh()
    return np.asarray(mesh.vert_properties)[:, :3].astype(np.float32), np.asarray(mesh.tri_verts)


def write_stl(path: Path, p, f) -> None:
    kind = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("x", "<u2")])
    table = np.zeros(len(f), kind)
    table["n"], table["v"] = face_normals(p.astype(float), f)[0], p[f]
    with path.open("wb") as out:
        out.write(b"Units: millimetres. Z is up.".ljust(80))
        out.write(np.uint32(len(f)).tobytes())
        out.write(table.tobytes())


def read_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    kind = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("x", "<u2")])
    corner = np.frombuffer(data, kind, offset=84)["v"].reshape(-1, 3)
    p, f = np.unique(corner, axis=0, return_inverse=True)
    return p, f.reshape(-1, 3)


def write_3mf(path: Path, p, f, title: str, note: str) -> None:
    """One object in millimetres, placed in the middle of the bed."""
    middle = f"1 0 0 0 1 0 0 0 1 {BED[0] / 2:g} {BED[1] / 2:g} 0"
    points = "".join(f'<vertex x="{x:.6g}" y="{y:.6g}" z="{z:.6g}"/>' for x, y, z in p.tolist())
    faces = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in f.tolist())
    model = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<model unit="millimeter" xml:lang="en-US" xmlns="{SPACE}">'
        f'<metadata name="Title">{title}</metadata><metadata name="Description">{note}</metadata>'
        f'<resources><object id="1" type="model" name="{title}"><mesh><vertices>{points}</vertices>'
        f"<triangles>{faces}</triangles></mesh></object></resources>"
        f'<build><item objectid="1" transform="{middle}"/></build></model>'
    )
    kinds = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" '
        'ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'
    )
    links = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as out:
        out.writestr("[Content_Types].xml", kinds)
        out.writestr("_rels/.rels", links)
        out.writestr("3D/3dmodel.model", model)


def read_3mf(path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    with zipfile.ZipFile(path) as package:
        root = ElementTree.fromstring(package.read("3D/3dmodel.model"))
    tag = f"{{{SPACE}}}"
    p = [[float(v.get(k)) for k in "xyz"] for v in root.iter(tag + "vertex")]
    f = [[int(t.get(k)) for k in ("v1", "v2", "v3")] for t in root.iter(tag + "triangle")]
    return np.array(p, np.float32), np.array(f), root.get("unit")


@njit(cache=True)
def _pierces(a, b, t0, t1, t2):
    """Whether segment a-b passes through the inside of a triangle (Moeller-Trumbore)."""
    e1, e2, d = t1 - t0, t2 - t0, b - a
    h = np.cross(d, e2)
    det = np.sum(e1 * h)
    if abs(det) < 1e-14:
        return False
    s = a - t0
    u = np.sum(s * h) / det
    q = np.cross(s, e1)
    v = np.sum(d * q) / det
    t = np.sum(e2 * q) / det
    small = 1e-6
    return u > small and v > small and u + v < 1 - small and small < t < 1 - small


@njit(cache=True)
def _touch(p, f, i, j):
    """Whether an edge of one triangle passes through the other. Neighbours over an edge do not."""
    i, j = np.int64(i), np.int64(j)
    shared = 0
    for x in f[i]:
        for y in f[j]:
            shared += x == y
    if shared > 1:
        return False
    for a, b in ((i, j), (j, i)):
        for k in range(3):
            u, v = f[a, k], f[a, (k + 1) % 3]
            # An edge that starts at a corner of the other triangle cannot pass through it.
            if (f[b] == u).any() or (f[b] == v).any():
                continue
            if _pierces(p[u], p[v], p[f[b, 0]], p[f[b, 1]], p[f[b, 2]]):
                return True
    return False


@njit(cache=True, parallel=True)
def _crossings(p, f, low, high, order, start, cells, shape, large):
    bad = np.zeros(len(f), np.bool_)
    is_large = np.zeros(len(f), np.bool_)
    is_large[large] = True
    for i in prange(len(f)):
        if is_large[i]:  # compare with everything
            for j in range(len(f)):
                if j != i and (low[i] <= high[j]).all() and (low[j] <= high[i]).all():
                    if _touch(p, f, i, j):
                        bad[i] = True
                        break
            continue
        for j in large:
            if (low[i] <= high[j]).all() and (low[j] <= high[i]).all() and _touch(p, f, i, j):
                bad[i] = True
                break
        for n in range(27):
            if bad[i]:
                break
            x = cells[i, 0] + n // 9 - 1
            y = cells[i, 1] + n // 3 % 3 - 1
            z = cells[i, 2] + n % 3 - 1
            if min(x, y, z) < 0 or x >= shape[0] or y >= shape[1] or z >= shape[2]:
                continue
            c = (x * shape[1] + y) * shape[2] + z
            for m in range(start[c], start[c + 1]):
                j = order[m]
                if j == i or (low[i] > high[j]).any() or (low[j] > high[i]).any():
                    continue
                if _touch(p, f, i, j):
                    bad[i] = True
                    break
    return bad


def crossing_triangles(p, f, small: float = 2.0) -> np.ndarray:
    """Triangles that pass through another one. Every pair with overlapping boxes is tested."""
    p, f = p.astype(np.float64), f.astype(np.int64)
    low, high = p[f].min(1), p[f].max(1)
    large = np.flatnonzero((high - low).max(1) > small)
    # Boxes of small triangles that overlap have centres less than one cell apart.
    centre = (low + high) / 2
    cells = ((centre - centre.min(0)) / small).astype(np.int64)
    shape = cells.max(0) + 1
    key = (cells[:, 0] * shape[1] + cells[:, 1]) * shape[2] + cells[:, 2]
    key[large] = shape.prod()
    order = np.argsort(key, kind="stable")
    start = np.searchsorted(key[order], np.arange(shape.prod() + 1))
    return _crossings(p, f, low, high, order, start, cells, shape, large)


def relax_folds(p, f, rounds: int = 60) -> tuple[np.ndarray, list[int]]:
    """Move only the points around triangles that cross, until none do. The rim stays."""
    e = edges_of(f)
    link = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])))
    link = link.tocsr()
    link = link.multiply(1 / np.asarray(link.sum(1))).tocsr()
    fixed = np.zeros(len(p), bool)
    fixed[rim(f)] = True
    p, history = p.copy(), []
    heat = np.zeros(len(p))
    for _ in range(rounds):
        bad = crossing_triangles(p, f)
        history.append(int(bad.sum()))
        if not history[-1]:
            break
        spot = np.zeros(len(p))
        spot[f[bad]] = 1
        heat += spot
        # Stubborn places get a wider surrounding to move in.
        for _ in range(2 + int(heat.max() // 10)):
            spot = np.maximum(spot, (link @ spot > 0) * 0.7 * (link @ spot > 0.05))
        part = np.flatnonzero((spot > 0) & ~fixed)
        for _ in range(3):
            p[part] += 0.5 * (link[part] @ p - p[part])
    return p, history


def islands(p, f, step: float = 0.4) -> list[dict]:
    """Parts that start in the air: a layer piece with nothing below it."""
    low = p.min(0) - 2 * step
    shape = tuple(np.ceil(np.ptp(p, axis=0) / step).astype(int) + 4)
    solid = occupancy(p.astype(float), f, low, step, shape)
    found = []
    for k in range(1, shape[2]):
        if not solid[:, :, k].any() or not solid[:, :, :k].any():
            continue
        label, count = ndimage.label(solid[:, :, k], np.ones((3, 3)))
        held = np.unique(label[solid[:, :, k - 1]])
        for i in np.setdiff1d(np.arange(1, count + 1), held):
            spot = np.argwhere(label == i)
            if len(spot) > 2:
                x, y = low[:2] + (spot.mean(0) + 0.5) * step
                found.append(
                    {
                        "height_mm": round(float(low[2] + k * step), 1),
                        "area_mm2": round(len(spot) * step**2, 1),
                        "at": [round(float(x), 1), round(float(y), 1)],
                    }
                )
    return found


def thin_share(p, f, width: float, step: float = 0.3) -> dict:
    """Solid that a sphere of diameter `width` cannot reach. Sharp outer edges count as well."""
    low = p.min(0) - 3 * step
    shape = tuple(np.ceil(np.ptp(p, axis=0) / step).astype(int) + 6)
    solid = occupancy(p.astype(float), f, low, step, shape)
    r = width / 2 / step
    inner = ndimage.distance_transform_edt(solid) > r
    reached = ndimage.distance_transform_edt(~inner) <= r + 1.0
    label, count = ndimage.label(solid & ~reached)
    sizes = np.bincount(label.ravel())[1:] * step**3 if count else np.zeros(0)
    return {
        "width_mm": width,
        "pieces_over_1mm3": int((sizes > 1).sum()),
        "largest_mm3": round(float(sizes.max(initial=0)), 2),
    }


def check(solid: Manifold) -> dict:
    p, f = arrays(solid)
    edges = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    use = np.unique(edges, axis=0, return_counts=True)[1]
    normal, area = face_normals(p.astype(float), f)
    return {
        "size_mm": [round(float(v), 3) for v in np.ptp(p, axis=0)],
        "volume_cm3": round(solid.volume() / 1000, 3),
        "triangles": len(f),
        "vertices": len(p),
        "parts": len(solid.decompose()),
        "genus": int(solid.genus()),
        "euler_number": len(p) - len(edges_of(f)) + len(f),
        "edges_not_shared_by_two": int((use != 2).sum()),
        "degenerate_triangles": int((area < 1e-9).sum()),
        "crossing_triangles": int(crossing_triangles(p, f).sum()),
        "fits_the_bed": bool((np.ptp(p, axis=0) < BED).all()),
        "steep_overhang_mm2": round(
            float(
                area[(normal[:, 2] < -np.sin(np.radians(45))) & (p[f][:, :, 2].min(1) > 0.01)].sum()
            )
        ),
    }


def export(solid: Manifold, stem: Path, title: str, note: str) -> dict:
    """Write both files, read them again and compare."""
    p, f = arrays(solid)
    write_stl(stem.with_suffix(".stl"), p, f)
    write_3mf(stem.with_suffix(".3mf"), p, f, title, note)
    result = {}
    for kind in ("stl", "3mf"):
        path = stem.with_suffix("." + kind)
        if kind == "stl":
            q, g = read_stl(path)
            unit = "millimeter"
        else:
            q, g, unit = read_3mf(path)
        again = to_solid(q, g)
        result[path.name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "megabytes": round(path.stat().st_size / 1e6, 1),
            "unit": unit,
            "closed": True,
            "parts": len(again.decompose()),
            "size_difference_mm": round(
                float(np.abs(np.ptp(q, axis=0) - np.ptp(p, axis=0)).max()), 5
            ),
            "volume_difference_percent": round(100 * abs(again.volume() / solid.volume() - 1), 6),
        }
        if result[path.name]["size_difference_mm"] > 0.001 or unit != "millimeter":
            raise ValueError(f"{path.name} differs after reading it again")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, required=True, help="chosen v5*.npz")
    parser.add_argument("--baseline", type=Path, required=True, help="frozen v4c.npz")
    parser.add_argument("--height-mm", type=float, default=180.0)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    model, base = np.load(args.model), np.load(args.baseline)
    p0, f, mm, marks = model["p"], model["f"], float(base["mm"]), base["landmarks"]
    p = upright(p0, mm)
    shift = p[0] - np.array([p0[0, 0], -p0[0, 2], p0[0, 1]]) * mm
    original = p
    p, history = relax_folds(p, f)
    body = close_bottom(p, f)
    whole, cut, covered = flatten(body)
    box = whole.bounding_box()
    scale = args.height_mm / (box[5] - box[2])
    origin = np.array([(box[0] + box[3]) / 2, (box[1] + box[4]) / 2, box[2]])
    whole = whole.translate((-origin).tolist()).scale([scale] * 3)
    turn = lambda q: np.stack([q[:, 0], -q[:, 2], q[:, 1]], 1) * mm + shift  # noqa: E731
    place = lambda q: (turn(q) - origin) * scale  # noqa: E731
    note = (
        "Eyes are sculpted, unseen hair is an artistic completion. See the report beside this file."
    )
    report = {
        "model": args.model.name,
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "transform": {
            "millimetres_per_unit": mm,
            "axes": "x, -z, y",
            "shift_mm": shift.tolist(),
            "cut_from_bottom_mm": cut,
            "origin_mm": origin.tolist(),
            "scale": scale,
        },
    }
    q, g = arrays(whole)
    # Apart from the relaxed folds the sculpture must come through unchanged.
    moved = np.linalg.norm(p - original, axis=1)
    label = base["weights"].argmax(1)
    regions = {}
    for k, name in enumerate(REGIONS):
        part = moved[: len(label)][label == k]
        if (part > 0.001).any():
            regions[name] = {
                "points": int((part > 0.001).sum()),
                "largest_mm": round(float(part.max()), 3),
            }
    kept = (p[p[:, 2] > origin[2] + 0.02] - origin) * scale
    merged = kept[cKDTree(q).query(kept, workers=-1)[0] > 0.001]
    gap = np.abs(to_surface(merged, q.astype(float), g)[0]) if len(merged) else np.zeros(1)
    report["folds"] = {
        "crossing_triangles_per_round": history,
        "moved_points": int((moved > 0.001).sum()),
        "moved_share": round(float((moved > 0.001).mean()), 5),
        "p95_mm": round(float(np.percentile(moved[moved > 0.001], 95)), 3) if moved.any() else 0,
        "largest_mm": round(float(moved.max()), 3),
        "regions": regions,
        "points_merged": len(merged),
        "merged_largest_distance_mm": round(float(gap.max()), 4),
        "points_cut_off": int((p[:, 2] < origin[2]).sum()),
    }
    report["bust"] = check(whole)
    report["bust"]["parts_starting_in_the_air"] = islands(q, g)
    report["bust"]["thin"] = [thin_share(q, g, w) for w in (0.8, 1.2)]
    mass = np.array(centre_of_mass(q, g))
    room = tipping_margin(q, g)
    report["bust"]["bottom"] = {
        "touching_mm2": round(whole.slice(0.01).area()),
        "share_of_lowest_outline": round(covered, 3),
    }
    report["bust"]["balance"] = {
        "centre_of_mass_mm": mass.round(1).tolist(),
        "distance_to_tipping_edge_mm": round(room, 1),
        "tips_over_beyond_degrees": round(float(np.degrees(np.arctan2(room, mass[2]))), 1),
    }
    report["files"] = export(whole, args.output / "bust", "Portrait bust", note)

    face = place(marks[[33, 263, 105, 334, 17, 4]])
    low = [face[:2, 0].min() - 6, face[:, 1].min() - 5, face[4, 2] - 5]
    high = [face[:2, 0].max() + 6, face[:2, 1].max() + 10, face[2:4, 2].max() + 4]
    box = Manifold.cube(np.subtract(high, low).tolist()).translate(low)
    proof = max((whole ^ box).decompose(), key=lambda s: s.volume())
    b = proof.bounding_box()
    proof = proof.translate([-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]])
    report["proof"] = check(proof)
    report["files"] |= export(proof, args.output / "proof-eyes-nose-mouth", "Portrait proof", note)

    # Where every printed point comes from, for later checks.
    _, near = cKDTree(place(p0)).query(q, workers=-1)
    count = len(base["p"])
    fields = {
        "trust": base["trust"],
        "ai_guided": base["predicted"],
        "artistic": base["artistic"],
        "repaired": model["repaired"],
    }
    fields["relaxed"] = moved > 0.001
    full = {}
    for name, v in (*fields.items(), ("region", label.astype(np.uint8))):
        if len(v) < len(p0):
            v = np.r_[v, np.zeros(len(p0) - count, v.dtype)]
            for k, (a, c) in enumerate(model["parents"], count):
                v[k] = v[a] if v.dtype.kind in "bu" else (v[a] + v[c]) / 2
        full[name] = v[near]
    np.savez_compressed(
        args.output / "origin.npz",
        points=q,
        sculpted=model["sculpted"][near],
        cut=q[:, 2] < 0.001,
        regions=np.array(REGIONS),
        **full,
    )
    bust = report["bust"]
    good = (
        bust["parts"] == 1
        and bust["edges_not_shared_by_two"] == 0
        and bust["fits_the_bed"]
        and bust["crossing_triangles"] == 0
        and room > 15
        and report["proof"]["crossing_triangles"] == 0
        and abs(bust["size_mm"][2] - args.height_mm) < 0.01
    )
    report["geometry_checks_passed"] = bool(good)
    report["printed"] = False
    (args.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print("RESULT", json.dumps(report))


def centre_of_mass(p, f) -> np.ndarray:
    a, b, c = np.moveaxis(p[f].astype(float), 1, 0)
    volume = np.sum(a * np.cross(b, c), 1) / 6
    return ((a + b + c) / 4 * volume[:, None]).sum(0) / volume.sum()


if __name__ == "__main__":
    main()
