import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
sys.path.insert(0, str(Path(__file__).parent))

from defects import curvatures, detect, patch_height  # noqa: E402
from fairing import curvature_operator, refill  # noqa: E402
from geometry import edges_of, to_surface, vertex_normals  # noqa: E402
from priors import curvature_from_normals  # noqa: E402
from regions import REGIONS  # noqa: E402
from restore import repair  # noqa: E402
from solid import occupancy, remodel  # noqa: E402
from test_fairing import sheet  # noqa: E402
from test_regions import ball  # noqa: E402

MM = 250.0


def closed_ball(radius=0.1, step=0.004, bump=None):
    from skimage.measure import marching_cubes

    axis = np.arange(-0.16, 0.16, step)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1)
    field = np.linalg.norm(grid, axis=-1) - radius
    if bump is not None:
        field = np.minimum(field, bump(grid))
    p, f, _, _ = marching_cubes(field, 0.0)
    p = p * step + axis[0]
    corner = p[f]
    if np.sum(corner[:, 0] * np.cross(corner[:, 1], corner[:, 2])) < 0:
        f = f[:, ::-1]
    return p.astype(float), f.astype(np.int64)


def flap(grid):
    """A sheet 1 mm thick that sticks out by 10 mm."""
    x, y, z = np.moveaxis(grid, -1, 0)
    return np.maximum.reduce([np.abs(x) - 0.002, np.abs(y) - 0.03, np.abs(z - 0.115) - 0.025])


def test_inside_test_is_exact_for_a_ball():
    p, f = closed_ball()
    low, step = np.full(3, -0.15), 0.005
    solid = occupancy(p, f, low, step, (60, 60, 60))
    grid = low + step * np.stack(np.meshgrid(*[np.arange(60)] * 3, indexing="ij"), -1)
    r = np.linalg.norm(grid, axis=-1)
    assert solid[r < 0.097].all() and not solid[r > 0.103].any()


def test_flap_is_removed_and_the_rest_stays():
    p, f = closed_ball(step=0.002, bump=flap)
    share = np.ones(len(p))
    q, g, gap = remodel(p, f, None, [(share, 2 / MM, 2 / MM)], 0.5 / MM)
    r = np.linalg.norm(q, axis=1)
    assert np.linalg.norm(p, axis=1).max() > 0.135 and r.max() < 0.105
    away = q[:, 2] < 0.05
    assert np.abs(r[away] - 0.1).max() < 0.0008
    edges = np.sort(g[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    assert len(q) - len(edges_of(g)) + len(g) == 2  # one closed surface without tunnels


def test_curvature_of_a_ball():
    p, f = closed_ball(step=0.002)
    mean, gauss = curvatures(p, f)
    assert abs(np.median(mean) * 0.1 - 1) < 0.05 and abs(np.median(gauss) * 0.01 - 1) < 0.1


def test_patch_follows_natural_curvature():
    p, f = ball(0.1, 150, 300)
    n = vertex_normals(p, f)
    middle = np.abs(p[:, 1]) < 0.06
    for size in (1.5, 3, 6):
        assert np.abs(patch_height(p, n, p, size / MM)[middle] * MM).max() < 0.03


def pitted(kind="cheeks", scale=1.0):
    p, f = ball(0.1, 220, 440)
    n = vertex_normals(p, f)
    spots = np.array([[0, 0, 0.1], [0.06, 0, 0.08], [-0.06, 0.02, 0.0775]])
    q = p.copy()
    for spot, depth in zip(spots, (-0.6, 0.6, -0.5), strict=True):
        r = np.linalg.norm(p - spot, axis=1) * MM
        q += (scale * depth / MM * np.exp(-((r / 1.5) ** 2)))[:, None] * n
    weights = np.zeros((len(p), 12))
    weights[:, REGIONS.index(kind)] = 1
    return p, q, f, weights


def test_pits_and_bumps_are_counted():
    p, q, f, weights = pitted()
    clean = detect(p, f, weights, MM)["table"]["cheeks"]
    found = detect(q, f, weights, MM)["table"]["cheeks"]
    assert (clean["pits"], clean["bumps"]) == (0, 0)
    assert (found["pits"], found["bumps"]) == (2, 1)


def test_relief_that_both_photo_halves_show_is_not_a_defect_on_the_nose():
    p, q, f, weights = pitted("nose", 2.0)
    assert detect(q, f, weights, MM)["table"]["nose"]["pits"] == 2
    same = detect(q, f, weights, MM, halves=[(q, f), (q, f)])["table"]["nose"]
    other = detect(q, f, weights, MM, halves=[(q, f), (p, f)])["table"]["nose"]
    assert same["pits"] == 0 and other["pits"] == 2
    assert to_surface(p, p, f)[0].max() < 1e-12


def test_large_repair_keeps_the_roundness():
    p, f = ball(0.1, 200, 400)
    hole = np.linalg.norm(p - [0, 0, 0.1], axis=1) < 0.035
    dented = p * np.where(hole, 0.97, 1.0)[:, None]
    for target in (None, "surroundings"):
        q = refill(dented, f, hole, np.full(len(p), 0.01), 0.05, target=target)
        assert np.abs(np.linalg.norm(q[hole], axis=1) - 0.1).max() < 0.0012  # 0.3 mm in print
        assert np.abs(np.linalg.norm(q[~hole], axis=1) - 0.1).max() < 0.0005


def test_curvature_can_be_read_from_a_field_of_directions():
    p, f = ball(0.1, 200, 400)
    q = p * (1 + 0.004 * np.sin(p[:, :1] * 2 * np.pi / 0.05))
    n = vertex_normals(p, f)
    wanted = curvature_operator(q, f, vertex_normals(q, f))[2]
    found = curvature_from_normals(p, f, n, vertex_normals(q, f))
    middle = np.abs(p[:, 1]) < 0.05
    base = curvature_operator(p, f, n)[2]
    slope = np.polyfit((wanted - base)[middle], (found - base)[middle], 1)[0]
    assert abs(slope - 1) < 0.15


def test_repair_hardly_touches_a_crease_between_the_lips():
    mm = 250.0
    p, f = sheet(lambda x, y: -0.8 / mm * np.exp(-(((x - 0.05) * mm / 0.8) ** 2)), 100)
    moved = {}
    for name in ("lips", "cheeks"):
        weights = np.zeros((len(p), 12))
        weights[:, REGIONS.index(name)] = 1
        q, marked, _, _ = repair(p, f, weights, mm, np.zeros(len(p), bool), None)
        assert marked.any()
        moved[name] = np.linalg.norm(q - p, axis=1).max() * mm
    assert moved["lips"] < 0.2 < 0.4 < moved["cheeks"]
