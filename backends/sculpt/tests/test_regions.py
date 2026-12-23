import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

from geometry import vertex_normals  # noqa: E402
from prepare import carve, outside_share  # noqa: E402
from regions import REGIONS, combine, crossing, vote  # noqa: E402
from variants import VARIANTS, blend, build  # noqa: E402


def ball(radius=0.2, rows=40, columns=80):
    u, v = np.meshgrid(
        np.arange(columns) / columns * 2 * np.pi, np.linspace(0.05, np.pi - 0.05, rows)
    )
    p = radius * np.stack([np.sin(v) * np.sin(u), np.cos(v), np.sin(v) * np.cos(u)], -1)
    k = np.arange(rows * columns).reshape(rows, columns)
    a, b = k[:-1], np.roll(k, -1, 1)[:-1]
    c, d = k[1:], np.roll(k, -1, 1)[1:]
    f = np.concatenate(
        [np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)]
    )
    return p.reshape(-1, 3), f


def ring(count, folder, parts):
    """Cameras around the origin at distance 1, each with the given part scores."""
    cameras = []
    for i in range(count):
        a = 2 * np.pi * i / count
        back = np.array([np.sin(a), 0, np.cos(a)])
        right = np.array([np.cos(a), 0, -np.sin(a)])
        R = np.stack([right, -np.cross(back, right), -back])
        K = np.array([[400.0, 0, 200], [0, 400, 200], [0, 0, 1]])
        cameras.append({"name": str(i), "size": [400, 400], "K": K, "R": R, "t": -R @ back})
        np.savez(folder / f"{i}.npz", parts=parts, step=4, landmarks=np.empty((0, 2)), turn=0.0)
    return cameras


def test_a_hidden_side_gets_no_votes(tmp_path):
    p, f = ball()
    assert np.sum(vertex_normals(p, f) * p) > 0
    parts = np.zeros((6, 100, 100), np.uint8)
    parts[1] = 255
    camera = ring(1, tmp_path, parts)
    found = vote.__globals__["View"](camera[0]).visible(p, vertex_normals(p, f), f)[2]
    assert found[p[:, 2] > 0.1].mean() > 0.95 and not found[p[:, 2] < -0.02].any()


def test_guess_is_pulled_inside_the_outline_and_measured_surface_stays(tmp_path):
    p, f = ball(0.2)
    y, x = np.mgrid[:100, :100] * 4 + 2 - 200
    parts = np.zeros((6, 100, 100), np.uint8)
    parts[0] = np.where(np.hypot(x, y) > 0.19 * 400, 255, 0)  # the outline allows about 0.186
    cameras = ring(12, tmp_path, parts)
    free = p[:, 0] > 0
    q, depth = carve(p, f, free, [(cameras, tmp_path)], step=0.002, rounds=20)
    assert (depth[~free] == 0).all() and np.allclose(q[~free], p[~free])
    side = free & (np.abs(p[:, 1]) < 0.05)
    assert (
        outside_share(p, cameras, tmp_path)[side].mean()
        > outside_share(q, cameras, tmp_path)[side].mean()
    )


def test_rays_find_a_landmark_although_many_views_are_wrong():
    rng = np.random.default_rng(0)
    truth = np.array([0.01, -0.2, 0.1])
    centres = np.stack([np.linspace(-0.8, 0.8, 40), rng.uniform(-0.2, 0.2, 40), np.ones(40)], 1)
    aim = truth + rng.normal(0, 0.001, (40, 3))
    aim[::4] += [0, 0.05, 0]
    point, miss = crossing(centres, (aim - centres) * rng.uniform(0.5, 2, (40, 1)))
    assert np.linalg.norm(point - truth) < 0.002 and miss < 0.002


def test_region_weights_sum_to_one():
    rng = np.random.default_rng(0)
    p = rng.uniform(-0.2, 0.2, (500, 3))
    layers = {
        k: rng.uniform(0, 1, 500)
        for k in ("eyes", "nose", "lips", "forehead", "chin", "jawline", "face")
    }
    marks = rng.uniform(-0.05, 0.05, (478, 3))
    marks[234], marks[454], marks[152] = [-0.1, 0, 0], [0.1, 0, 0], [0, -0.15, 0.1]
    marks[[70, 63, 105, 66, 107, 336, 296, 334, 293, 300]] = [0, 0.1, 0.1]
    weights = combine(p, rng.dirichlet(np.ones(6), 500), layers, np.ones(500), marks)
    total = sum(weights[k] for k in REGIONS)
    assert min(w.min() for w in weights.values()) >= 0
    np.testing.assert_allclose(total, 1, atol=0.02)


def test_settings_change_smoothly_between_regions():
    weights = np.eye(12)[[0, 1]]
    mixed = (
        np.linspace(0, 1, 11)[:, None] * weights[0] + np.linspace(1, 0, 11)[:, None] * weights[1]
    )
    steps = np.diff(blend(mixed, VARIANTS["v2-balanced"]["wavelength"]))
    assert (steps < 0).all() and np.abs(steps).max() < 0.2


def test_variants_stay_within_their_limits_and_keep_the_floor():
    p, f = ball(0.2, 80, 160)
    rng = np.random.default_rng(0)
    p = p * (1 + rng.normal(0, 0.003, (len(p), 1)))
    weights = np.zeros((len(p), 12), np.float32)
    weights[:, REGIONS.index("cheeks")] = 1
    ground = p[:, 1] < -0.18
    start = {
        "p": p, "f": f, "weights": weights, "trust": np.ones(len(p)), "ground": ground,
        "strand": np.tile([0.0, 1, 0], (len(p), 1)), "agreement": np.zeros(len(p)),
        "landmarks": np.array([[0.0, 0, 0.2]]),
    }  # fmt: skip
    size = []
    neck = dict(start, weights=np.eye(12, dtype=np.float32)[[REGIONS.index("neck")] * len(p)])
    neck["trust"] = np.full(len(p), 0.0)
    jaw = np.linalg.norm(p - [0, 0, 0.2], axis=1) < 3 / 450
    moved = build(neck, "v3-sculpture", 450.0)[1]
    assert moved[jaw].max() * 450 <= VARIANTS["v3-sculpture"]["limit"]["jawline"] * (1 + 1e-6)
    for name, plan in VARIANTS.items():
        q, moved = build(start, name, 450.0)
        assert moved.max() * 450 <= plan["limit"]["cheeks"] * (1 + 1e-6)
        assert np.array_equal(q[ground], p[ground])
        size.append(np.sqrt(np.mean(moved**2)))
    assert size[0] < size[1] < size[2]
