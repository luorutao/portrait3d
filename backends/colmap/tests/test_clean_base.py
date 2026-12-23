import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

from pilot_clean_base import (  # noqa: E402
    agreement,
    bend,
    distinct_views,
    outline_points,
    plane_normals,
)


def test_repeated_pixels_of_one_image_count_once(tmp_path):
    path = tmp_path / "x.vis"
    rows = np.array([3, 7, 7, 7, 4, 1, 2, 3, 3], "<u4")  # 3 pixels of image 7; images 1, 2, 3, 3
    path.write_bytes(np.array([2], "<u8").tobytes() + rows.tobytes())
    assert distinct_views(path).tolist() == [1, 3]


def plane(height, count=4000, seed=0):
    p = np.random.default_rng(seed).uniform(0, 0.2, (count, 3))
    p[:, 2] = height
    return p, np.tile([0.0, 0, 1], (count, 1))


def test_overlap_distance_is_measured_along_the_normal():
    a, na = plane(0.0)
    b, nb = plane(0.004, seed=1)
    result = agreement(a, na, b, nb, 0.03)
    for side in ("a_to_b", "b_to_a"):
        assert abs(result[side]["median_percent"] - 0.4) < 1e-6
        assert result[side]["normals_within_30_deg"] == 1


def test_bending_closes_the_gap_and_fades_out():
    head, head_n = plane(0.0)
    body, body_n = plane(0.005, seed=1)
    body[:, 0] += 0.1  # overlaps only where x is 0.1..0.2
    q, moved = bend(body, body_n, head, head_n)
    assert np.abs(q[body[:, 0] < 0.17, 2]).max() < 0.0006
    assert moved[body[:, 0] > 0.29].max() < 0.65 * 0.005  # exp(-0.07^2 / (2 * 0.07^2)) = 0.61


def test_plane_normals_face_the_measured_side():
    p, n = plane(0.0)
    noisy = n + np.random.default_rng(0).normal(0, 0.5, n.shape)
    result = plane_normals(p, noisy)
    np.testing.assert_allclose(result, n, atol=1e-6)


def test_outline_of_a_ball(tmp_path):
    cameras = []
    for i in range(24):
        a = 2 * np.pi * i / 24
        back = np.array([np.sin(a), 0, np.cos(a)])
        right = np.array([np.cos(a), 0, -np.sin(a)])
        R = np.stack([right, -np.cross(back, right), -back])
        K = [[2000, 0, 200], [0, 2000, 200], [0, 0, 1]]
        t = (-R @ (back * 5)).tolist()
        cameras.append({"name": str(i), "size": [400, 400], "K": K, "R": R.tolist(), "t": t})
        y, x = np.mgrid[:200, :200] * 2 + 1 - 200
        parts = np.zeros((6, 200, 200), np.uint8)
        parts[0] = np.where(np.hypot(x, y) > 80, 255, 0)  # ball of radius 0.2 at distance 5
        np.savez(tmp_path / f"{i}.npz", parts=parts, step=2)
    json.dumps(cameras)
    points, normals, look = outline_points(cameras, tmp_path, -0.3, level=0.1)
    middle = np.abs(points[:, 1]) < 0.05
    radius = np.linalg.norm(points[middle], axis=1)
    assert abs(np.median(radius) - 0.2) < 0.008
    assert np.sum(points[middle] * normals[middle], 1).min() > 0
    assert look(np.array([[0.0, 0, 0]]))[0] < 0.05 and look(np.array([[0.28, 0, 0]]))[0] > 0.4
