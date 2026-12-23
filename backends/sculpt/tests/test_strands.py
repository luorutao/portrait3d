import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

from geometry import View  # noqa: E402
from strands import flow, measure  # noqa: E402


def test_flow_follows_stripes():
    y, x = np.mgrid[:80, :80]
    gray = 127 + 100 * np.sin((x * np.cos(0.5) + y * np.sin(0.5)) * 0.9)
    line, clear = flow(gray)
    expected = np.array([-np.sin(0.5), np.cos(0.5)])
    assert abs(line[40, 40] @ expected) > 0.995 and clear[40, 40] > 0.8


def test_direction_is_recovered_on_a_tilted_surface(tmp_path):
    """Stripes painted on a plane, seen from different sides, give the painted direction."""
    axis = np.linspace(-0.3, 0.3, 61)
    x, y = np.meshgrid(axis, axis)
    p = np.stack([x, y, 0.3 * x], -1).reshape(-1, 3)
    k = np.arange(61 * 61).reshape(61, 61)
    a, b, c, d = (m.ravel() for m in (k[:-1, :-1], k[:-1, 1:], k[1:, :-1], k[1:, 1:]))
    f = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    strand = np.array([1.0, 0.7, 0.3])  # lies in the plane z = 0.3 x
    strand /= np.linalg.norm(strand)
    normal = np.array([-0.3, 0, 1]) / np.linalg.norm([-0.3, 0, 1])
    side = np.cross(normal, strand)
    cameras = []
    for i, angle in enumerate((-0.5, -0.2, 0.1, 0.4, 0.6)):
        R0 = np.array(
            [[np.cos(angle), 0, -np.sin(angle)], [0, 1, 0], [np.sin(angle), 0, np.cos(angle)]]
        )
        R = np.diag([1.0, -1, -1]) @ R0
        t = np.array([0, 0, 1.5])
        K = np.array([[500.0, 0, 200], [0, 500, 200], [0, 0, 1]])
        v, u = np.mgrid[:400, :400]
        ray = np.stack([u + 0.5, v + 0.5, np.ones_like(u)], -1) @ np.linalg.inv(K).T @ R
        centre = -R.T @ t
        s = -(centre @ normal) / (ray @ normal)
        hit = centre + ray * s[..., None]
        cv2.imwrite(str(tmp_path / f"{i}.png"), 127 + 100 * np.sin(hit @ side * 250))
        cameras.append({"name": f"{i}.png", "size": [400, 400], "K": K, "R": R, "t": t})
    assert View(cameras[0]).visible(p, np.tile(normal, (len(p), 1)), f)[2].mean() > 0.9
    direction, agreement = measure(p, f, cameras, tmp_path, np.ones(len(p), bool))
    middle = (np.abs(p[:, :2]) < 0.2).all(1)
    assert np.median(np.abs(direction[middle] @ strand)) > 0.99
    assert np.median(agreement[middle]) > 0.8
