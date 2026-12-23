import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

from geometry import edges_of, link_matrix  # noqa: E402
from regions import REGIONS  # noqa: E402
from sculpture import comb, face_strands, sculpt  # noqa: E402
from test_fairing import inner, sheet  # noqa: E402
from test_regions import ball  # noqa: E402


def test_combing_keeps_relief_across_and_removes_it_along():
    p, f = sheet(lambda x, y: 0 * x)
    strand = np.tile([0.0, 1, 0], (len(f), 1))
    ok = inner(p)
    for axis, low, high in ((0, 0.8, 1.0), (1, 0.0, 0.1)):
        wave = np.sin(2 * np.pi * p[:, axis] / 0.03)
        q = comb(p, f, wave, strand, 0.03, 0.001)
        assert low < np.polyfit(wave[ok], q[ok], 1)[0] < high


def test_unknown_strands_take_over_their_surroundings():
    p, f = sheet(lambda x, y: 0 * x, 80)
    t = np.array([0.6, 0.8, 0])
    tensor = np.tile(np.outer(t, t), (len(p), 1, 1))
    tensor[np.linalg.norm(p[:, :2] - 0.08, axis=1) < 0.03] = 0
    found = face_strands(p, f, tensor, link_matrix(len(p), edges_of(f)))
    found /= np.linalg.norm(found, axis=1, keepdims=True)
    assert np.abs(found @ t).min() > 0.99


def test_sculpting_leaves_the_face_alone_and_marks_what_it_invents():
    p, f = ball(0.1, 150, 300)
    face, back = p[:, 2] > 0.03, p[:, 2] < -0.03
    weights = np.zeros((len(p), 12), np.float32)
    weights[:, REGIONS.index("hair")] = 1
    weights[face] = 0
    weights[face, REGIONS.index("cheeks")] = 1
    v4a = {
        "f": f, "weights": weights, "ground": np.zeros(len(p), bool),
        "trust": np.where(back, 0.0, 1.0), "landmarks": np.array([[0.0, 0, 0.1]]),
    }  # fmt: skip
    tensor = np.tile(np.diag([0.0, 1, 0]), (len(p), 1, 1))
    q, artistic = sculpt(p, v4a, tensor, 250.0)
    moved = np.linalg.norm(q - p, axis=1) * 250
    assert moved[p[:, 2] > 0.045].max() < 0.03 and artistic[p[:, 2] > 0.045].max() < 0.01
    assert artistic[p[:, 2] < -0.06].min() > 0.9 and moved[back].max() < 2.5
    assert 0.05 < moved[back].mean()
    again, _ = sculpt(p, v4a, tensor, 250.0)
    np.testing.assert_allclose(again, q, atol=1e-9)
