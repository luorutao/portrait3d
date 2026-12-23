import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from fairing import bilateral, fair, moving_planes, relax, taubin  # noqa: E402
from geometry import to_surface, vertex_normals  # noqa: E402
from variants import CREASE, VARIANTS  # noqa: E402

STEP = 0.002  # as on the real meshes: about half a millimetre in the print


def sheet(height, size=140):
    """Grid mesh of a height field over [0, size * STEP]^2, slightly irregular."""
    axis = np.arange(size) * STEP
    x, y = np.meshgrid(axis, axis)
    jitter = np.random.default_rng(1).uniform(-0.25, 0.25, (2, size, size)) * STEP
    x, y = x + jitter[0], y + jitter[1]
    p = np.stack([x, y, height(x, y)], -1).reshape(-1, 3)
    k = np.arange(size * size).reshape(size, size)
    a, b, c, d = (m.ravel() for m in (k[:-1, :-1], k[:-1, 1:], k[1:, :-1], k[1:, 1:]))
    return p, np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])


def skin(x, y):
    """Curved cheek with an eyelid-like fold, off centre so that it is not symmetric."""
    return -1.5 * ((x - 0.14) ** 2 + (y - 0.14) ** 2) - 0.004 * np.exp(
        -(((y - 0.18) / 0.005) ** 2) - ((x - 0.10) / 0.04) ** 2
    )


def bumps(p, size, width, seed=0):
    from scipy.ndimage import gaussian_filter

    side = int(np.sqrt(len(p)))
    noise = gaussian_filter(np.random.default_rng(seed).normal(size=(side, side)), width)
    return (noise / noise.std() * size).ravel()


def inner(p):
    return ((p[:, :2] > 0.03) & (p[:, :2] < 0.25)).all(1)


@pytest.fixture(scope="module")
def noisy():
    p, f = sheet(skin)
    dirty = p.copy()
    dirty[:, 2] += bumps(p, 0.0006, 1.5)
    return p, dirty, f


def error(q, truth):
    ok = inner(truth)
    return np.sqrt(np.mean((q[ok, 2] - skin(q[ok, 0], q[ok, 1])) ** 2))


def test_removes_bumps(noisy):
    truth, dirty, f = noisy
    q, d = fair(dirty, f, np.full(len(truth), 0.03), 0.003, keep=60)
    assert error(q, truth) < 0.6 * error(dirty, truth)


def test_eyelid_fold_survives_at_the_settings_used_for_eyes(noisy):
    truth, dirty, f = noisy
    widest = VARIANTS["v3-sculpture"]["wavelength"]["eyes"] / 246  # print mm to model units
    q, _ = fair(dirty, f, np.full(len(truth), widest), 0.003, keep=CREASE["eyes"])
    fold = (np.abs(truth[:, 1] - 0.18) < 0.002) & (np.abs(truth[:, 0] - 0.10) < 0.02)
    around = -1.5 * ((truth[fold, 0] - 0.14) ** 2 + (truth[fold, 1] - 0.14) ** 2)
    assert np.mean(around - q[fold, 2]) > 0.8 * np.mean(around - truth[fold, 2])


def test_no_worse_than_the_alternatives(noisy, capsys):
    truth, dirty, f = noisy
    results = {
        "fair": min(
            error(fair(dirty, f, np.full(len(truth), w), 0.003, keep=60)[0], truth)
            for w in (0.016, 0.022, 0.03)
        ),
        "taubin": min(error(taubin(dirty, f, k), truth) for k in (5, 10, 20, 40, 80)),
        "bilateral": min(
            error(bilateral(dirty, f, 0.004, a, k), truth) for a in (0.2, 0.4) for k in (5, 15, 30)
        ),
        "mls": min(error(moving_planes(dirty, f, w), truth) for w in (0.004, 0.006, 0.008)),
    }
    with capsys.disabled():
        print("\nRMS error:", {k: round(v * 1e4, 2) for k, v in results.items()},
              "before", round(error(dirty, truth) * 1e4, 2))  # fmt: skip
    assert results["fair"] < 1.1 * min(results.values())


def test_displacement_is_bounded(noisy):
    truth, dirty, f = noisy
    limit = np.where(truth[:, 0] < 0.14, 0.0002, 0.0008)
    q, d = fair(dirty, f, np.full(len(truth), 0.05), limit)
    assert (np.linalg.norm(q - dirty, axis=1) <= limit * (1 + 1e-9)).all()


def test_large_shape_does_not_shrink():
    p, f = sheet(lambda x, y: 0.03 * np.sin(x * 2 * np.pi / 0.14))
    q, d = fair(p, f, np.full(len(p), 0.02), 0.01)
    assert np.abs(d[inner(p)]).max() < 0.03 * 0.03


def test_asymmetry_survives():
    left = lambda x, y: 0.004 * np.exp(-(((x - 0.08) ** 2 + (y - 0.14) ** 2) / 0.02**2))  # noqa: E731
    right = lambda x, y: 0.006 * np.exp(-(((x - 0.20) ** 2 + (y - 0.14) ** 2) / 0.02**2))  # noqa: E731
    p, f = sheet(lambda x, y: left(x, y) + right(x, y))
    q, _ = fair(p, f, np.full(len(p), 0.02), 0.01)
    tops = [q[np.linalg.norm(p[:, :2] - [x, 0.14], axis=1) < 0.004, 2].mean() for x in (0.08, 0.20)]
    assert tops[1] / tops[0] == pytest.approx(1.5, rel=0.03)


def test_spike_goes_and_its_surroundings_stay():
    p, f = sheet(lambda x, y: 0 * x)
    dirty = p.copy()
    peak = np.linalg.norm(p[:, :2] - 0.14, axis=1) < 0.004
    dirty[peak, 2] += 0.012
    q, _ = fair(dirty, f, np.full(len(p), 0.03), 0.02, spike=0.002, rounds=4)
    assert q[peak, 2].max() < 0.25 * 0.012
    far = np.linalg.norm(p[:, :2] - 0.14, axis=1) > 0.04
    assert np.abs(q[far, 2]).max() < 2e-4


def test_unmeasured_surface_follows_its_surroundings():
    p, f = sheet(lambda x, y: 0 * x)
    gap = np.linalg.norm(p[:, :2] - 0.14, axis=1) < 0.04
    dirty = p.copy()
    dirty[:, 2] += np.where(gap, bumps(p, 0.002, 4), 0)
    q, _ = fair(dirty, f, np.full(len(p), 0.02), 0.02, trust=np.where(gap, 0.0, 1.0))
    assert np.std(q[gap, 2]) < 0.25 * np.std(dirty[gap, 2])


def test_strands_are_smoothed_along_but_clumps_stay():
    wave = 0.016
    p, f = sheet(lambda x, y: 0.001 * np.sin(2 * np.pi * x / wave))  # clumps run along y
    clump = p[:, 2].copy()
    dirty = p.copy()
    beads = 0.001 * np.sin(2 * np.pi * p[:, 1] / wave)
    dirty[:, 2] += beads
    strand = np.tile([0.0, 1.0, 0.0], (len(f), 1))
    width = np.full(len(p), 0.03)
    q, _ = fair(dirty, f, width, 0.01, strand=strand, across=np.full(len(f), 0.1))
    ok = inner(p)
    kept = np.polyfit(clump[ok], q[ok, 2], 1)[0]
    left = np.polyfit(beads[ok], q[ok, 2], 1)[0]
    assert kept > 0.75 and left < 0.35


def test_size_of_the_model_does_not_matter(noisy):
    truth, dirty, f = noisy
    a, _ = fair(dirty, f, np.full(len(truth), 0.02), 0.001, keep=60, spike=0.001)
    b, _ = fair(dirty * 250, f, np.full(len(truth), 5.0), 0.25, keep=60 / 250, spike=0.25)
    np.testing.assert_allclose(b / 250, a, atol=2e-6)


def test_relax_keeps_the_surface():
    p, f = sheet(skin)
    q = relax(p, f)
    assert to_surface(q, p, f)[0].max() < 1e-9
    assert np.sum(vertex_normals(q, f) * vertex_normals(p, f), 1)[inner(p)].min() > 0.95


def test_distance_is_to_triangles_not_corners():
    p = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    distance, where, _ = to_surface(
        np.array([[0.25, 0.25, 0.5], [2.0, 0, 0]]), p, np.array([[0, 1, 2]]), 1
    )
    np.testing.assert_allclose(distance, [0.5, 1.0])
    np.testing.assert_allclose(where[0], [0.25, 0.25, 0])
