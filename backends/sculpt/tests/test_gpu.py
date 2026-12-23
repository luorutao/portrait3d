import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

import fairing  # noqa: E402
import gpu  # noqa: E402
from defects import patch_height  # noqa: E402
from geometry import edges_of, link_matrix, spread  # noqa: E402
from solid import distance_to  # noqa: E402
from test_fairing import sheet, skin  # noqa: E402


@pytest.mark.skipif(not gpu.READY, reason="no graphics card")
def test_card_and_processor_agree(monkeypatch):
    p, f = sheet(skin, 120)
    p[:, 2] += np.random.default_rng(0).normal(0, 0.0003, len(p))
    systems = []
    solve = fairing.solve
    monkeypatch.setattr(fairing, "solve", lambda A, b, x: systems.append((A, b)) or solve(A, b, x))
    fairing.fair(p, f, np.full(len(p), 0.02), 0.01, rounds=1)
    A, b = systems[0]
    slow = solve(A, b, None, 1e-9, 50000)
    fast = gpu.solve(A, b, np.zeros(len(b)), 1e-9, 50000)
    assert np.abs(slow).max() > 1e-4 and np.abs(fast - slow).max() < 1e-9


@pytest.mark.skipif(not gpu.READY, reason="no graphics card")
def test_fits_and_distances_agree(monkeypatch):
    p, f = sheet(skin, 120)
    p[:, 2] += np.random.default_rng(0).normal(0, 0.0003, len(p))
    n = np.tile([0.0, 0, 1], (len(p), 1))
    solid = np.zeros((40, 50, 60), bool)
    solid[10:20, 15:30, 20:50] = True
    p2, f2 = sheet(skin, 160)
    link = link_matrix(len(p2), edges_of(f2))
    field = np.sin(p2 * 300)
    fast = patch_height(p, n, p, 0.012), distance_to(solid), spread(field, link, 30)
    monkeypatch.setattr(gpu, "READY", False)
    slow = patch_height(p, n, p, 0.012), distance_to(solid), spread(field, link, 30)
    np.testing.assert_allclose(fast[2], slow[2], atol=1e-12)
    assert np.abs(slow[0]).max() > 1e-4 and np.abs(fast[0] - slow[0]).max() < 1e-7
    np.testing.assert_allclose(fast[1], slow[1], atol=1e-4)
