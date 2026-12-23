import numpy as np
import pytest
from print_file import (
    arrays,
    centre_of_mass,
    check,
    close_bottom,
    crossing_triangles,
    export,
    flatten,
    islands,
    read_3mf,
    read_stl,
    relax_folds,
    rim,
    tipping_margin,
    to_solid,
    upright,
    write_stl,
)  # fmt: skip


def dome(n=40, radius=30.0, lean=0.0):
    """An open half ball whose lower edge is a wavy ring, like the underside of a bust."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    t = np.linspace(0.02, 1, n // 2) * np.pi / 2
    ring = [
        np.stack([np.cos(a) * np.sin(v), np.sin(a) * np.sin(v), 0 * a + np.cos(v)], 1) for v in t
    ]
    p = np.concatenate([[[0, 0, 1.0]], *ring]) * radius
    p[-n:, 2] += 1.5 * np.sin(3 * a)
    p[:, 1] += lean * p[:, 2]
    f = [[0, 1 + i, 1 + (i + 1) % n] for i in range(n)]
    for k in range(len(t) - 1):
        for i in range(n):
            b, c = 1 + k * n + i, 1 + k * n + (i + 1) % n
            f += [[b, b + n, c], [c, b + n, c + n]]
    return p, np.array(f)


def test_open_mesh_becomes_a_solid_with_a_flat_bottom():
    p, f = dome()
    assert len(rim(f)) == 40
    whole, cut, share = flatten(close_bottom(p, f))
    q, g = arrays(whole)
    result = check(whole)
    assert 0 < cut < 5 and share >= 0.97
    assert result["parts"] == 1 and result["edges_not_shared_by_two"] == 0
    assert result["crossing_triangles"] == 0 and whole.volume() > 0
    assert tipping_margin(q, g) > 15 and not islands(q, g)


def test_two_openings_are_rejected():
    p, f = dome()
    with pytest.raises(ValueError):
        rim(f[1:])
    with pytest.raises(ValueError):
        to_solid(p, f)


def test_files_keep_shape_size_and_unit(tmp_path):
    solid = close_bottom(*dome())
    result = export(solid, tmp_path / "x", "Test", "A note")
    assert set(result) == {"x.stl", "x.3mf"} and all(r["closed"] for r in result.values())
    p, _ = arrays(solid)
    for q, *_ in (read_stl(tmp_path / "x.stl"), read_3mf(tmp_path / "x.3mf")):
        assert np.allclose(np.ptp(q, axis=0), np.ptp(p, axis=0), atol=1e-3)
    assert read_3mf(tmp_path / "x.3mf")[2] == "millimeter"


def test_a_damaged_file_is_not_a_solid(tmp_path):
    p, f = arrays(close_bottom(*dome()))
    write_stl(tmp_path / "broken.stl", p, f[5:])
    with pytest.raises(ValueError):
        to_solid(*read_stl(tmp_path / "broken.stl"))


def test_crossings_are_found_for_small_and_large_triangles_and_relaxed():
    p, f = dome()
    assert not crossing_triangles(p, f).any()
    # One point pushed far through the opposite wall, seen by small and by large boxes.
    q = p.copy()
    q[300] = 1.4 * p[320]
    for small in (0.5, 2.0, 100.0):
        assert crossing_triangles(q, f, small).any()
    q = p.copy()
    q[300] = 1.02 * p[305]  # a small fold
    assert crossing_triangles(q, f).any()
    fixed, history = relax_folds(q, f)
    assert history[-1] == 0
    far = np.linalg.norm(p - p[300], axis=1) > 25
    assert np.array_equal(fixed[far], q[far]) and np.array_equal(fixed[rim(f)], q[rim(f)])


def test_crossings_agree_with_an_independent_method():
    p, f = dome(24)
    p = p + np.random.default_rng(0).normal(0, 1, p.shape)
    corner = p[f]

    def volume(a, b, c, d):
        return np.einsum("...i,...i", np.cross(b - a, c - a), d - a)

    expected = np.zeros(len(f), bool)
    x, y, z = corner[:, 0], corner[:, 1], corner[:, 2]
    for i, own in enumerate(f):
        for u, v in ((own[0], own[1]), (own[1], own[2]), (own[2], own[0])):
            apart = ~((f == u) | (f == v)).any(1) & (np.isin(f, own).sum(1) < 2)
            sides = volume(x, y, z, p[u]) * volume(x, y, z, p[v]) < 0
            turn = np.stack([volume(p[u], p[v], *e) for e in ((x, y), (y, z), (z, x))])
            hit = apart & sides & ((turn > 0).all(0) | (turn < 0).all(0))
            expected |= hit
            expected[i] |= hit.any()
    assert 20 < expected.sum() < len(f)
    assert np.array_equal(crossing_triangles(p, f), expected)


def test_axes_and_islands():
    p = np.array([[0.0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]])
    q = upright(p, 10)
    assert q[1, 2] == pytest.approx(10) and q[2, 1] < q[0, 1]  # up is z, front is -y
    box = lambda c: np.array([[x, y, z] for x in (0, 9) for y in (0, 9) for z in (0, 9)]) + c  # noqa: E731
    from scipy.spatial import ConvexHull

    a = box([0.0, 0, 0])
    hull = ConvexHull(a)
    g = hull.simplices.copy()
    side = np.cross(a[g[:, 1]] - a[g[:, 0]], a[g[:, 2]] - a[g[:, 0]])
    inward = (side * hull.equations[:, :3]).sum(1) < 0
    g[inward] = g[inward][:, ::-1]
    assert centre_of_mass(a, g) == pytest.approx([4.5] * 3)
    two = np.concatenate([a, box([20.0, 0, 5])])
    assert len(islands(two, np.concatenate([g, g + 8]))) == 1
    assert not islands(a, g)
