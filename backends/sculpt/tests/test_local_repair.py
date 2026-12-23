import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from evaluate_v5 import NOZZLES, print_shape  # noqa: E402
from eyes import QUIET, REACH, STYLES, Eye, correct, height_of, read_patch  # noqa: E402
from geometry import edges_of, face_normals, refine, vertex_normals  # noqa: E402
from local_repair import add_eyes, repair_cheeks, repair_nose_tip, unfold  # noqa: E402
from quiet_eyes import add_quiet_eyes  # noqa: E402
from regions import REGIONS  # noqa: E402

MM = 250.0


def made_up_eye():
    """An invented eye in a face without eyelid edges, like the blurred result of stereo."""
    t = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    y = np.where(np.sin(t) > 0, 2.5, 1.5) * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 1.3
    outline = np.stack([6.4 * np.cos(t), y], 1)
    eye = Eye(np.zeros(3), np.eye(3), MM, outline, np.zeros((16, 3)), np.array([0.1, 1.0, 1.1]),
              3.0, depth=-4.3, height=1.3)  # fmt: skip
    axis = np.arange(-12, 12, 0.44)
    x, y = (v.ravel() for v in np.meshgrid(axis, axis))
    z = 0.9 + 1.5 * np.tanh(y / 3) - 0.012 * x**2 + 0.5 * np.exp(-(x**2 / 40 + (y - 1) ** 2 / 8))
    k = np.arange(len(x)).reshape(len(axis), -1)
    a, b, c, d = (m.ravel() for m in (k[:-1, :-1], k[:-1, 1:], k[1:, :-1], k[1:, 1:]))
    f = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    return eye, np.stack([x, y, z], 1) / MM, f


def edge_use(f):
    pairs = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    return np.unique(pairs, axis=0, return_counts=True)[1]


def test_refining_leaves_no_gaps_and_keeps_old_vertices():
    _, p, f = made_up_eye()
    q, g, parents = refine(p, f, lambda a, b: (np.abs((a + b) / 2)[:, :2] * MM < 4).all(1)
                           & (np.linalg.norm(a - b, axis=1) * MM > 0.15))  # fmt: skip
    assert len(q) > 2 * len(p) and np.array_equal(q[: len(p)], p)
    border = (edge_use(f) == 1).sum()
    use = edge_use(g)
    assert use.max() == 2 and (use == 1).sum() == border
    assert len(q) - len(edges_of(g)) + len(g) == len(p) - len(edges_of(f)) + len(f)
    assert (parents[len(p) :] < len(q)).all()
    # Same area and no triangle turned over.
    assert (vertex_normals(q, g)[:, 2] > 0).all()


@pytest.mark.parametrize("name", STYLES)
def test_eye_is_sculpted_in_place(name):
    eye, p, f = made_up_eye()
    q, g, _, made = add_eyes(p, f, [eye], STYLES[name], MM)
    x = eye.local(q)
    out = eye.outside(x[:, 0], x[:, 1])
    old = np.arange(len(q)) < len(p)
    assert np.array_equal(q[old & (out >= REACH)], p[out[: len(p)] >= REACH])
    assert (vertex_normals(q, g) @ [0, 0, 1] > 0).all()  # a height field cannot cut itself
    assert edge_use(g).max() == 2
    assert made[out < -0.3].min() > 0.99 and made[out > REACH].max() == 0
    # The eyelids stand above the eyeball, but the eye is not a deep hole.
    surface = height_of(eye, q, g)
    for side, low, high in ((1, 0.5, 1.8), (-1, 0.2, 1.0)):
        a = np.linspace(-2, 2, 9)
        half = eye.outline[np.sign(eye.outline[:, 1]) == side]
        b = np.array([half[np.abs(half[:, 0] - v).argmin(), 1] for v in a]) + 0.35 * side
        assert low < np.median(surface(a, b) - eye.ball(a, b)) < high


def test_engraving_has_the_planned_depth():
    eye, p, f = made_up_eye()
    height = {}
    for name in STYLES:
        q, g, _, _ = add_eyes(p, f, [eye], STYLES[name], MM)
        height[name] = height_of(eye, q, g)
    x, y = eye.iris[:2]
    ring = eye.iris_radius - 0.15
    pupil = height["v5a"](x, y) - height["v5b"](x, y)
    groove = height["v5a"](x + ring, y) - height["v5b"](x + ring, y)
    assert pupil == pytest.approx(0.4 + 0.1, abs=0.05) and groove == pytest.approx(0.2, abs=0.05)
    assert height["v5a"](x, y) - height["v5c"](x, y) > 0.8


def cheek():
    """Curved skin with bumps and dents, beside a strip of another region."""
    axis = np.arange(-20, 20, 0.45)
    x, y = (v.ravel() for v in np.meshgrid(axis, axis))
    plain = -(x**2 + y**2) / 90
    marks = 0 * x
    for a, b, h in ((-6, 3, 0.15), (5, -4, -0.12), (0, 8, 0.1), (-4, -9, -0.15)):
        marks += h * np.exp(-((x - a) ** 2 + (y - b) ** 2) / 3)
    k = np.arange(len(x)).reshape(len(axis), -1)
    a, b, c, d = (m.ravel() for m in (k[:-1, :-1], k[:-1, 1:], k[1:, :-1], k[1:, 1:]))
    f = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    return x, y, np.stack([x, y, plain], 1) / MM, np.stack([x, y, plain + marks], 1) / MM, f


def test_cheek_marks_go_and_the_rest_stays_bit_for_bit():
    x, y, plain, p, f = cheek()
    weights = np.zeros((len(p), 12))
    skin = np.hypot(x, y) < 15
    weights[skin, REGIONS.index("cheeks")] = 1
    weights[~skin, REGIONS.index("lips")] = 1
    marks = np.zeros((478, 3))
    marks[2, 1] = 30 / MM
    q, log = repair_cheeks(p, f, weights, marks, MM)
    assert np.array_equal(q[~skin], p[~skin])
    before, after = (np.abs((v - plain)[skin, 2]) * MM for v in (p, q))
    assert before.max() > 0.12 and after.max() < 0.04
    assert log[0]["6mm"]["dents"] + log[0]["6mm"]["bumps"] == 4
    assert log[-1]["6mm"]["dents"] + log[-1]["6mm"]["bumps"] == 0


def test_dent_in_the_nose_tip_is_filled_only_outwards():
    x, y, _, _, f = cheek()
    round_tip = -(x**2 + y**2) / 14
    p = np.stack([x, y, round_tip - 0.2 * np.exp(-((x - 0.6) ** 2 + y**2) / 1.2)], 1) / MM
    marks = np.zeros((478, 3))
    q, log = repair_nose_tip(p, f, marks, MM)
    far = np.linalg.norm(p, axis=1) * MM > 4
    assert np.array_equal(q[far], p[far]) and (q[:, 2] >= p[:, 2] - 1e-6).all()
    near = np.hypot(x, y) < 2
    assert np.abs(q[near, 2] * MM - round_tip[near]).max() < 0.08
    assert log[0]["2.5mm"]["dents"] == 1 and log[-1]["2.5mm"]["dents"] == 0


def test_folds_are_flattened_and_far_vertices_stay():
    eye, p, f = made_up_eye()
    x = p.copy()
    bent = np.hypot(p[:, 0] * MM - 3, p[:, 1] * MM - 2) < 0.7
    x[bent, 1] -= 1.2 / MM
    x[bent, 2] += 0.3 / MM
    assert (face_normals(x, f)[0][:, 2] < 0).any()
    q = unfold(x, f, eye)
    assert (face_normals(q, f)[0][:, 2] > 0).all()
    far = eye.outside(*(p[:, :2] * MM).T) > REACH
    assert np.array_equal(q[far], x[far])


def test_a_fine_nozzle_keeps_a_groove_and_a_coarse_one_blurs_a_narrow_slit():
    x = np.arange(-3, 3, 0.04)
    wide, slit = (np.tile(-0.3 * (np.abs(x) < w), (50, 1)) for w in (0.4, 0.1))
    line, layer = NOZZLES["0.4"]
    middle = len(x) // 2
    assert print_shape(wide, 0.04, line, layer)[20, middle] < -0.25
    coarse = print_shape(slit, 0.04, line, layer)[20, middle]
    assert print_shape(slit, 0.04, *NOZZLES["0.2"])[20, middle] < coarse - 0.05 < -0.05


@pytest.mark.parametrize("name", QUIET)
def test_quiet_eyes_leave_the_lids_alone_and_stay_shallow(name):
    eye, p, f = made_up_eye()
    q, g, parents, made = add_quiet_eyes(p, f, [eye], QUIET[name], MM)
    out = eye.outside(*(q[:, :2] * MM).T)
    old = np.arange(len(q)) < len(p)
    assert np.array_equal(q[old & (out >= 0)], p[out[: len(p)] >= 0])
    # New vertices outside the opening lie on the old triangles.
    new = np.flatnonzero(~old & (out > 0.01))
    before = height_of(eye, p, f)(*(q[new, :2] * MM).T)
    assert np.abs(q[new, 2] * MM - before).max() < 0.06 and made[new].max() == 0
    moved = q[:, 2] * MM - height_of(eye, p, f)(*(q[:, :2] * MM).T)
    assert np.nanmax(moved) < 0.4 and np.nanmin(moved) > -1.1  # nothing protrudes
    assert (vertex_normals(q, g)[:, 2] > 0).all() and edge_use(g).max() == 2


def test_quiet_iris_is_much_shallower_than_the_classical_one():
    eye, p, f = made_up_eye()
    plain = height_of(eye, *add_quiet_eyes(p, f, [eye], QUIET["v5d1"], MM)[:2])
    a = np.linspace(-6, 6, 400)
    for name, most in (("v5d2", 0.09), ("v5d3", 0.13)):
        cut = height_of(eye, *add_quiet_eyes(p, f, [eye], QUIET[name], MM)[:2])
        r = np.abs(a - eye.iris[0]) / eye.iris_radius
        ring = (plain(a, 0 * a + 0.9) - cut(a, 0 * a + 0.9))[(r > 0.7) & (r < 1.1)]
        assert 0.01 < ring.max() < most  # V5C cuts 0.40 mm here


def test_eyelids_and_iris_are_read_from_brightness():
    eye, _, _ = made_up_eye()
    x, y = np.meshgrid(np.arange(-9, 9, 0.05), np.arange(6, -6, -0.05))
    patch = np.full(x.shape, 200.0)
    inside = (y < 2.5 - 0.05 * x**2) & (y > -0.9 + 0.02 * x**2) & (np.abs(x) < 6)
    patch[inside] = 170
    r = np.hypot(x - 0.3, y - 1.3)
    patch[inside & (r < 2.9)] = 60
    patch[inside & (r < 0.9)] = 20
    seen = read_patch(patch, eye)
    assert seen["upper"] == pytest.approx(2.45, abs=0.15)
    assert seen["lower"] == pytest.approx(-0.9, abs=0.15)
    assert seen["iris_x"] == pytest.approx(0.3, abs=0.1)
    assert seen["half_width"] == pytest.approx(2.8, abs=0.2)
    assert np.ptp(correct(eye, seen).outline[:, 1]) < np.ptp(eye.outline[:, 1])
