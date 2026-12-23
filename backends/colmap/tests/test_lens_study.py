"""The study's own measurements must detect errors that are known to be there."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import lens
import pilot_lens_study as study
from test_lens import TRUE, halves, scene  # noqa: F401


@pytest.fixture
def split(scene):  # noqa: F811
    group = halves(scene)
    return scene, group, study.hold_out(scene, group, 0.3)


def test_held_out_evidence_is_not_in_the_fit(split):
    source, group, (drop, skip) = split
    assert drop and skip
    model = lens.rebuild(source, group, drop=drop, skip=skip)
    assert not skip & set(model.points3D)
    for i, image in drop:
        assert image not in {e.image_id for e in model.points3D[i].track.elements}


def test_errors_are_zero_for_the_truth(split):
    source, group, (drop, skip) = split
    model = lens.rebuild(source, group, drop=drop, skip=skip)
    assert np.nanmax(study.observation_errors(model, source, drop)) < 1e-6
    assert study.transfer_errors(model, source, group, skip)["a-b"].max() < 1e-4


def test_a_displaced_clip_is_detected_although_every_image_is_registered(split):
    """Each clip stays perfect by itself, and all images stay registered."""
    source, group, (_, skip) = split
    model = lens.rebuild(source, group)
    for image in model.images.values():
        if group[image.name] == "b":
            pose = image.cam_from_world()
            pose.translation = pose.translation + pose.rotation.matrix() @ [0.05, 0, 0]
            image.frame.set_cam_from_world(image.camera_id, pose)
    assert model.num_reg_images() == source.num_reg_images()
    assert np.median(study.transfer_errors(model, source, group, skip)["a-b"]) > 2


def test_a_wrong_lens_is_worse_on_held_out_observations(split, tmp_path):
    source, group, (drop, skip) = split
    log = lens.LensLog(tmp_path / "lens.json")
    errors = {}
    for factor in (1.0, 1.08):
        params = dict.fromkeys("ab", [TRUE[0] * factor, *TRUE[1:]])
        model = study.fit(source, group, params, "fixed", log, "x", drop=drop, skip=skip)
        errors[factor] = np.nanmedian(study.observation_errors(model, source, drop))
    assert errors[1.08] > errors[1.0] + 0.05


def test_shape_difference_ignores_similarity_and_finds_stretch():
    a = np.random.default_rng(0).normal(size=(500, 3))
    turn = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    same = study.shape_difference(a, 3 * a @ turn.T + 5)
    assert same["p95_percent_of_head"] < 1e-6 and same["stretch_between_axes_percent"] < 1e-6
    deep = study.shape_difference(a, a * [1, 1, 1.05])
    assert deep["stretch_between_axes_percent"] == pytest.approx(5, abs=0.6)
