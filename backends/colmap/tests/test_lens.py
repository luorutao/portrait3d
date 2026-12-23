"""Synthetic CPU tests for lens locking and recording."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import lens

WRONG, TRUE = 1.06, [1280.0, 512.0, 384.0, 0.02]


@pytest.fixture
def scene():
    pycolmap.set_random_seed(0)
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs, options.num_cameras_per_rig, options.num_frames_per_rig = 1, 1, 12
    options.num_points3D = 200
    options.camera_model_id = pycolmap.CameraModelId.SIMPLE_RADIAL
    options.camera_params, options.camera_width, options.camera_height = TRUE, 1024, 768
    return pycolmap.synthesize_dataset(options)


def names(model):
    return sorted(i.name for i in model.images.values())


def halves(model):
    return {n: "ab"[k % 2] for k, n in enumerate(names(model))}


def disturbed(model):
    return lens.rebuild(model, params={"all": [TRUE[0] * WRONG, *TRUE[1:]]})


def test_library_defaults_would_change_the_lens(scene):
    """The reason for lens.py: untouched options refine focal length and distortion."""
    model = disturbed(scene)
    before = lens.snapshot(model)
    pycolmap.bundle_adjustment(model, pycolmap.BundleAdjustmentOptions())
    assert lens.snapshot(model) != before


def test_fixed_mode_keeps_every_parameter_and_records_it(scene, tmp_path):
    model = disturbed(scene)
    before = lens.snapshot(model)
    log = lens.LensLog(tmp_path / "lens.json")
    for step in range(3):
        log.adjust(model, "fixed", f"polish {step}")
    assert lens.snapshot(model) == before
    stored = json.loads((tmp_path / "lens.json").read_text())
    assert [r["step"] for r in stored] == ["polish 0", "polish 1", "polish 2"]
    assert all(r["before"] == r["after"] and not r["changed"] for r in stored)


def test_free_mode_recovers_the_lens_but_not_by_moving_the_principal_point(scene, tmp_path):
    model = disturbed(scene)
    log = lens.LensLog(tmp_path / "lens.json")
    for step in range(5):
        log.adjust(model, "free", f"polish {step}")
    focal, cx, cy, k = lens.snapshot(model)[1]
    assert focal == pytest.approx(TRUE[0], rel=2e-3) and k == pytest.approx(TRUE[3], abs=2e-3)
    assert (cx, cy) == (TRUE[1], TRUE[2])
    assert log.records[0]["changed"]


def test_a_changed_fixed_lens_is_recorded_and_refused(tmp_path):
    log = lens.LensLog(tmp_path / "lens.json")
    with pytest.raises(lens.LensChangedError):
        log.add("mapping", "fixed", {1: [100.0]}, {1: [100.1]})
    assert json.loads((tmp_path / "lens.json").read_text())[0]["changed"]


@pytest.mark.parametrize("mode", lens.MODES)
def test_all_solver_options_follow_the_mode(mode):
    free = mode == "free"
    ba, mapping = lens.adjustment_options(mode), lens.mapping_options(mode)
    assert ba.refine_focal_length is ba.refine_extra_params is free
    assert mapping.ba_refine_focal_length is mapping.ba_refine_extra_params is free
    assert mapping.mapper.abs_pose_refine_focal_length is free
    assert mapping.mapper.abs_pose_refine_extra_params is free
    assert not ba.refine_principal_point and not mapping.ba_refine_principal_point


def test_no_script_creates_solver_options_elsewhere():
    """Every bundle adjustment has to go through lens.py."""
    for path in Path(lens.__file__).parent.glob("*.py"):
        if path.name != "lens.py":
            text = path.read_text()
            for call in ("BundleAdjustmentOptions(", "IncrementalPipelineOptions(",
                         "pycolmap.bundle_adjustment("):  # fmt: skip
                assert call not in text, f"{path.name} uses {call}"


def test_rebuild_keeps_geometry_and_separates_sessions(scene):
    copy = lens.rebuild(scene, halves(scene))
    assert copy.num_reg_images() == scene.num_reg_images() and copy.num_cameras() == 2
    assert copy.num_points3D() == scene.num_points3D()
    assert copy.compute_mean_reprojection_error() == pytest.approx(0, abs=1e-6)


def test_per_session_lenses_are_recovered_separately(scene, tmp_path):
    group = halves(scene)
    start = {"a": [TRUE[0] * 1.03, *TRUE[1:]], "b": [TRUE[0] * 0.97, *TRUE[1:]]}
    model = lens.rebuild(scene, group, start)
    log = lens.LensLog(tmp_path / "lens.json")
    for step in range(5):
        log.adjust(model, "free", f"polish {step}")
    assert np.allclose([p[0] for p in lens.snapshot(model).values()], TRUE[0], rtol=2e-3)


def test_rebuild_leaves_out_requested_evidence(scene):
    point = next(iter(scene.points3D))
    other, item = next((i, p) for i, p in scene.points3D.items() if i != point)
    image = item.track.elements[0].image_id
    copy = lens.rebuild(scene, drop={(other, image)}, skip={point})
    assert point not in copy.points3D
    assert copy.points3D[other].track.length() == item.track.length() - 1


def test_incremental_mapping_in_fixed_mode_keeps_a_wrong_lens(tmp_path):
    """Covers the bundle adjustments and pose estimation inside the mapper."""
    pycolmap.set_random_seed(0)
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs, options.num_cameras_per_rig, options.num_frames_per_rig = 1, 1, 8
    options.num_points3D = 150
    options.camera_model_id = pycolmap.CameraModelId.SIMPLE_RADIAL
    options.camera_params, options.camera_width, options.camera_height = TRUE, 1024, 768
    path = tmp_path / "database.db"
    given = [TRUE[0] * 1.03, *TRUE[1:]]
    with pycolmap.Database.open(path) as database:
        pycolmap.synthesize_dataset(options, database)
        for camera in database.read_all_cameras():
            camera.params = np.array(given)
            database.update_camera(camera)
    lenses = {}
    for mode in lens.MODES:
        (tmp_path / mode).mkdir()
        models = pycolmap.incremental_mapping(
            path, tmp_path, tmp_path / mode, options=lens.mapping_options(mode)
        )
        best = max(models.values(), key=lambda m: m.num_reg_images())
        assert best.num_reg_images() >= 6
        lenses[mode] = lens.snapshot(best)[min(best.cameras)]
    assert lenses["fixed"] == given
    assert abs(lenses["free"][0] - TRUE[0]) < abs(given[0] - TRUE[0]) / 2


def dots(K, size, points):
    """An image with one bright disc per point, drawn with subpixel accuracy."""
    image = np.zeros((size[1], size[0]), np.float32)
    v, u = np.mgrid[0 : size[1], 0 : size[0]] + 0.5
    for q in points @ K.T:
        image += np.exp(-((u - q[0] / q[2]) ** 2 + (v - q[1] / q[2]) ** 2) / (2 * 6**2))
    return image


def centroid(image):
    v, u = np.mgrid[0 : image.shape[0], 0 : image.shape[1]] + 0.5
    return np.array([(u * image).sum(), (v * image).sum()]) / image.sum()


@pytest.mark.parametrize("clockwise", [0, 90, 180, 270])
def test_intrinsics_follow_rotation_crop_and_resize(clockwise):
    """Compares predicted positions with where the pixels really go."""
    K = np.array([[500.0, 0, 210], [0, 480, 120], [0, 0, 1]])  # off-centre on purpose
    point = np.array([[0.06, -0.03, 1.0]])
    image = dots(K, (400, 260), point)
    turned = np.rot90(image, -clockwise // 90).copy()
    L, size = lens.turn_matrix(K, 400, 260, clockwise)
    assert size == turned.shape[::-1]
    angle = np.radians(clockwise)
    spin = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    where = L @ (spin @ point[0])
    left, top = int(where[0]) - 63, int(where[1]) - 49  # keeps the disc inside, off centre
    cut = turned[top : top + 100, left : left + 120]
    small = cv2.resize(cut, (72, 45), interpolation=cv2.INTER_AREA)
    q = lens.crop_matrix(L, left, top, 72 / 120, 45 / 100) @ (spin @ point[0])
    assert np.allclose(q[:2] / q[2], centroid(small), atol=0.03)
