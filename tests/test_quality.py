import cv2
import numpy as np
import pytest

from portrait3d.config import Roi
from portrait3d.quality import ViewChange, measure, proxy_size, subject_weights, thumbnail
from portrait3d.synthetic import scene

SIZE = (640, 360)
WEIGHTS = subject_weights(*SIZE, None)


def test_more_blur_means_less_focus():
    image = scene(*SIZE, 0.5)
    results = [measure(image, WEIGHTS)]
    results += [measure(cv2.GaussianBlur(image, (0, 0), s), WEIGHTS) for s in (1, 2, 4)]
    assert [r.focus for r in results] == sorted((r.focus for r in results), reverse=True)
    assert [r.blur for r in results] == sorted(r.blur for r in results)


def test_sharp_background_does_not_hide_a_soft_subject():
    sharp = scene(*SIZE, 0.5)
    soft = cv2.GaussianBlur(sharp, (0, 0), 4)
    centre = np.zeros((360, 640, 1), np.uint8)
    cv2.ellipse(centre, (320, 180), (200, 150), 0, 0, 360, 1, -1)
    background_sharp = np.where(centre, soft, sharp)
    subject_sharp = np.where(centre, sharp, soft)
    a, b = measure(background_sharp, WEIGHTS), measure(subject_sharp, WEIGHTS)
    assert a.focus < 0.3 * b.focus
    assert a.background_focus > b.background_focus


def test_roi_limits_the_measurement():
    image = scene(*SIZE, 0.5)
    image[:, 320:] = 255
    left = subject_weights(*SIZE, Roi(x=0, y=0, width=0.4, height=1))
    right = subject_weights(*SIZE, Roi(x=0.6, y=0, width=0.4, height=1))
    assert measure(image, left).clipped_highlights < 0.01
    assert measure(image, right).clipped_highlights == pytest.approx(1)


def test_motion_blur_has_a_direction():
    image = scene(*SIZE, 0.5)
    moved, defocused = cv2.blur(image, (21, 1)), cv2.GaussianBlur(image, (0, 0), 5)
    assert measure(moved, WEIGHTS).streak > measure(defocused, WEIGHTS).streak + 0.3


def test_flat_image_is_finite():
    metrics = measure(np.full((360, 640, 3), 128, np.uint8), WEIGHTS)
    assert (metrics.focus, metrics.blur) == (0.0, 1.0)


def test_view_change_measures_known_shift():
    big = scene(700, 360, 0.5)
    a, b = big[:, :640].copy(), big[:, 16:656].copy()
    assert ViewChange()(thumbnail(a), thumbnail(b)) == pytest.approx(16 / 640, rel=0.15)


def test_proxy_never_enlarges():
    assert proxy_size(320, 200, 960) == (320, 200)
    assert proxy_size(2160, 3840, 960) == (540, 960)
