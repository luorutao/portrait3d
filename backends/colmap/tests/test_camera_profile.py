import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(ROOT / "backends/colmap"))
import camera_profile as cp  # noqa: E402

PROFILE = yaml.safe_load((ROOT / "configs/cameras/iphone-14-pro-max.yaml").read_text())
MODE = PROFILE["capture_modes"]["uhd-30-portrait-1x"]
VIDEO = {
    "lens": "iPhone 14 Pro Max back triple camera 6.86mm f/1.78", "stored_width": 3840,
    "stored_height": 2160, "rotation_degrees": 90, "equivalent_focal_length_mm": 24,
}  # fmt: skip


def test_nominal_values_give_the_shortest_focal_length():
    nominal = PROFILE["main_camera"]["nominal"]
    width_mm = nominal["sensor_pixels"][0] * nominal["pixel_pitch_um"] / 1000
    full_width = nominal["focal_length_mm"] / width_mm * MODE["match"]["height"]
    assert MODE["shortest_possible_focal_px"] == pytest.approx(full_width, abs=2)
    assert MODE["electronic_crop_factor"] == pytest.approx(MODE["prior"][0] / full_width, abs=0.01)


def test_mode_is_only_chosen_for_an_exact_match():
    assert cp.choose_mode(PROFILE, VIDEO) == "uhd-30-portrait-1x"
    for change in ({"lens": "other"}, {"rotation_degrees": 0}, {"stored_width": 1920},
                   {"equivalent_focal_length_mm": 48}):  # fmt: skip
        assert cp.choose_mode(PROFILE, VIDEO | change) is None


def test_plausibility():
    assert cp.problems(MODE, MODE["prior"]) == []
    assert any("distortion" in p for p in cp.problems(MODE, [3238, 1080, 1920, 0.121]))
    assert any("implausible" in p for p in cp.problems(MODE, [2400, 1080, 1920, 0]))


def test_private_tags_are_not_on_the_allow_list():
    text = " ".join(cp.TAGS).lower()
    assert not any(k in text for k in ("gps", "location", "serial", "identifier", "owner"))
