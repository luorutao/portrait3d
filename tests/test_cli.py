import json
from pathlib import Path

import pytest

from portrait3d import doctor
from portrait3d.cli import main
from portrait3d.config import SelectConfig, load_select_config

ROOT = Path(__file__).resolve().parents[1]


def test_demo_passes(tmp_path, capsys):
    assert main(["demo", "--output", str(tmp_path / "demo")]) == 0
    assert "FAIL" not in capsys.readouterr().out
    assert main(["demo", "--output", str(tmp_path / "demo")]) == 5


def test_select_and_exit_codes(clip, tmp_path, capsys):
    out = str(tmp_path / "out")
    assert main(["select", "--input", str(clip.path), "--output", out, "--target", "6"]) == 0
    assert "Selected 6 of 24" in capsys.readouterr().out
    missing = ["select", "--input", str(tmp_path / "none.mov"), "--output", str(tmp_path / "x")]
    assert main(missing) == 3
    assert not (tmp_path / "x").exists()
    bad_roi = ["select", "--input", str(clip.path), "--output", str(tmp_path / "x"), "--roi"]
    assert main([*bad_roi, "0.5,0.5,0.9,0.9"]) == 3
    with pytest.raises(SystemExit) as usage:
        main(["select"])
    assert usage.value.code == 2


def test_missing_ffmpeg_is_reported(clip, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    out = str(tmp_path / "out")
    assert main(["select", "--input", str(clip.path), "--output", out]) == 4


def test_doctor_reports_absent_tools_as_absent(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path))
    doctor.ffmpeg_filters.cache_clear()
    try:
        assert main(["doctor", "--json"]) == 1
    finally:
        doctor.ffmpeg_filters.cache_clear()
    report = json.loads(capsys.readouterr().out)
    assert report["gpu"]["devices"] == []
    assert report["gpu"]["driver_max_cuda"] is None
    assert report["tools"]["ffmpeg"] is None
    assert report["tools"]["colmap_cuda"] is None


def test_sample_config_matches_the_defaults():
    assert load_select_config(ROOT / "configs" / "select.yaml", {}) == SelectConfig()
