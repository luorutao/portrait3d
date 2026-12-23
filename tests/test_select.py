import csv
import json

import numpy as np
import pytest
from PIL import Image

from portrait3d import selection
from portrait3d.config import SelectConfig, load_select_config
from portrait3d.demo import EXPECTED
from portrait3d.errors import InvalidInputError, OutputConflictError, QualityError
from portrait3d.selection import run_select
from portrait3d.synthetic import BLURRED, CLEAR, encode, read_index, scene

CONFIG = SelectConfig(target_frames=8)


def rows_of(run):
    with (run.root / "frames.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def chosen_of(run):
    return json.loads((run.root / "selected.json").read_text())


def output_hashes(run):
    return {o["path"]: o["sha256"] for o in run.manifest["outputs"] if o["path"] != "report.html"}


@pytest.fixture(scope="module")
def result(clip, tmp_path_factory):
    before = clip.path.read_bytes()
    run = run_select(clip.path, tmp_path_factory.mktemp("out") / "run", CONFIG)
    assert clip.path.read_bytes() == before
    return run


def test_every_defect_is_recognised(clip, result):
    for label, row in zip(clip.labels, rows_of(result), strict=True):
        assert row["verdict"] in EXPECTED[label], (row["frame"], label)


def test_clear_frames_rank_above_blurred_ones(clip, result):
    scores = {label: [] for label in clip.labels}
    for label, row in zip(clip.labels, rows_of(result), strict=True):
        scores[label].append(float(row["score"]))
    assert min(scores[CLEAR]) > max(scores[BLURRED])


def test_selected_images_are_the_right_frames_at_full_size(clip, result):
    chosen = chosen_of(result)
    assert len(chosen) >= 6
    for item in chosen:
        assert clip.labels[item["frame"]] == CLEAR
        assert item["timestamp_s"] == pytest.approx(item["frame"] / 30, abs=1e-3)
        with Image.open(result.root / item["image"]) as image:
            assert image.size == (clip.width, clip.height)
            assert read_index(np.asarray(image)) == item["frame"]


def test_every_frame_has_a_reason(result):
    assert all(row["reason"] for row in rows_of(result))


def test_manifest_is_complete(result):
    stored = json.loads((result.root / "manifest.json").read_text())
    assert stored["status"] == "complete"
    assert stored["config"]["target_frames"] == 8
    assert stored["peak_memory_mib"]["process"] > 0
    assert len(stored["inputs"][0]["sha256"]) == 64
    assert {"manifest", "log"}.isdisjoint(stored["outputs"][0])


def test_rerun_is_identical(clip, result, tmp_path):
    again = run_select(clip.path, tmp_path / "again", CONFIG)
    assert output_hashes(again) == output_hashes(result)
    assert again.fingerprint == result.fingerprint


def test_static_camera_does_not_fill_the_quota(tmp_path):
    rng = np.random.default_rng(0)
    base = scene(640, 360, 0.5).astype(int)
    noisy = [np.clip(base + rng.normal(0, 4, base.shape), 0, 255).astype(np.uint8)] * 1
    noisy += [np.clip(base + rng.normal(0, 4, base.shape), 0, 255).astype(np.uint8) for _ in "abcd"]
    encode(tmp_path / "static.mp4", noisy)
    run = run_select(tmp_path / "static.mp4", tmp_path / "out", SelectConfig(target_frames=5))
    assert run.manifest["summary"]["frames_selected"] == 1
    codes = {f["code"] for f in run.manifest["summary"]["findings"]}
    assert "little_view_change" in codes


def test_manual_rules(clip, result, tmp_path):
    automatic = [item["frame"] for item in chosen_of(result)]
    blurred = clip.labels.index(BLURRED)
    config = SelectConfig(
        target_frames=8,
        include=(f"clip.mp4:{blurred}",),
        exclude=(f"clip.mp4:{automatic[0]}", "clip.mp4:20-23"),
    )
    run = run_select(clip.path, tmp_path / "out", config)
    chosen = {item["frame"]: item["reason"] for item in chosen_of(run)}
    assert chosen[blurred] == "manual"
    assert automatic[0] not in chosen and max(chosen) < 20
    assert list(chosen) == sorted(chosen)


@pytest.mark.parametrize("rule", ["other.mp4:1", "clip.mp4:24", "clip.mp4:5-3", "clip.mp4:x"])
def test_bad_rules_are_errors(clip, tmp_path, rule):
    with pytest.raises(InvalidInputError):
        run_select(clip.path, tmp_path / "out", SelectConfig(include=(rule,)))


def test_conflicting_rules_are_errors(clip, tmp_path):
    config = SelectConfig(include=("clip.mp4:1",), exclude=("clip.mp4",))
    with pytest.raises(InvalidInputError, match="both"):
        run_select(clip.path, tmp_path / "out", config)


def test_mixed_folder(clip, tmp_path):
    folder = tmp_path / "capture"
    (folder / "closeups").mkdir(parents=True)
    (folder / "main.mp4").write_bytes(clip.path.read_bytes())
    for name, position in (("a.png", 0.1), ("same_as_a.png", 0.1), ("b.jpg", 0.8)):
        Image.fromarray(scene(1200, 1600, position)).save(folder / "closeups" / name, quality=95)
    (folder / "notes.txt").write_text("ignored")
    run = run_select(folder, tmp_path / "out", CONFIG)
    chosen = chosen_of(run)
    stills = [item for item in chosen if item["group"] == "stills:closeups"]
    assert len(stills) == 2
    assert {item["group"] for item in chosen} == {"stills:closeups", "main.mp4"}
    assert run.manifest["ignored_files"] == 1
    with Image.open(run.root / stills[0]["image"]) as image:
        assert image.size == (1200, 1600)


def test_existing_results_are_protected(clip, result, tmp_path):
    with pytest.raises(OutputConflictError):
        run_select(clip.path, result.root, CONFIG)
    with pytest.raises(OutputConflictError, match="changed since"):
        run_select(clip.path, result.root, SelectConfig(target_frames=9), resume=True)
    (tmp_path / "keep.txt").write_text("mine")
    with pytest.raises(OutputConflictError):
        run_select(clip.path, tmp_path, CONFIG, resume=True)
    assert run_select(clip.path, result.root, CONFIG, resume=True).reused


def test_output_inside_input_is_refused(clip):
    with pytest.raises(OutputConflictError):
        run_select(clip.path.parent, clip.path.parent / "out", CONFIG)


def test_altered_output_is_not_reused(clip, tmp_path):
    run = run_select(clip.path, tmp_path / "out", CONFIG)
    (run.root / "frames.csv").write_text("edited")
    with pytest.raises(OutputConflictError, match="frames.csv"):
        run_select(clip.path, run.root, CONFIG, resume=True)


def test_resume_after_interruption_skips_scoring(clip, result, tmp_path, monkeypatch):
    def stop(*_args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(selection, "choose_and_write", stop)
        with pytest.raises(KeyboardInterrupt):
            run_select(clip.path, tmp_path / "out", CONFIG)
    status = json.loads((tmp_path / "out" / "manifest.json").read_text())["status"]
    assert status == "interrupted"
    monkeypatch.setattr(selection, "score_all", stop)  # must not be needed again
    resumed = run_select(clip.path, tmp_path / "out", CONFIG, resume=True)
    assert output_hashes(resumed) == output_hashes(result)


def test_unusable_footage_fails_with_reason(tmp_path):
    white = [np.full((360, 640, 3), 255, np.uint8)] * 4
    encode(tmp_path / "white.mp4", white)
    with pytest.raises(QualityError):
        run_select(tmp_path / "white.mp4", tmp_path / "out", CONFIG)
    stored = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert stored["status"] == "failed"
    assert stored["summary"]["verdicts"] == {"clipped_highlights": 4}


def test_config_file_and_overrides(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("select:\n  target_frames: 20\n  duplicate_mad: 1.5\n")
    config = load_select_config(path, {"target_frames": 30, "roi": None})
    assert (config.target_frames, config.duplicate_mad) == (30, 1.5)
    path.write_text("select:\n  tarqet_frames: 20\n")
    with pytest.raises(InvalidInputError, match="tarqet_frames"):
        load_select_config(path, {})
