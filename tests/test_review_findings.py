"""Regression tests for the six findings of the first external code review (docs/REVIEWS.md)."""

import csv
import json
import weakref

import numpy as np
import pytest
from PIL import Image

from portrait3d import media, selection
from portrait3d.cli import main
from portrait3d.config import SelectConfig, load_select_config
from portrait3d.errors import InvalidInputError
from portrait3d.media import probe_video, read_frames
from portrait3d.quality import FrameMetrics
from portrait3d.report import write_contact_sheet
from portrait3d.selection import Frame, run_select
from portrait3d.synthetic import encode, scene


def chosen_of(run):
    return json.loads((run.root / "selected.json").read_text())


def rows_of(run):
    with (run.root / "frames.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# 1. Manual frames must be streamed, not buffered for a whole view step.


@pytest.fixture
def live_frames(monkeypatch):
    """Count full-size frames alive at once while a video is being picked."""
    alive, peak = weakref.WeakSet(), []
    original = selection.read_frames

    class Tracked(np.ndarray):
        __hash__ = object.__hash__

    def tracked(path, info, size, indices=None):
        for index, pixels in original(path, info, size, indices):
            if size == (info.width, info.height) and indices is not None:
                pixels = pixels.view(Tracked)
                alive.add(pixels)
                peak.append(len(alive))
            yield index, pixels

    monkeypatch.setattr(selection, "read_frames", tracked)
    return peak


def test_including_a_whole_static_clip_does_not_buffer_it(tmp_path, live_frames):
    encode(tmp_path / "static.mp4", [scene(640, 360, 0.5)] * 40)
    config = SelectConfig(target_frames=5, include=("static.mp4",))
    run = run_select(tmp_path / "static.mp4", tmp_path / "out", config)
    chosen = chosen_of(run)
    assert [item["frame"] for item in chosen] == list(range(40))
    assert {item["reason"] for item in chosen} == {"manual"}
    assert max(live_frames) <= 4


def frame_at(index, verdict="usable", score=1.0):
    metrics = FrameMetrics(**dict.fromkeys(FrameMetrics.__dataclass_fields__, 0.0))
    return Frame("c.mp4", "c.mp4", "video", index, index / 30, metrics, 1.0, score, 0.0, verdict)


def test_unusable_manual_frames_keep_time_order_around_the_automatic_one(tmp_path, live_frames):
    """A step may mix rejected manual frames with candidates; the winner can be the last one."""
    sharp = scene(640, 360, 0.5)
    soft = np.asarray(Image.fromarray(sharp).resize((80, 45)).resize((640, 360)))
    encode(tmp_path / "c.mp4", [soft] * 29 + [sharp])
    source = selection.load_sources([("c.mp4", tmp_path / "c.mp4")], SelectConfig())[0]
    step = selection.ViewStep(
        [frame_at(i, "blurred") for i in range(1, 29)], [frame_at(0), frame_at(29)]
    )
    picked = [
        (f.index, why) for f, _, why in selection.pick_from_video(source, [step], SelectConfig())
    ]
    assert picked == [(i, "manual") for i in range(1, 29)] + [(29, "sharpest_in_view_step")]
    assert max(live_frames) <= 4
    assert all(f.full_focus is not None for f in step.candidates)


# 2. An excluded frame must not suppress an eligible equivalent.


@pytest.mark.parametrize("excluded, kept", [("a.png", "b.png"), ("b.png", "a.png")])
def test_excluding_a_still_keeps_its_twin(tmp_path, excluded, kept):
    folder = tmp_path / "in"
    folder.mkdir()
    for name in ("a.png", "b.png"):
        Image.fromarray(scene(1200, 1600, 0.3)).save(folder / name)
    run = run_select(folder, tmp_path / "out", SelectConfig(exclude=(excluded,)))
    assert [item["source"] for item in chosen_of(run)] == [kept]


def test_excluding_the_first_static_frame_keeps_a_later_one(tmp_path):
    encode(tmp_path / "s.mp4", [scene(640, 360, 0.5)] * 6)
    config = SelectConfig(target_frames=5, exclude=("s.mp4:0-1",))
    run = run_select(tmp_path / "s.mp4", tmp_path / "out", config)
    assert [item["frame"] for item in chosen_of(run)] == [2]
    assert [row["verdict"] for row in rows_of(run)][3:] == ["duplicate"] * 3


def test_exclusion_does_not_change_the_measured_view_path(clip, tmp_path):
    plain = run_select(clip.path, tmp_path / "a", SelectConfig(target_frames=8))
    config = SelectConfig(target_frames=8, exclude=("clip.mp4:4-9",))
    excluding = run_select(clip.path, tmp_path / "b", config)
    before, after = ([r["view_position"] for r in rows_of(run)] for run in (plain, excluding))
    assert before == after


# 3. Contact sheets must stay within the JPEG size limit.


@pytest.mark.parametrize("count, pages", [(1, 1), (1542, 1), (1543, 2)])
def test_contact_sheet_is_split_at_the_jpeg_limit(tmp_path, count, pages):
    Image.fromarray(scene(64, 36, 0.5)).save(tmp_path / "x.png")
    frames = [frame_at(i) for i in range(count)]
    for frame in frames:
        frame.image = "x.png"
    sheets = write_contact_sheet(tmp_path / "contact_sheet.jpg", tmp_path, frames)
    assert [p.name for p in sheets] == ["contact_sheet.jpg", "contact_sheet_002.jpg"][:pages]
    heights = []
    for sheet in sheets:
        with Image.open(sheet) as image:
            heights.append(image.height)
    assert sum(heights) == -(-count // 6) * 254 and max(heights) <= 65500


def test_every_contact_sheet_page_is_reported_and_hashed(clip, tmp_path, monkeypatch):
    monkeypatch.setattr("portrait3d.report.MAX_ROWS", 1)
    run = run_select(clip.path, tmp_path / "out", SelectConfig(target_frames=8))
    names = ["contact_sheet.jpg", "contact_sheet_002.jpg"]
    assert set(names) <= {item["path"] for item in run.manifest["outputs"]}
    page = (run.root / "report.html").read_text()
    assert all(f"src='{name}'" in page for name in names)


# 4. The frame list must not exceed the operating system's argument limit.


def test_very_long_selection_starts_ffmpeg(clip):
    """The short clip runs out of frames, which is only reported once FFmpeg has started."""
    info = probe_video(clip.path)
    size = (info.width, info.height)
    with pytest.raises(InvalidInputError, match="stopped early"):
        for _ in read_frames(clip.path, info, size, range(0, 200_000, 2)):
            pass


def test_bounded_selection_still_returns_only_the_requested_frames(clip, monkeypatch):
    monkeypatch.setattr(media, "MAX_RANGES", 2)
    info = probe_video(clip.path)
    size = (info.width, info.height)
    everything = dict(read_frames(clip.path, info, size))
    wanted = [1, 4, 5, 9, 16, 20, 23]
    got = dict(read_frames(clip.path, info, size, wanted))
    assert list(got) == wanted
    assert all(np.array_equal(got[i], everything[i]) for i in wanted)


# 5. Scores of a capture that changed while being read must never be reusable.


def test_scores_of_a_changed_input_are_not_kept(clip, tmp_path, monkeypatch):
    path = tmp_path / "clip.mp4"
    original = clip.path.read_bytes()
    path.write_bytes(original)
    score = selection.score_all
    config = SelectConfig(target_frames=8)

    def disturbed(*args):
        frames = score(*args)
        for frame in frames:
            frame.verdict = "blurred"  # what changed pixels could have produced
        path.write_bytes(original + b"\0")
        return frames

    with monkeypatch.context() as patch:
        patch.setattr(selection, "score_all", disturbed)
        with pytest.raises(InvalidInputError, match="changed while"):
            run_select(path, tmp_path / "out", config)
    path.write_bytes(original)
    resumed = run_select(path, tmp_path / "out", config, resume=True)
    clean = run_select(clip.path, tmp_path / "clean", config)
    assert [r["verdict"] for r in rows_of(resumed)] == [r["verdict"] for r in rows_of(clean)]


def test_an_input_that_disappears_is_an_input_error(clip, tmp_path, monkeypatch):
    path = tmp_path / "clip.mp4"
    path.write_bytes(clip.path.read_bytes())
    score = selection.score_all

    def removed(*args):
        frames = score(*args)
        path.unlink()
        return frames

    monkeypatch.setattr(selection, "score_all", removed)
    with pytest.raises(InvalidInputError, match="changed while"):
        run_select(path, tmp_path / "out", SelectConfig(target_frames=8))


# 6. A malformed select section is an input error, never a crash or silent defaults.


@pytest.mark.parametrize("value", ["42", "false", "0", "[]", "''", "text", "[a, b]"])
def test_select_section_must_be_a_mapping(clip, tmp_path, value):
    path = tmp_path / "c.yaml"
    path.write_text(f"select: {value}\n")
    with pytest.raises(InvalidInputError, match="select"):
        load_select_config(path, {})
    code = main(
        [
            "select",
            "--input",
            str(clip.path),
            "--output",
            str(tmp_path / "o"),
            "--config",
            str(path),
        ]
    )
    assert code == 3


@pytest.mark.parametrize("text", ["", "select:\n", "select: {}\n", "{}\n"])
def test_empty_config_still_means_defaults(tmp_path, text):
    path = tmp_path / "c.yaml"
    path.write_text(text)
    assert load_select_config(path, {}) == SelectConfig()
