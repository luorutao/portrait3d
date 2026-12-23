"""The `select` stage: choose sharp, well exposed, distinct frames and explain each choice.

1. Measure every frame on an inexpensive proxy and record a verdict.
2. Divide each clip into equal steps of apparent view change, not of time.
3. In every step, re-measure the best candidates at original resolution and keep the sharpest.
"""

from __future__ import annotations

import csv
import statistics
from collections import Counter
from collections.abc import Collection, Iterator
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pi_heif
import PIL

from portrait3d import __version__
from portrait3d.config import SelectConfig
from portrait3d.errors import InvalidInputError, OutputConflictError, QualityError
from portrait3d.manifest import Run, fingerprint, sha256_file, write_json
from portrait3d.media import (
    STILL_SUFFIXES,
    VIDEO_SUFFIXES,
    VideoInfo,
    color_conversion,
    ffmpeg_version,
    probe_video,
    read_frames,
    read_still,
    write_png,
)
from portrait3d.quality import (
    FrameMetrics,
    ViewChange,
    mean_difference,
    measure,
    proxy_size,
    subject_weights,
    thumbnail,
)
from portrait3d.report import write_contact_sheet, write_html

# Raise when scoring or selection behaviour changes, so that old runs are not resumed.
ALGORITHM_VERSION = 1
CONVENTIONS = {
    "pixels": "upright, origin at top-left, x right, y down",
    "timestamps": "container presentation time in seconds",
}
# Renamed once: older checkpoints were saved before checking that the inputs had not changed.
SCORES_NAME = "scores.v2.checkpoint.json"
# Part of the fingerprint only for runs with exclusions, so that all other runs stay reusable.
EXCLUSION_RULE = "excluded frames are never duplicate representatives"

GUIDANCE = {
    "hdr_source": "HDR was tone mapped to 8-bit. Turn off HDR Video in the camera settings.",
    "colour_matrix_assumed": "The clip has no colour matrix tag, so BT.709 was assumed.",
    "low_resolution": "The short side is under 1080 px. Record in 4K, or move closer.",
    "many_blurred": "Over a quarter of the frames are blurred. Move more slowly, add diffuse "
    "light, and use a shutter of 1/120 s or faster.",
    "many_clipped": "Over a quarter of the frames are clipped. Lock exposure on the face and "
    "lower it slightly.",
    "soft_overall": "Even the selected frames look soft at full size. Check the lens, the focus "
    "lock and the distance to the subject.",
    "little_view_change": "The view hardly changes. Walk around the subject; do not pan in place.",
    "brightness_drift": "Subject brightness varies strongly. Lock exposure and white balance and "
    "use even light. Some variation is normal when circling a subject.",
    "long_capture": "The clip is over 60 s. The subject may have moved; use shorter passes.",
    "frame_gaps": "The clip has gaps between frames. Close other apps and check free storage.",
    "view_jumps": "The view changes abruptly in places. Record one continuous, slow pass.",
}


@dataclass
class Source:
    name: str  # path relative to the input, used in include/exclude rules
    path: Path
    kind: str  # "video" or "still"
    group: str
    sha256: str
    info: dict[str, Any]
    video: VideoInfo | None = None


@dataclass
class Frame:
    source: str
    group: str
    kind: str
    index: int
    timestamp_s: float | None
    metrics: FrameMetrics
    focus_ratio: float = 0.0
    score: float = 0.0
    view_position: float = 0.0
    verdict: str = "usable"
    selected: bool = False
    reason: str = ""
    full_focus: float | None = None
    full_blur: float | None = None
    image: str | None = None

    @property
    def key(self) -> tuple[str, int]:
        return self.source, self.index


# --- Inputs -------------------------------------------------------------------------------


def discover(input_path: Path) -> tuple[list[tuple[str, Path]], int]:
    """Return supported files in a stable order, and the number of other files."""
    if input_path.is_file():
        if input_path.suffix.lower() not in VIDEO_SUFFIXES | STILL_SUFFIXES:
            raise InvalidInputError(f"Unsupported file type: {input_path.suffix or 'none'}")
        return [(input_path.name, input_path)], 0
    if not input_path.is_dir():
        raise InvalidInputError(f"Input does not exist: {input_path}")
    found, ignored = [], 0
    for path in sorted(input_path.rglob("*")):
        relative = path.relative_to(input_path)
        if not path.is_file() or any(part.startswith(".") for part in relative.parts):
            continue
        if path.suffix.lower() in VIDEO_SUFFIXES | STILL_SUFFIXES:
            found.append((relative.as_posix(), path))
        else:
            ignored += 1
    if not found:
        raise InvalidInputError(f"No supported videos or images in {input_path}")
    return found, ignored


def load_sources(files: list[tuple[str, Path]], config: SelectConfig) -> list[Source]:
    sources = []
    for name, path in files:
        digest = sha256_file(path)
        if path.suffix.lower() in VIDEO_SUFFIXES:
            video = probe_video(path)
            if video.hdr and config.hdr_policy == "error":
                raise InvalidInputError(f"{name} is {video.hdr} HDR and hdr_policy is 'error'")
            info = {**video.describe(), "colour_conversion": color_conversion(video)}
            sources.append(Source(name, path, "video", name, digest, info, video))
        else:
            parent = Path(name).parent.as_posix()
            info = read_still(path).description
            sources.append(Source(name, path, "still", f"stills:{parent}", digest, info))
    return sources


def parse_rules(rules: tuple[str, ...], sources: list[Source]) -> set[tuple[str, int]]:
    """Expand include/exclude rules into frame keys. Unknown files or frames are errors."""
    by_name = {source.name: source for source in sources}
    keys: set[tuple[str, int]] = set()
    for rule in rules:
        if rule in by_name:
            source = by_name[rule]
            count = len(source.video.timestamps_s) if source.video else 1
            keys.update((rule, i) for i in range(count))
            continue
        name, _, span = rule.rpartition(":")
        source = by_name.get(name)
        if source is None:
            raise InvalidInputError(f"Rule '{rule}' does not match an input file")
        first, dash, last = span.partition("-")
        if not first.isdigit() or (dash and not last.isdigit()):
            raise InvalidInputError(f"Rule '{rule}' must end in a frame number or a range")
        start, stop = int(first), int(last if dash else first)
        count = len(source.video.timestamps_s) if source.video else 1
        if start > stop or stop >= count:
            raise InvalidInputError(f"Rule '{rule}' is outside frames 0-{count - 1}")
        keys.update((name, i) for i in range(start, stop + 1))
    return keys


# --- Scoring ------------------------------------------------------------------------------


def _judge(frame: Frame, config: SelectConfig, min_ratio: float, usual_streak: float) -> None:
    m = frame.metrics
    exposure = 1.0 - 0.5 * min(
        1.0,
        m.clipped_highlights / max(config.max_clipped_highlights, 1e-6)
        + m.clipped_shadows / max(config.max_clipped_shadows, 1e-6),
    )
    frame.score = min(frame.focus_ratio, 1.25) * exposure
    if m.clipped_highlights > config.max_clipped_highlights:
        frame.verdict = "clipped_highlights"
    elif m.clipped_shadows > config.max_clipped_shadows:
        frame.verdict = "clipped_shadows"
    elif frame.focus_ratio < min_ratio:
        frame.verdict = "motion_blur" if m.streak - usual_streak > 0.2 else "blurred"


def _well_exposed(frame: Frame, config: SelectConfig) -> bool:
    return (
        frame.metrics.clipped_highlights <= config.max_clipped_highlights
        and frame.metrics.clipped_shadows <= config.max_clipped_shadows
    )


def score_video(
    source: Source, config: SelectConfig, excluded: Collection[tuple[str, int]] = ()
) -> list[Frame]:
    video = source.video
    assert video is not None
    size = proxy_size(video.width, video.height, config.proxy_long_edge)
    weights = subject_weights(*size, config.roi)
    frames, thumbs = [], []
    for index, rgb in read_frames(source.path, video, size):
        frames.append(
            Frame(
                source.name, source.group, "video", index, video.timestamps_s[index],
                measure(rgb, weights),
            )
        )  # fmt: skip
        thumbs.append(thumbnail(rgb))

    # Compare sharpness only with well exposed neighbours: clipping creates or hides edges.
    stamps = np.array(video.timestamps_s)
    focus = np.array([f.metrics.focus for f in frames])
    streak = np.array([f.metrics.streak for f in frames])
    exposed = np.array([_well_exposed(f, config) for f in frames])
    for i, frame in enumerate(frames):
        near = np.abs(stamps - stamps[i]) <= config.focus_window_s
        if (near & exposed).any():
            near &= exposed
        reference = float(np.percentile(focus[near], 75))
        frame.focus_ratio = float(focus[i]) / reference if reference > 1e-9 else 0.0
        _judge(frame, config, config.focus_min_ratio, float(np.median(streak[near])))

    def same(a: int | None, b: int) -> bool:
        return a is not None and mean_difference(thumbs[a], thumbs[b]) < config.duplicate_mad

    # Excluded frames still show how the view moved, but cannot stand in for a frame that may be
    # selected. Without exclusions, `kept` and `representative` are always the same frame.
    view_change = ViewChange()
    kept: int | None = None
    representative: int | None = None
    position = 0.0
    for i, frame in enumerate(frames):
        if frame.verdict == "usable":
            eligible = frame.key not in excluded
            if not same(kept, i):
                if kept is not None:
                    position += view_change(thumbs[kept], thumbs[i])
                kept = i
                if eligible:
                    representative = i
            elif eligible and kept != representative and not same(representative, i):
                representative = i
            else:
                frame.verdict = "duplicate"
        frame.view_position = position
    return frames


def score_stills(
    sources: list[Source], config: SelectConfig, excluded: Collection[tuple[str, int]] = ()
) -> list[Frame]:
    """Score one group. Stills are deliberate photographs, so all distinct good ones are kept."""
    frames, thumbs = [], []
    for source in sources:
        pixels = read_still(source.path).pixels
        size = proxy_size(pixels.shape[1], pixels.shape[0], config.proxy_long_edge)
        proxy = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
        metrics = measure(proxy, subject_weights(*size, config.roi))
        frames.append(Frame(source.name, source.group, "still", 0, None, metrics))
        thumbs.append(thumbnail(proxy))
    exposed = [f for f in frames if _well_exposed(f, config)] or frames
    reference = statistics.median(f.metrics.focus for f in exposed)
    streak = statistics.median(f.metrics.streak for f in exposed)
    for frame in frames:
        frame.focus_ratio = frame.metrics.focus / reference if reference > 1e-9 else 0.0
        _judge(frame, config, config.still_focus_min_ratio, streak)
    kept: list[int] = []
    for i in sorted(range(len(frames)), key=lambda i: (-frames[i].score, i)):
        if frames[i].verdict != "usable":
            continue
        rivals = kept
        if frames[i].key not in excluded:
            rivals = [k for k in kept if frames[k].key not in excluded]
        if any(mean_difference(thumbs[i], thumbs[k]) < config.duplicate_mad for k in rivals):
            frames[i].verdict = "duplicate"
        else:
            kept.append(i)
    return frames


def score_all(
    sources: list[Source], config: SelectConfig, excluded: Collection[tuple[str, int]] = ()
) -> list[Frame]:
    frames: list[Frame] = []
    stills: dict[str, list[Source]] = {}
    for source in sources:
        if source.kind == "video":
            frames += score_video(source, config, excluded)
        else:
            stills.setdefault(source.group, []).append(source)
    for group in stills.values():
        frames += score_stills(group, config, excluded)
    return frames


# --- Selection ----------------------------------------------------------------------------


@dataclass
class ViewStep:
    manual: list[Frame]
    candidates: list[Frame]  # best proxy score first


def view_steps(
    frames: list[Frame],
    config: SelectConfig,
    included: set[tuple[str, int]],
    excluded: set[tuple[str, int]],
) -> dict[str, list[ViewStep]]:
    """Per video, group frames into equal steps of view change, in time order.

    The target is shared between videos in proportion to how much each view changes. A usable
    manual frame already covers its step, so no second frame is added there.
    """
    videos: dict[str, list[Frame]] = {}
    for frame in frames:
        eligible = frame.verdict == "usable" and frame.key not in excluded
        if frame.kind == "video" and (eligible or frame.key in included):
            videos.setdefault(frame.source, []).append(frame)
    lengths = {k: v[-1].view_position - v[0].view_position for k, v in videos.items()}
    total = sum(lengths.values())
    result = {}
    for name, members in videos.items():
        share = config.target_frames * lengths[name] / total if total > 0 else 1
        count = max(1, min(round(share), int(lengths[name] / config.min_view_step)))
        start, width = members[0].view_position, lengths[name] / count
        steps = [ViewStep([], []) for _ in range(count)]
        for frame in members:
            where = int((frame.view_position - start) / width) if width > 0 else 0
            step = steps[min(where, count - 1)]
            (step.manual if frame.key in included else step.candidates).append(frame)
        for step in steps:
            if any(f.verdict == "usable" for f in step.manual):
                step.candidates = []
            step.candidates.sort(key=lambda f: (-f.score, f.index))
            del step.candidates[config.candidates_per_step :]
        result[name] = steps
    return result


def pick_from_video(
    source: Source, steps: list[ViewStep], config: SelectConfig
) -> Iterator[tuple[Frame, np.ndarray, str]]:
    """Yield the final frames of a clip in time order, with original-resolution pixels."""
    video = source.video
    assert video is not None
    size = (video.width, video.height)
    weights = subject_weights(*size, config.roi)

    def read(groups: list[list[Frame]]) -> Iterator[Iterator[tuple[Frame, np.ndarray]]]:
        """Measured frames of each group. View position never decreases, so groups are in order."""
        reader = read_frames(source.path, video, size, [f.index for g in groups for f in g])
        for group in groups:
            members = {f.index: f for f in group}

            def measured(
                members: dict[int, Frame] = members,
            ) -> Iterator[tuple[Frame, np.ndarray]]:
                for index, pixels in islice(reader, len(members)):
                    frame = members[index]
                    full = measure(pixels, weights)
                    frame.full_focus, frame.full_blur = full.focus, full.blur
                    yield frame, pixels

            yield measured()
        # Let the reader check that decoding ended cleanly.
        for _ in reader:
            raise AssertionError("unexpected frame")

    def sharpest(group: Iterator[tuple[Frame, np.ndarray]]) -> tuple[Frame, np.ndarray] | None:
        best: tuple[Frame, np.ndarray] | None = None
        for frame, pixels in group:
            if best is None or (frame.full_focus or 0.0) > (best[0].full_focus or 0.0):
                best = (frame, pixels)
        return best

    # A step can hold any number of manual frames, so those are passed on one at a time. Where
    # they share a step with candidates, a first pass finds the winner to keep time order.
    mixed = [step for step in steps if step.manual and step.candidates]
    winners = {}
    for step, group in zip(mixed, read([s.candidates for s in mixed]), strict=True):
        best = sharpest(group)
        assert best is not None
        winners[id(step)] = [best[0]]
    groups = [[*s.manual, *winners.get(id(s), s.candidates)] for s in steps]
    for step, group in zip(steps, read(groups), strict=True):
        if step.manual:
            manual = {f.index for f in step.manual}
            for frame, pixels in group:
                reason = "manual" if frame.index in manual else "sharpest_in_view_step"
                yield frame, pixels, reason
        else:
            best = sharpest(group)
            if best is not None:
                yield (*best, "sharpest_in_view_step")


def pick_still(
    source: Source, frame: Frame, config: SelectConfig, manual: bool
) -> tuple[np.ndarray, str, bytes | None]:
    still = read_still(source.path)
    height, width = still.pixels.shape[:2]
    full = measure(still.pixels, subject_weights(width, height, config.roi))
    frame.full_focus, frame.full_blur = full.focus, full.blur
    return still.pixels, "manual" if manual else "good_still", still.icc_profile


def choose_and_write(
    root: Path,
    sources: list[Source],
    frames: list[Frame],
    config: SelectConfig,
    included: set[tuple[str, int]],
    excluded: set[tuple[str, int]],
) -> list[Frame]:
    """Pick the final frames, measure them at original resolution and write PNG files."""
    (root / "images").mkdir(exist_ok=True)
    stills = {frame.source: frame for frame in frames if frame.kind == "still"}
    steps = view_steps(frames, config, included, excluded)
    selected: list[Frame] = []

    def save(frame: Frame, pixels: np.ndarray, reason: str, icc: bytes | None = None) -> None:
        frame.selected, frame.reason = True, reason
        frame.image = f"images/{len(selected):05d}_{frame.kind[0]}{frame.index:06d}.png"
        write_png(root / frame.image, pixels, icc)
        selected.append(frame)

    for source in sources:
        if source.kind == "video":
            for picked in pick_from_video(source, steps.get(source.name, []), config):
                save(*picked)
            continue
        frame = stills[source.name]
        manual = frame.key in included
        if manual or (frame.verdict == "usable" and frame.key not in excluded):
            save(frame, *pick_still(source, frame, config, manual))
    return selected


def explain_rejections(
    frames: list[Frame], excluded: set[tuple[str, int]], config: SelectConfig
) -> None:
    for frame in frames:
        if frame.selected:
            continue
        if frame.key in excluded:
            frame.reason = "manual_exclusion"
        elif frame.verdict != "usable":
            frame.reason = frame.verdict
        else:
            frame.reason = "better_frame_in_same_view_step"


# --- Assessment and reports ---------------------------------------------------------------


def assess(sources: list[Source], frames: list[Frame]) -> list[dict[str, str]]:
    """Capture problems, each with a specific correction. Thresholds are heuristics."""
    findings: list[dict[str, str]] = []

    def add(source: str, code: str) -> None:
        findings.append({"source": source, "code": code, "guidance": GUIDANCE[code]})

    for source in sources:
        info = source.info
        if min(info["width"], info["height"]) < 1080:
            add(source.name, "low_resolution")
        if source.video is None:
            continue
        own = [f for f in frames if f.source == source.name]
        chosen = [f for f in own if f.selected]
        verdicts = Counter(f.verdict for f in own)
        if info["hdr"]:
            add(source.name, "hdr_source")
        if info["colour_conversion"].get("matrix_assumed"):
            add(source.name, "colour_matrix_assumed")
        if verdicts["blurred"] + verdicts["motion_blur"] > 0.25 * len(own):
            add(source.name, "many_blurred")
        if verdicts["clipped_highlights"] + verdicts["clipped_shadows"] > 0.25 * len(own):
            add(source.name, "many_clipped")
        if chosen and statistics.median(f.full_blur or 0.0 for f in chosen) > 0.6:
            add(source.name, "soft_overall")
        if own[-1].view_position < 0.25:
            add(source.name, "little_view_change")
        positions = np.diff([f.view_position for f in own])
        if positions.size and float(positions.max()) >= ViewChange.LIMIT:
            add(source.name, "view_jumps")
        luma = [f.metrics.luma for f in own if f.verdict in ("usable", "duplicate")]
        if luma and np.ptp(np.percentile(luma, [5, 95])) > 0.35 * float(np.median(luma)):
            add(source.name, "brightness_drift")
        if info["duration_s"] > 60:
            add(source.name, "long_capture")
        steps = np.diff(source.video.timestamps_s)
        if steps.size and float(steps.max()) > 4 * float(np.median(steps)):
            add(source.name, "frame_gaps")
    return findings


CSV_COLUMNS = (
    "source", "group", "kind", "frame", "timestamp_s", "verdict", "selected", "reason", "score",
    "focus_ratio", "focus", "background_focus", "blur", "streak", "clipped_highlights",
    "clipped_shadows", "luma", "view_position", "full_resolution_focus", "full_resolution_blur",
    "image",
)  # fmt: skip


def write_csv(path: Path, frames: list[Frame]) -> None:
    def text(value: Any) -> Any:
        if value is None:
            return ""
        return f"{value:.6f}" if isinstance(value, float) else value

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for f in frames:
            m = f.metrics
            row = (
                f.source, f.group, f.kind, f.index, f.timestamp_s, f.verdict, int(f.selected),
                f.reason, f.score, f.focus_ratio, m.focus, m.background_focus, m.blur, m.streak,
                m.clipped_highlights, m.clipped_shadows, m.luma, f.view_position, f.full_focus,
                f.full_blur, f.image,
            )  # fmt: skip
            writer.writerow([text(value) for value in row])


def _check_locations(input_path: Path, output: Path) -> None:
    source_root = input_path.resolve()
    if input_path.is_dir() and output.resolve().is_relative_to(source_root):
        raise OutputConflictError("The output must be outside the input directory")


def _stat_signature(files: list[tuple[str, Path]]) -> list[tuple[int, int]]:
    return [(stat.st_size, stat.st_mtime_ns) for stat in (path.stat() for _, path in files)]


def _check_unchanged(files: list[tuple[str, Path]], signature: list[tuple[int, int]]) -> None:
    try:
        same = _stat_signature(files) == signature
    except OSError:
        same = False
    if not same:
        raise InvalidInputError("An input file changed while it was being read")


def run_select(
    input_path: Path, output: Path, config: SelectConfig, *, resume: bool = False
) -> Run:
    """Run the stage. Raises a Portrait3DError subclass on any expected failure."""
    _check_locations(input_path, output)
    files, ignored = discover(input_path)
    signature = _stat_signature(files)  # before hashing, so that no change goes unnoticed
    sources = load_sources(files, config)
    included = parse_rules(config.include, sources)
    excluded = parse_rules(config.exclude, sources)
    if included & excluded:
        raise InvalidInputError("Some frames are both included and excluded")

    tools = {
        "portrait3d": __version__,
        "ffmpeg": ffmpeg_version() if any(s.video for s in sources) else None,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "pi_heif": pi_heif.__version__,
    }
    inputs = [
        {"name": s.name, "sha256": s.sha256, "kind": s.kind, "group": s.group, **s.info}
        for s in sources
    ]
    resolved = config.model_dump(mode="json")
    digest = fingerprint(
        {
            "stage": "select",
            "algorithm": ALGORITHM_VERSION,
            "conventions": CONVENTIONS,
            "config": resolved,
            "inputs": [[s.name, s.sha256] for s in sources],
            "tools": tools,
            **({"exclusion_rule": EXCLUSION_RULE} if excluded else {}),
        }
    )
    details = {
        "algorithm_version": ALGORITHM_VERSION,
        "conventions": CONVENTIONS,
        "random_seed": None,  # The stage uses no randomness.
        "config": resolved,
        "tools": tools,
        "inputs": inputs,
        "ignored_files": ignored,
    }
    with Run.open(output, "select", digest, details, resume=resume) as run:
        if run.reused:
            return run
        run.log("start", sources=len(sources))
        stored = run.load_checkpoint(SCORES_NAME)
        if stored is None:
            frames = score_all(sources, config, excluded)
            _check_unchanged(files, signature)  # never store scores of other pixels
            run.save_checkpoint(SCORES_NAME, [asdict(f) for f in frames])
        else:
            frames = [Frame(**{**f, "metrics": FrameMetrics(**f["metrics"])}) for f in stored]
        run.log("scored", frames=len(frames), from_checkpoint=stored is not None)

        selected = choose_and_write(output, sources, frames, config, included, excluded)
        explain_rejections(frames, excluded, config)
        write_csv(output / "frames.csv", frames)
        findings = assess(sources, frames)
        _check_unchanged(files, signature)
        verdicts = dict(sorted(Counter(f.verdict for f in frames).items()))
        if not selected:
            run.manifest["summary"] = {"verdicts": verdicts, "findings": findings}
            raise QualityError(f"No frame passed the quality checks: {verdicts}")

        write_json(
            output / "selected.json",
            [
                {
                    "image": f.image,
                    "source": f.source,
                    "group": f.group,
                    "frame": f.index,
                    "timestamp_s": f.timestamp_s,
                    "reason": f.reason,
                }
                for f in selected
            ],
        )
        summary = {
            "frames_examined": len(frames),
            "frames_selected": len(selected),
            "target_frames": config.target_frames,
            "verdicts": verdicts,
            "findings": findings,
        }
        sheets = [
            page.name
            for page in write_contact_sheet(output / "contact_sheet.jpg", output, selected)
        ]
        write_html(output / "report.html", run.manifest, summary, selected, sheets)
        names = ["frames.csv", "selected.json", *sheets, "report.html"]
        run.complete(
            summary, [output / n for n in names] + [output / f.image for f in selected if f.image]
        )
        return run
