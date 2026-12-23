"""Read videos and stills without modifying them.

Frames are always returned upright, as 8-bit full-range RGB. Rotation, colour matrix and
HDR conversion are explicit and recorded, because later camera models depend on them.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from functools import cache
from heapq import nlargest
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pi_heif
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError

from portrait3d.errors import InvalidInputError, MissingToolError

pi_heif.register_heif_opener()

VIDEO_SUFFIXES = {".mov", ".mp4", ".m4v"}
STILL_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".tif", ".tiff"}
HDR_TRANSFERS = {"arib-std-b67": "HLG", "smpte2084": "PQ"}
# FFmpeg stream tag -> name understood by the scale filter.
SCALE_MATRICES = {
    "bt709": "bt709",
    "smpte170m": "smpte170m",
    "bt470bg": "bt470bg",
    "bt2020nc": "bt2020",
}
# Linux limits one argument to 128 KiB; a range needs at most about 30 bytes.
MAX_RANGES = 2000
# Location, serial numbers, owner and other identifying tags are deliberately left out.
EXIF_FIELDS = (
    "Make", "Model", "LensModel", "FocalLength", "FocalLengthIn35mmFilm", "ExposureTime",
    "FNumber", "ISOSpeedRatings", "DateTimeOriginal", "SubsecTimeOriginal", "DigitalZoomRatio",
)  # fmt: skip
VIDEO_TAGS = {
    "com.apple.quicktime.make": "make",
    "com.apple.quicktime.model": "model",
    "com.apple.quicktime.creationdate": "creation_date",
    "creation_time": "creation_time",
}


@dataclass
class VideoInfo:
    stream_index: int
    codec: str
    pixel_format: str
    width: int  # upright
    height: int  # upright
    rotation_degrees: int
    color_primaries: str | None
    color_transfer: str | None
    color_matrix: str | None
    color_range: str | None
    hdr: str | None
    nominal_fps: str | None
    timestamps_s: list[float]
    camera: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        data = asdict(self)
        stamps = data.pop("timestamps_s")
        steps = np.diff(stamps)
        data["frame_count"] = len(stamps)
        data["duration_s"] = round(stamps[-1] - stamps[0], 6)
        data["variable_frame_rate"] = bool(
            steps.size and float(np.ptp(steps)) > 0.2 * float(np.median(steps))
        )
        return data


def require_tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise MissingToolError(
            f"{name} was not found. On Ubuntu, install it with: sudo apt install ffmpeg"
        )
    return path


@cache
def ffmpeg_version() -> str:
    result = subprocess.run(
        [require_tool("ffmpeg"), "-version"], capture_output=True, text=True, check=False
    )
    return result.stdout.splitlines()[0] if result.stdout else "unknown"


@cache
def ffmpeg_filters() -> frozenset[str]:
    result = subprocess.run(
        [require_tool("ffmpeg"), "-hide_banner", "-filters"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    rows = (line.split() for line in result.stdout.splitlines())
    return frozenset(row[1] for row in rows if len(row) >= 3 and "->" in row[2])


def _last_line(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-1].strip() if lines else "no diagnostic output"


def probe_video(path: Path) -> VideoInfo:
    """Read stream properties and the presentation time of every decoded frame."""
    command = [
        require_tool("ffprobe"), "-v", "error", "-select_streams", "V:0",
        "-show_streams", "-show_format", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time",
        "-of", "json", str(path),
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise InvalidInputError(f"Cannot read video {path.name}: {_last_line(result.stderr)}")
    data = json.loads(result.stdout)
    if not data.get("streams"):
        raise InvalidInputError(f"{path.name} has no video stream")
    stream = data["streams"][0]
    try:
        stamps = [float(f["best_effort_timestamp_time"]) for f in data.get("frames", [])]
    except (KeyError, ValueError) as exc:
        raise InvalidInputError(f"{path.name} has frames without timestamps") from exc
    if not stamps:
        raise InvalidInputError(f"{path.name} has no decodable frames")
    if any(b <= a for a, b in zip(stamps, stamps[1:], strict=False)):
        raise InvalidInputError(f"{path.name} has timestamps that do not increase")

    rotation = 0
    for item in stream.get("side_data_list", []):
        if "rotation" in item:
            rotation = round(float(item["rotation"])) % 360
    if rotation % 90:
        raise InvalidInputError(f"{path.name} has unsupported rotation {rotation} degrees")
    width, height = int(stream["width"]), int(stream["height"])
    if rotation in (90, 270):
        width, height = height, width

    def tag(name: str) -> str | None:
        value = stream.get(name)
        return None if value in (None, "unknown", "reserved") else value

    tags = {**data.get("format", {}).get("tags", {}), **stream.get("tags", {})}
    transfer = tag("color_transfer")
    return VideoInfo(
        stream_index=int(stream["index"]),
        codec=stream.get("codec_name", "unknown"),
        pixel_format=stream.get("pix_fmt", "unknown"),
        width=width,
        height=height,
        rotation_degrees=rotation,
        color_primaries=tag("color_primaries"),
        color_transfer=transfer,
        color_matrix=tag("color_space"),
        color_range=tag("color_range"),
        hdr=HDR_TRANSFERS.get(transfer or ""),
        nominal_fps=stream.get("avg_frame_rate"),
        timestamps_s=stamps,
        camera={name: tags[key] for key, name in VIDEO_TAGS.items() if key in tags},
    )


def color_conversion(info: VideoInfo) -> dict[str, Any]:
    """Describe how decoded pixels become RGB, for the manifest and for filter_chain."""
    if info.hdr:
        missing = {"zscale", "tonemap"} - ffmpeg_filters()
        if missing:
            raise MissingToolError(
                f"{info.hdr} HDR video needs FFmpeg filters that this build lacks: "
                f"{', '.join(sorted(missing))}"
            )
        return {
            "kind": "hdr_tonemap",
            "source_transfer": info.hdr,
            "operator": "hable, no desaturation, 100 nit reference",
            "output": "8-bit sRGB, BT.709 primaries",
        }
    if info.pixel_format.startswith(("rgb", "bgr", "gbr")):
        return {"kind": "none", "output": "8-bit RGB"}
    if info.color_matrix is None:
        matrix, assumed = "bt709", True
    elif info.color_matrix in SCALE_MATRICES:
        matrix, assumed = SCALE_MATRICES[info.color_matrix], False
    else:
        raise InvalidInputError(f"Unsupported colour matrix {info.color_matrix}")
    return {
        "kind": "matrix",
        "matrix": matrix,
        "matrix_assumed": assumed,
        "output": "8-bit RGB, source transfer and primaries retained",
    }


def filter_chain(info: VideoInfo, size: tuple[int, int]) -> str:
    conversion = color_conversion(info)
    scale = f"scale={size[0]}:{size[1]}:flags=area+accurate_rnd+full_chroma_int+bitexact"
    if conversion["kind"] == "hdr_tonemap":
        matrix = info.color_matrix or "bt2020nc"
        primaries = info.color_primaries or "bt2020"
        source = (
            f"tin={info.color_transfer}:min={matrix}:pin={primaries}:"
            f"rin={'full' if info.color_range == 'pc' else 'limited'}"
        )
        return (
            f"{scale},zscale={source}:t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
            "tonemap=hable:desat=0,zscale=t=iec61966-2-1:m=gbr:r=full,format=gbrp,format=rgb24"
        )
    if conversion["kind"] == "matrix":
        scale += f":in_color_matrix={conversion['matrix']}:out_range=pc"
    return f"{scale},format=rgb24"


def _ranges(indices: Sequence[int]) -> list[tuple[int, int]]:
    """Cover sorted indices with at most MAX_RANGES ranges, closing the smallest gaps first."""
    gaps = [(b - a, i) for i, (a, b) in enumerate(pairwise(indices), start=1) if b - a > 1]
    cuts = sorted(i for _, i in nlargest(MAX_RANGES - 1, gaps))
    starts, stops = [0, *cuts], [*cuts, len(indices)]
    return [(indices[a], indices[b - 1]) for a, b in zip(starts, stops, strict=True)]


def _any_of(ranges: Sequence[tuple[int, int]]) -> str:
    """Balanced sum, so that long selections stay within FFmpeg's expression depth."""
    if len(ranges) == 1:
        first, last = ranges[0]
        return f"eq(n,{first})" if first == last else f"between(n,{first},{last})"
    middle = len(ranges) // 2
    return f"({_any_of(ranges[:middle])}+{_any_of(ranges[middle:])})"


def read_frames(
    path: Path, info: VideoInfo, size: tuple[int, int], indices: Sequence[int] | None = None
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame index, upright RGB image). Fails if any expected frame is missing."""
    expected = list(range(len(info.timestamps_s))) if indices is None else sorted(set(indices))
    if not expected:
        return
    chain = filter_chain(info, size)
    decoded: Iterable[int] = expected
    if indices is not None:
        ranges = _ranges(expected)
        chain = f"select='{_any_of(ranges)}',{chain}"
        decoded = (i for first, last in ranges for i in range(first, last + 1))
    wanted = set(expected)
    command = [
        require_tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(path),
        "-map", f"0:{info.stream_index}", "-vf", chain,
        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]  # fmt: skip
    width, height = size
    length = width * height * 3
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        assert process.stdout is not None
        try:
            for index in decoded:
                data = process.stdout.read(length)
                if len(data) != length:
                    process.wait()
                    errors.seek(0)
                    reason = _last_line(errors.read().decode(errors="replace"))
                    raise InvalidInputError(f"Decoding {path.name} stopped early: {reason}")
                if index in wanted:  # closing gaps may have added frames nobody asked for
                    yield index, np.frombuffer(data, np.uint8).reshape(height, width, 3)
            if process.stdout.read(1):
                raise InvalidInputError(f"{path.name} decoded to more frames than were probed")
            if process.wait() != 0:
                raise InvalidInputError(f"FFmpeg reported an error while decoding {path.name}")
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.kill()
            process.wait()


@dataclass
class Still:
    pixels: np.ndarray
    icc_profile: bytes | None
    description: dict[str, Any]


def read_still(path: Path) -> Still:
    """Load an upright 8-bit RGB still with its colour profile and safe camera metadata."""
    try:
        with Image.open(path) as image:
            image.load()
            if image.mode not in {"RGB", "RGBA", "L", "P"}:
                raise InvalidInputError(f"{path.name} has unsupported pixel mode {image.mode}")
            exif = image.getexif()
            values = {**dict(exif), **dict(exif.get_ifd(ExifTags.IFD.Exif))}
            named = {ExifTags.TAGS.get(key, str(key)): value for key, value in values.items()}
            icc = image.info.get("icc_profile")
            pixels = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidInputError(f"Cannot read image {path.name}: {exc}") from exc
    camera: dict[str, Any] = {}
    for name in EXIF_FIELDS:
        value = named.get(name)
        if isinstance(value, str):
            camera[name] = value.strip("\x00 ")
        elif value is not None and not isinstance(value, bytes | tuple):
            number = float(value)
            if math.isfinite(number):  # some writers store 0/0
                camera[name] = number
    return Still(
        pixels=pixels,
        icc_profile=icc,
        description={
            "width": pixels.shape[1],
            "height": pixels.shape[0],
            "exif_orientation": int(named.get("Orientation", 1)),
            "has_icc_profile": icc is not None,
            "camera": camera,
        },
    )


def write_png(path: Path, pixels: np.ndarray, icc_profile: bytes | None = None) -> None:
    extra = {"icc_profile": icc_profile} if icc_profile else {}
    Image.fromarray(pixels).save(path, format="PNG", compress_level=3, **extra)
