"""Procedural test footage with known ground truth. Contains no real person.

Each frame carries its own number as a bar code, so tests can prove which source frame an
extracted image came from.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from portrait3d.media import require_tool

BITS = 12
CLEAR, BLURRED, DUPLICATE, CLIPPED = "clear", "blurred", "duplicate", "clipped"


@dataclass(frozen=True)
class Clip:
    path: Path
    labels: list[str]
    timestamps_s: list[float]
    width: int
    height: int


def texture(width: int, height: int, seed: int) -> np.ndarray:
    """Multi-scale coloured noise with detail at every size."""
    rng = np.random.default_rng(seed)
    result = np.zeros((height, width, 3), np.float32)
    for cell, amplitude in ((64, 45.0), (16, 30.0), (5, 25.0)):
        grid = rng.normal(size=(height // cell + 2, width // cell + 2, 3)).astype(np.float32)
        result += amplitude * cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC)
    return np.clip(result + 115, 20, 215).astype(np.uint8)


def stamp_index(image: np.ndarray, index: int) -> None:
    """Draw `index` along the top edge, in place.

    Gray code changes one bit per step, so the code itself hardly affects frame comparison.
    """
    code = index ^ index >> 1
    cell = image.shape[1] // (BITS + 2)
    height = max(8, image.shape[0] // 48)
    bits = [1, *(code >> b & 1 for b in reversed(range(BITS))), 0]
    for position, bit in enumerate(bits):
        image[:height, position * cell : (position + 1) * cell] = 210 if bit else 30


def read_index(image: np.ndarray) -> int:
    """Read a stamped index. Raises ValueError if the bar code is not upright and intact."""
    cell = image.shape[1] // (BITS + 2)
    row = max(8, image.shape[0] // 48) // 2
    bits = [int(image[row, int((p + 0.5) * cell)].mean() > 120) for p in range(BITS + 2)]
    if bits[0] != 1 or bits[-1] != 0:
        raise ValueError("no upright bar code")
    value = 0
    for bit in bits[1:-1]:
        value = value << 1 | (bit ^ value & 1)
    return value


def scene(width: int, height: int, position: float, seed: int = 7) -> np.ndarray:
    """A textured ellipse moving over a textured background as `position` goes from 0 to 1."""
    margin = width // 2
    canvas = texture(width + margin, height, seed)
    subject = texture(width, height, seed + 1)
    shift = np.float32([[1, 0, -position * margin], [0, 1, 0]])
    image = cv2.warpAffine(canvas, shift, (width, height), flags=cv2.INTER_CUBIC)
    slide = np.float32([[1, 0, (0.5 - position) * width * 0.3], [0, 1, 0]])
    moved = cv2.warpAffine(
        subject, slide, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT
    )
    mask = np.zeros((height, width), np.uint8)
    axes = (width // 4, int(height * 0.38))
    cv2.ellipse(mask, (width // 2, height // 2), axes, 0, 0, 360, 255, -1)
    image[mask > 0] = moved[mask > 0]
    return image


def labelled_frames(count: int, width: int, height: int) -> tuple[list[np.ndarray], list[str]]:
    """Frames in repeating blocks of 12: seven clear, two blurred, two duplicate, one clipped."""
    pattern = [CLEAR] * 4 + [BLURRED] * 2 + [CLEAR] * 2 + [DUPLICATE] * 2 + [CLIPPED] + [CLEAR]
    frames, labels = [], []
    previous = scene(width, height, 0.0)
    for index in range(count):
        label = pattern[index % len(pattern)]
        image = scene(width, height, index / max(1, count - 1))
        if label == BLURRED:
            length = max(9, width // 50) | 1
            image = cv2.blur(image, (length, 1))
        elif label == DUPLICATE:
            image = previous.copy()
        elif label == CLIPPED:
            image = np.clip(image.astype(np.float32) * 2.6 + 60, 0, 255).astype(np.uint8)
        if label == CLEAR:
            previous = image.copy()
        frames.append(image)
        labels.append(label)
    for index, image in enumerate(frames):
        stamp_index(image, index)
    return frames, labels


def encode(
    path: Path, frames: list[np.ndarray], *, fps: int = 30, setpts: str | None = None,
    rotate: int = 0, hdr: bool = False,
) -> None:  # fmt: skip
    """Encode RGB frames. `setpts` makes frame times irregular; `rotate` sets a display flag."""
    height, width = frames[0].shape[:2]
    matrix = "bt2020" if hdr else "bt709"
    chain = f"{f'setpts={setpts},' if setpts else ''}scale=out_color_matrix={matrix}:out_range=tv"
    tags = ["-color_range", "tv"]
    if hdr:
        codec = ["-c:v", "libx265", "-crf", "8", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1"]
        colour = "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc"
        codec += ["-x265-params", f"log-level=error:{colour}"]
        tags += ["-color_primaries", "bt2020", "-color_trc", "arib-std-b67"]
        tags += ["-colorspace", "bt2020nc"]
    else:
        codec = ["-c:v", "libx264", "-crf", "10", "-preset", "fast", "-pix_fmt", "yuv420p"]
        tags += ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
    target = path.with_name(f"unrotated-{path.name}") if rotate else path
    ffmpeg = [require_tool("ffmpeg"), "-v", "error", "-nostdin", "-y"]
    command = [
        *ffmpeg, "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "pipe:0", "-vf", chain, "-fps_mode", "passthrough",
        "-enc_time_base", "1:90000", *codec, *tags, "-video_track_timescale", "90000",
        str(target),
    ]  # fmt: skip
    command.remove("-nostdin")
    subprocess.run(command, input=b"".join(f.tobytes() for f in frames), check=True)
    if rotate:
        subprocess.run(
            [*ffmpeg, "-display_rotation", str(rotate), "-i", str(target), "-c", "copy", str(path)],
            check=True,
        )
        target.unlink()


def write_demo_clip(path: Path, *, count: int = 72, width: int = 1280, height: int = 720) -> Clip:
    frames, labels = labelled_frames(count, width, height)
    encode(path, frames)
    return Clip(path, labels, [i / 30 for i in range(count)], width, height)
