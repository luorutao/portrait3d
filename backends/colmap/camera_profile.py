"""Read lens metadata from original videos and compare solved lenses with a device profile.

The metadata never replaces calibration: it selects a profile, whose limits show whether a solved
lens is physically plausible. Location, serial numbers and identifiers are never read out.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import yaml

# An allow list, so that new private tags cannot slip through.
TAGS = {
    "Keys:Make": "make",
    "Keys:Model": "model",
    "Keys:Software": "software",
    "VideoKeys:LensModel": "lens",
    "VideoKeys:FocalLengthIn35mmFormat": "equivalent_focal_length_mm",
    "VideoKeys:LensIrisFNumber": "aperture",
    "Track1:ImageWidth": "stored_width",
    "Track1:ImageHeight": "stored_height",
    "Track1:CompressorID": "codec_tag",
    "Track1:VideoFrameRate": "frame_rate",
    "Track1:CleanApertureDimensions": "clean_aperture",
    "Track1:ProductionApertureDimensions": "production_aperture",
    "Track1:EncodedPixelsDimensions": "encoded_pixels",
    "Composite:Rotation": "rotation_degrees",
}


def exiftool() -> list[str]:
    found = shutil.which("exiftool")
    if found:
        return [found]
    local = sorted((Path.home() / ".cache/portrait3d/exiftool").glob("Image-ExifTool-*/exiftool"))
    if not local:
        raise SystemExit("ExifTool was not found. See docs/LICENSES.md for the local copy.")
    return ["perl", str(local[-1])]


def read_metadata(path: Path) -> dict:
    command = [*exiftool(), "-j", "-G1", "-n", *(f"-{t}" for t in TAGS), str(path)]
    found = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
    return {name: found[0][tag] for tag, name in TAGS.items() if tag in found[0]}


def choose_mode(profile: dict, data: dict) -> str | None:
    """The capture mode that matches a video, or None. Never guesses."""
    if data.get("lens") != profile["main_camera"]["match_lens_model"]:
        return None
    size = data.get("stored_width"), data.get("stored_height")
    if data.get("rotation_degrees", 0) % 180:
        size = size[::-1]
    for name, mode in profile["capture_modes"].items():
        want = mode["match"]
        if size == (want["width"], want["height"]) and float(
            data.get("equivalent_focal_length_mm", 0)
        ) == float(want["equivalent_focal_length_mm"]):
            return name
    return None


def problems(mode: dict, params: list[float]) -> list[str]:
    """Reasons why solved SIMPLE_RADIAL parameters do not fit the profile."""
    focal, cx, cy, distortion = params
    result = []
    if not mode["shortest_possible_focal_px"] <= focal <= mode["longest_plausible_focal_px"]:
        result.append(f"focal length {focal:.0f} px is physically implausible")
    low, high = mode["observed_focal_range_px"]
    if not 0.98 * low <= focal <= 1.02 * high:
        result.append(f"focal length {focal:.0f} px is outside the calibrated {low}-{high} px")
    low, high = mode["observed_distortion_range"]
    if not low - 0.02 <= distortion <= high + 0.02:
        result.append(f"distortion {distortion:+.3f} is outside the calibrated {low} to {high}")
    if abs(cx - mode["prior"][1]) > 40 or abs(cy - mode["prior"][2]) > 40:
        result.append("the principal point is more than 40 px from the centre")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--videos", type=Path, nargs="*", default=[])
    parser.add_argument("--poses", type=Path, nargs="*", default=[], help="COLMAP model folders")
    args = parser.parse_args()
    profile = yaml.safe_load(args.profile.read_text())
    modes = set()
    for number, path in enumerate(args.videos, 1):
        data = read_metadata(path)
        mode = choose_mode(profile, data)
        modes.add(mode)
        print(f"RESULT video {number}: mode {mode}, {json.dumps(data)}")
    if args.poses:
        import pycolmap

        if len(modes) != 1 or None in modes:
            raise SystemExit("The videos do not all match one known capture mode")
        limits = profile["capture_modes"][modes.pop()]
        for path in args.poses:
            for camera in pycolmap.Reconstruction(path).cameras.values():
                found = problems(limits, list(camera.params))
                shown = [round(float(v), 3) for v in camera.params]
                print(f"RESULT {path}: {shown} {found or 'fits the profile'}")


if __name__ == "__main__":
    main()
