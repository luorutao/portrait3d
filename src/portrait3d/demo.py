"""The `demo` command: select frames from synthetic footage and check the known answers."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from portrait3d.config import SelectConfig
from portrait3d.errors import OutputConflictError
from portrait3d.manifest import write_json
from portrait3d.selection import run_select
from portrait3d.synthetic import BLURRED, CLEAR, CLIPPED, DUPLICATE, read_index, write_demo_clip

EXPECTED = {
    CLEAR: {"usable"},
    BLURRED: {"blurred", "motion_blur"},
    DUPLICATE: {"duplicate"},
    CLIPPED: {"clipped_highlights"},
}


def run_demo(output: Path) -> dict[str, Any]:
    """Return the check results. `passed` is true only if every check passed."""
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise OutputConflictError(f"{output} already exists. Choose a new output directory.")
    (output / "input").mkdir(parents=True)
    clip = write_demo_clip(output / "input" / "synthetic.mp4")
    run = run_select(clip.path, output / "select", SelectConfig(target_frames=16))

    with (run.root / "frames.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected = json.loads((run.root / "selected.json").read_text(encoding="utf-8"))
    wrong = [
        f"frame {i}: {label} judged {row['verdict']}"
        for i, (label, row) in enumerate(zip(clip.labels, rows, strict=True))
        if row["verdict"] not in EXPECTED[label]
    ]
    sizes, codes, times = [], [], []
    for item in selected:
        with Image.open(run.root / item["image"]) as image:
            sizes.append(image.size == (clip.width, clip.height))
            codes.append(read_index(np.asarray(image)) == item["frame"])
        times.append(abs(item["timestamp_s"] - clip.timestamps_s[item["frame"]]) < 1e-3)
    checks = {
        "every_frame_has_expected_verdict": not wrong,
        "only_clear_frames_selected": all(clip.labels[i["frame"]] == CLEAR for i in selected),
        "enough_frames_selected": len(selected) >= 12,
        "original_resolution_preserved": all(sizes),
        "image_matches_source_frame": all(codes),
        "timestamps_match": all(times),
    }
    result = {
        "passed": all(checks.values()),
        "checks": checks,
        "misjudged_frames": wrong,
        "true_labels": dict(Counter(clip.labels)),
        "frames_selected": len(selected),
        "report": str(run.root / "report.html"),
    }
    write_json(output / "demo.json", result)
    return result
