"""Local visual reports. These contain images of the subject and must stay private."""

from __future__ import annotations

import html
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from portrait3d.selection import Frame

TILE = 220
LABEL = 34
COLUMNS = 6
MAX_ROWS = 65500 // (TILE + LABEL)  # libjpeg refuses images over 65,500 pixels high

STYLE = """
body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;
color:#1d2126;background:#fff}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border-bottom:1px solid #d9dde2;padding:.35rem .5rem;text-align:left}
td.n{text-align:right;font-variant-numeric:tabular-nums}
img{max-width:100%} .private{border-left:4px solid #b3261e;padding-left:.8rem}
"""


def write_contact_sheet(path: Path, root: Path, frames: list[Frame]) -> list[Path]:
    """Write one page at `path`, and numbered pages beside it if one JPEG cannot hold them all."""
    size = MAX_ROWS * COLUMNS
    pages = []
    for start in range(0, len(frames), size):
        page = path.with_stem(f"{path.stem}_{len(pages) + 1:03d}") if pages else path
        _write_page(page, root, frames[start : start + size], start)
        pages.append(page)
    return pages


def _write_page(path: Path, root: Path, frames: list[Frame], first: int) -> None:
    rows = (len(frames) + COLUMNS - 1) // COLUMNS
    sheet = Image.new("RGB", (COLUMNS * TILE, rows * (TILE + LABEL)), "white")
    draw = ImageDraw.Draw(sheet)
    for number, frame in enumerate(frames):
        assert frame.image is not None
        left, top = number % COLUMNS * TILE, number // COLUMNS * (TILE + LABEL)
        with Image.open(root / frame.image) as image:
            image.thumbnail((TILE - 6, TILE - 6))
            sheet.paste(image, (left + (TILE - image.width) // 2, top + (TILE - image.height) // 2))
        when = "" if frame.timestamp_s is None else f"  {frame.timestamp_s:.3f} s"
        draw.text(
            (left + 5, top + TILE), f"#{first + number}  frame {frame.index}{when}", fill="black"
        )
        draw.text((left + 5, top + TILE + 14), frame.reason, fill="#555555")
    sheet.save(path, quality=88)


def _table(header: list[str], rows: list[list[Any]]) -> str:
    def cell(value: Any) -> str:
        if isinstance(value, float):
            return f'<td class="n">{value:.3f}</td>'
        if isinstance(value, int):
            return f'<td class="n">{value}</td>'
        return f"<td>{html.escape(str(value))}</td>"

    head = "".join(f"<th>{html.escape(name)}</th>" for name in header)
    body = "".join(f"<tr>{''.join(map(cell, row))}</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def write_html(
    path: Path,
    manifest: dict[str, Any],
    summary: dict[str, Any],
    frames: list[Frame],
    sheets: Sequence[str] = ("contact_sheet.jpg",),
) -> None:
    findings = [[f["source"], f["code"], f["guidance"]] for f in summary["findings"]]
    chosen = [
        [
            number, f.source, f.index, "" if f.timestamp_s is None else f.timestamp_s,
            f.focus_ratio, f.full_blur or 0.0, f.metrics.clipped_highlights, f.reason,
        ]
        for number, f in enumerate(frames)
    ]  # fmt: skip
    parts = [
        "<!DOCTYPE html><html lang='en'><meta charset='utf-8'>",
        f"<title>Frame selection {html.escape(manifest['run_id'])}</title><style>{STYLE}</style>",
        "<h1>Frame selection</h1>",
        "<p class='private'>Private: this report shows the captured subject. Do not share it.</p>",
        f"<p>{summary['frames_selected']} of {summary['frames_examined']} frames selected "
        f"(target {summary['target_frames']}).</p>",
        "<h2>Capture assessment</h2>",
        _table(["Source", "Finding", "What to do"], findings)
        if findings
        else "<p>No problems found by these checks. They do not measure subject movement "
        "or angular coverage, which need camera poses.</p>",
        "<h2>Frame verdicts</h2>",
        _table(["Verdict", "Frames"], [[k, v] for k, v in summary["verdicts"].items()]),
        "<h2>Contact sheet</h2>"
        + "".join(
            f"<img src='{html.escape(name)}' alt='Selected frames in order'>" for name in sheets
        ),
        "<h2>Selected frames</h2>",
        _table(
            ["#", "Source", "Frame", "Time (s)", "Focus ratio", "Blur at full size",
             "Clipped highlights", "Reason"],
            chosen,
        ),
        "<p>Focus ratio compares a frame with its neighbours (1 is typical). Blur runs from 0 "
        "(sharp) to 1. All frames are listed in <a href='frames.csv'>frames.csv</a>.</p></html>",
    ]  # fmt: skip
    path.write_text("\n".join(parts), encoding="utf-8")
