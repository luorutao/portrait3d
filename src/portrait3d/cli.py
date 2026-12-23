"""Command-line interface. Prints aggregate results only, never image content.

Exit codes: 0 success, 1 a check failed, 2 usage error, 3 invalid input, 4 missing tool,
5 output conflict, 6 no frame passed the quality checks, 130 interrupted.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from portrait3d import __version__
from portrait3d.config import load_select_config
from portrait3d.demo import run_demo
from portrait3d.doctor import collect, problems, render
from portrait3d.errors import InvalidInputError, Portrait3DError
from portrait3d.manifest import MANIFEST_NAME
from portrait3d.selection import run_select


def _doctor(args: argparse.Namespace) -> int:
    report = collect()
    found = problems(report)
    if args.json:
        print(json.dumps({**report, "problems": found}, indent=2))
    else:
        print(render(report))
        print("\nReady for: demo, select" if not found else "\nProblems:")
        for problem in found:
            print(f"  - {problem}")
    return 1 if found else 0


def _demo(args: argparse.Namespace) -> int:
    result = run_demo(args.output)
    for name, passed in result["checks"].items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    for line in result["misjudged_frames"]:
        print(f"      {line}")
    print(f"Selected {result['frames_selected']} frames. Report: {result['report']}")
    return 0 if result["passed"] else 1


def _roi(text: str | None) -> dict[str, float] | None:
    if text is None:
        return None
    try:
        x, y, width, height = (float(part) for part in text.split(","))
    except ValueError as exc:
        raise InvalidInputError("--roi needs four numbers: x,y,width,height") from exc
    return {"x": x, "y": y, "width": width, "height": height}


def _select(args: argparse.Namespace) -> int:
    overrides = {
        "target_frames": args.target,
        "roi": _roi(args.roi),
        "include": args.include,
        "exclude": args.exclude,
    }
    config = load_select_config(args.config, overrides)
    run = run_select(args.input, args.output, config, resume=args.resume)
    summary = run.manifest["summary"]
    if run.reused:
        print("Unchanged and complete: reused the existing run.")
    print(f"Selected {summary['frames_selected']} of {summary['frames_examined']} frames.")
    print("Verdicts: " + ", ".join(f"{k} {v}" for k, v in summary["verdicts"].items()))
    advice = {finding["code"]: finding["guidance"] for finding in summary["findings"]}
    for code, guidance in advice.items():
        print(f"  {code}: {guidance}")
    print(f"Manifest: {run.root / MANIFEST_NAME}")
    print(f"Private report, open locally: {run.root / 'report.html'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="portrait3d", description=__doc__.split("\n")[0])
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    doctor = commands.add_parser("doctor", help="report the hardware, tools and environment")
    doctor.add_argument("--json", action="store_true", help="print machine-readable output")
    doctor.set_defaults(run=_doctor)

    demo = commands.add_parser("demo", help="run and verify selection on synthetic footage")
    demo.add_argument("--output", type=Path, required=True, help="new output directory")
    demo.set_defaults(run=_demo)

    select = commands.add_parser("select", help="choose sharp, distinct frames from a capture")
    select.add_argument("--input", type=Path, required=True, help="video, image or directory")
    select.add_argument("--output", type=Path, required=True, help="new output directory")
    select.add_argument("--config", type=Path, help="YAML file, see configs/select.yaml")
    select.add_argument("--target", type=int, help="number of video frames to aim for")
    select.add_argument("--roi", metavar="X,Y,W,H", help="face region as fractions of the image")
    select.add_argument(
        "--include", action="append", metavar="FILE[:N[-M]]", help="always keep these frames"
    )
    select.add_argument(
        "--exclude", action="append", metavar="FILE[:N[-M]]", help="never keep these frames"
    )
    select.add_argument("--resume", action="store_true", help="continue or reuse the same run")
    select.set_defaults(run=_select)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except Portrait3DError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("interrupted; continue with --resume", file=sys.stderr)
        return 130
