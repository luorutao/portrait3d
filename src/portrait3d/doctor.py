"""The `doctor` command: report what this machine has, without changing it.

Driver capability, installed CUDA toolkit and framework runtime are separate facts and are
never inferred from each other. Unavailable facts are reported as absent or unknown.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from portrait3d import __version__
from portrait3d.errors import MissingToolError
from portrait3d.media import ffmpeg_filters


def _output(*command: str) -> str | None:
    """Combined output, or None if the program is absent or unusable."""
    if shutil.which(command[0]) is None:
        return None
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return (result.stdout + result.stderr).strip()


def _match(pattern: str, text: str | None) -> str | None:
    found = re.search(pattern, text or "")
    return found.group(1).strip() if found else None


def _read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return ""


def _gib(kib: str | None) -> float | None:
    return round(int(kib) / 1024**2, 1) if kib else None


def _gpus() -> list[dict[str, Any]]:
    text = _output(
        "nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    )  # fmt: skip
    gpus = []
    for line in (text or "").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 4 and parts[1].isdigit() and parts[2].isdigit():
            gpus.append(
                {
                    "name": parts[0],
                    "vram_total_mib": int(parts[1]),
                    "vram_free_mib": int(parts[2]),
                    "driver": parts[3],
                }
            )
    return gpus


def _project_root() -> Path | None:
    for folder in Path(__file__).resolve().parents:
        if (folder / "pyproject.toml").is_file():
            return folder
    return None


def collect() -> dict[str, Any]:
    root = _project_root()
    memory = _read("/proc/meminfo")
    disk = shutil.disk_usage(root or Path.cwd())
    ffmpeg = _output("ffmpeg", "-version")
    try:
        filters = ffmpeg_filters()
    except MissingToolError:
        filters = frozenset()
    colmap = _output("colmap", "help")
    environment = root / ".venv" if root else None
    colmap_backend = root / "backends" / "colmap" / ".venv" if root else None
    return {
        "portrait3d": __version__,
        "system": {
            "os": _match(r'PRETTY_NAME="([^"]+)"', _read("/etc/os-release")) or platform.system(),
            "kernel": platform.release(),
            "cpu": _match(r"model name\s*:\s*(.+)", _read("/proc/cpuinfo")),
            "logical_cpus": os.cpu_count(),
            "ram_total_gib": _gib(_match(r"MemTotal:\s*(\d+)", memory)),
            "ram_available_gib": _gib(_match(r"MemAvailable:\s*(\d+)", memory)),
            "disk_free_gib": round(disk.free / 1024**3, 1),
        },
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "prefix": sys.prefix,
            "is_project_environment": environment is not None
            and environment.is_dir()
            and Path(sys.prefix).resolve() == environment.resolve(),
            "uv": _output("uv", "--version"),
        },
        "gpu": {
            "devices": _gpus(),
            "driver_max_cuda": _match(r"CUDA Version:\s*([\d.]+)", _output("nvidia-smi")),
            "cuda_toolkit": _match(r"release ([\d.]+)", _output("nvcc", "--version")),
            "frameworks_in_this_environment": [
                name for name in ("torch", "pycolmap") if importlib.util.find_spec(name)
            ],
        },
        "tools": {
            "ffmpeg": _match(r"ffmpeg version (\S+)", ffmpeg),
            "ffprobe": _match(r"ffprobe version (\S+)", _output("ffprobe", "-version")),
            "ffmpeg_hdr_filters": {"zscale", "tonemap"} <= filters,
            "colmap": _match(r"COLMAP (\S+)", colmap),
            "colmap_cuda": None
            if colmap is None
            else "with CUDA" in colmap and "without CUDA" not in colmap,
            "colmap_backend_environment": colmap_backend is not None and colmap_backend.is_dir(),
            "openmvs": shutil.which("DensifyPointCloud") is not None,
            "blender": shutil.which("blender") is not None,
            "bambu_studio": shutil.which("bambu-studio") is not None
            or "com.bambulab.BambuStudio" in (_output("flatpak", "list", "--columns=app") or ""),
        },
    }


def problems(report: dict[str, Any]) -> list[str]:
    """Reasons why the implemented stages (`demo` and `select`) cannot run fully."""
    found = []
    if not report["python"]["is_project_environment"]:
        found.append("Python is not the project .venv. Run through: uv run --locked")
    if not (report["tools"]["ffmpeg"] and report["tools"]["ffprobe"]):
        found.append("FFmpeg is missing. Install it with: sudo apt install ffmpeg")
    elif not report["tools"]["ffmpeg_hdr_filters"]:
        found.append("This FFmpeg lacks zscale or tonemap, so HDR clips will be refused")
    return found


def render(report: dict[str, Any]) -> str:
    def show(value: Any) -> str:
        if value is None:
            return "absent or unknown"
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, list):
            items = [
                ", ".join(f"{k}={v}" for k, v in item.items()) if isinstance(item, dict) else item
                for item in value
            ]
            return "; ".join(items) or "none"
        return str(value)

    lines = [f"portrait3d {report['portrait3d']}"]
    for section in ("system", "python", "gpu", "tools"):
        lines += ["", section]
        lines += [f"  {name:<32}{show(value)}" for name, value in report[section].items()]
    return "\n".join(lines)
