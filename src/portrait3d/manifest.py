"""Run directories, manifests, fingerprints and resumable checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import resource
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from portrait3d import __version__
from portrait3d.errors import OutputConflictError

MANIFEST_SCHEMA = 1
MANIFEST_NAME = "manifest.json"
LOG_NAME = "log.jsonl"


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fingerprint(payload: Any) -> str:
    """Hash of everything that can change a stage's result."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path: Path, data: Any) -> None:
    """Write atomically, so an interruption never leaves a truncated file."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def peak_memory_mib() -> dict[str, float]:
    """Peak resident memory of this process and of its largest finished child."""
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return {"process": round(own / 1024, 1), "largest_child": round(child / 1024, 1)}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Run:
    """One execution of one stage in its own directory.

    Use as a context manager: an exception marks the manifest failed and records why.
    Existing results are never overwritten.
    """

    def __init__(self, root: Path, stage: str, digest: str, details: dict[str, Any]) -> None:
        self.root = root
        self.stage = stage
        self.fingerprint = digest
        self.reused = False
        self._start = time.monotonic()
        self.manifest: dict[str, Any] = {
            "schema_version": MANIFEST_SCHEMA,
            "stage": stage,
            "run_id": f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{digest[:8]}",
            "portrait3d_version": __version__,
            "fingerprint": digest,
            "status": "running",
            "started_at": _now(),
            "finished_at": None,
            "elapsed_s": None,
            "peak_memory_mib": None,
            "failure": None,
            **details,
            "summary": {},
            "outputs": [],
        }

    @classmethod
    def open(
        cls, root: Path, stage: str, digest: str, details: dict[str, Any], *, resume: bool
    ) -> Run:
        run = cls(root, stage, digest, details)
        if root.exists() and not root.is_dir():
            raise OutputConflictError(f"Output {root} exists and is not a directory")
        if root.exists() and any(root.iterdir()):
            run._attach_existing(resume)
        else:
            root.mkdir(parents=True, exist_ok=True)
        if not run.reused:
            write_json(root / MANIFEST_NAME, run.manifest)
        return run

    def _attach_existing(self, resume: bool) -> None:
        path = self.root / MANIFEST_NAME
        if not path.is_file():
            raise OutputConflictError(
                f"{self.root} is not empty and has no manifest. Choose a new output directory."
            )
        if not resume:
            raise OutputConflictError(
                f"{self.root} already holds a run. Choose a new output directory, "
                "or pass --resume to continue the same run."
            )
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
            same = (previous["stage"], previous["fingerprint"]) == (self.stage, self.fingerprint)
            complete = previous["status"] == "complete"
        except (ValueError, KeyError, TypeError) as exc:
            raise OutputConflictError(f"{path} is unreadable; use a new output directory") from exc
        if not same:
            raise OutputConflictError(
                "Inputs, settings or tool versions changed since this run. "
                "Its results cannot be reused; choose a new output directory."
            )
        if complete:
            self._verify_outputs(previous["outputs"])
            self.manifest = previous
            self.reused = True

    def _verify_outputs(self, outputs: list[dict[str, Any]]) -> None:
        for item in outputs:
            path = self.root / item["path"]
            if not path.is_file() or sha256_file(path) != item["sha256"]:
                raise OutputConflictError(
                    f"Output {item['path']} was changed or removed after the run completed. "
                    "Choose a new output directory."
                )

    def log(self, event: str, **fields: Any) -> None:
        record = {"time": _now(), "run_id": self.manifest["run_id"], "event": event, **fields}
        with (self.root / LOG_NAME).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def load_checkpoint(self, name: str) -> Any | None:
        """Return checkpoint data only if it was written for this exact fingerprint."""
        try:
            stored = json.loads((self.root / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(stored, dict) or stored.get("fingerprint") != self.fingerprint:
            return None
        return stored.get("data")

    def save_checkpoint(self, name: str, data: Any) -> None:
        write_json(self.root / name, {"fingerprint": self.fingerprint, "data": data})

    def _finish(self, status: str) -> None:
        self.manifest.update(
            status=status,
            finished_at=_now(),
            elapsed_s=round(time.monotonic() - self._start, 3),
            peak_memory_mib=peak_memory_mib(),
        )
        write_json(self.root / MANIFEST_NAME, self.manifest)

    def complete(self, summary: dict[str, Any], outputs: list[Path]) -> None:
        self.manifest["summary"] = summary
        self.manifest["outputs"] = [
            {
                "path": path.relative_to(self.root).as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in outputs
        ]
        self._finish("complete")
        self.log("complete")

    def __enter__(self) -> Run:
        return self

    def __exit__(self, kind: Any, exc: BaseException | None, _tb: Any) -> None:
        if exc is not None and not self.reused:
            interrupted = isinstance(exc, KeyboardInterrupt)
            self.manifest["failure"] = {"type": type(exc).__name__, "message": str(exc)}
            self._finish("interrupted" if interrupted else "failed")
            self.log("failed", error=type(exc).__name__)
