"""Typed stage configuration, loaded from YAML and command-line overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from portrait3d.errors import InvalidInputError

Fraction = Annotated[float, Field(ge=0.0, le=1.0)]


class Roi(BaseModel):
    """Rectangle in upright image coordinates, as fractions of width and height."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: Fraction
    y: Fraction
    width: Annotated[float, Field(gt=0.0, le=1.0)]
    height: Annotated[float, Field(gt=0.0, le=1.0)]

    @model_validator(mode="after")
    def _inside_image(self) -> Roi:
        if self.x + self.width > 1.0 + 1e-9 or self.y + self.height > 1.0 + 1e-9:
            raise ValueError("ROI extends outside the image")
        return self


class SelectConfig(BaseModel):
    """Parameters of the `select` stage. See configs/select.yaml for guidance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_frames: Annotated[int, Field(ge=1, le=5000)] = 150
    proxy_long_edge: Annotated[int, Field(ge=240, le=4096)] = 960
    roi: Roi | None = None

    # Sharpness, relative to neighbouring frames that show nearly the same content.
    focus_window_s: Annotated[float, Field(gt=0.0)] = 1.0
    focus_min_ratio: Fraction = 0.55
    still_focus_min_ratio: Fraction = 0.25

    # Weighted fraction of the subject region that may be clipped.
    max_clipped_highlights: Fraction = 0.05
    max_clipped_shadows: Fraction = 0.35

    # Mean absolute difference, in 8-bit levels, below which frames are duplicates.
    duplicate_mad: Annotated[float, Field(ge=0.0)] = 0.8

    # Smallest useful view change between selected frames, as a fraction of image width.
    min_view_step: Annotated[float, Field(gt=0.0)] = 0.005
    # Candidates per view step whose sharpness is re-measured at original resolution.
    candidates_per_step: Annotated[int, Field(ge=1, le=20)] = 3

    hdr_policy: Literal["tonemap", "error"] = "tonemap"

    # "relative/path.mov:120", "relative/path.mov:100-140" or "relative/photo.heic"
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()


def load_select_config(path: Path | None, overrides: dict[str, Any]) -> SelectConfig:
    """Merge defaults, an optional YAML file, and explicit overrides (highest priority)."""
    data: dict[str, Any] = {}
    if path is not None:
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise InvalidInputError(f"Cannot read config {path}: {exc}") from exc
        if loaded is not None and not isinstance(loaded, dict):
            raise InvalidInputError(f"Config {path} must be a YAML mapping")
        data = loaded or {}
        if set(data) == {"select"}:
            data = {} if data["select"] is None else data["select"]
            if not isinstance(data, dict):
                raise InvalidInputError(f"'select' in config {path} must be a YAML mapping")
    data = {**data, **{k: v for k, v in overrides.items() if v is not None}}
    try:
        return SelectConfig.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'config'}: {e['msg']}" for e in exc.errors()
        )
        raise InvalidInputError(f"Invalid configuration: {problems}") from exc
