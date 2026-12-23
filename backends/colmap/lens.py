"""One place that decides which lens parameters a solver may change, and records what it did.

`fixed` locks focal length, principal point and distortion. `free` refines focal length and
distortion; the principal point stays locked because a head cannot constrain it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pycolmap

MODES = ("fixed", "free")


class LensChangedError(RuntimeError):
    """A solver changed a lens that had to stay fixed."""


def snapshot(model: pycolmap.Reconstruction) -> dict[int, list[float]]:
    return {int(i): [float(v) for v in c.params] for i, c in sorted(model.cameras.items())}


def _set_ba(options, free: bool, prefix: str = "") -> None:
    setattr(options, f"{prefix}refine_focal_length", free)
    setattr(options, f"{prefix}refine_extra_params", free)
    setattr(options, f"{prefix}refine_principal_point", False)
    setattr(options, f"{prefix}refine_sensor_from_rig", False)  # one camera per rig


def mapping_options(mode: str) -> pycolmap.IncrementalPipelineOptions:
    """Incremental mapping, including its internal bundle adjustments and pose estimation."""
    assert mode in MODES
    options = pycolmap.IncrementalPipelineOptions()
    _set_ba(options, mode == "free", "ba_")
    options.mapper.abs_pose_refine_focal_length = mode == "free"
    options.mapper.abs_pose_refine_extra_params = mode == "free"
    return options


def adjustment_options(mode: str) -> pycolmap.BundleAdjustmentOptions:
    """`frame` is for studies only: it asks what one frame alone says about its lens.

    It refines focal length and principal point against fixed 3D points and needs one camera per
    image. Distortion stays fixed.
    """
    assert mode in (*MODES, "frame")
    options = pycolmap.BundleAdjustmentOptions()
    options.print_summary = False
    options.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY
    _set_ba(options, mode == "free")
    if mode == "frame":
        options.refine_focal_length = options.refine_principal_point = True
        options.refine_points3D = False
    return options


class LensLog:
    """Lens parameters before and after every solver call, written after each one."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: list[dict] = []

    def add(self, step: str, mode: str, before: dict, after: dict, **extra) -> None:
        """Record one step. In fixed mode, any change is an error, after it is recorded."""
        changed = before != after
        self.records.append(
            {"step": step, "mode": mode, "before": before, "after": after, "changed": changed}
            | extra
        )
        self.path.write_text(json.dumps(self.records, indent=2) + "\n")
        if mode == "fixed" and changed:
            raise LensChangedError(f"{step}: the lens changed from {before} to {after}")

    def adjust(
        self, model: pycolmap.Reconstruction, mode: str, step: str, tolerance: float = 0.0
    ) -> None:
        """Bundle adjustment in place. A tolerance above 0 stops it once it has converged."""
        before = snapshot(model)
        options = adjustment_options(mode)
        options.ceres.solver_options.function_tolerance = tolerance
        summary = pycolmap.bundle_adjustment(model, options)
        model.update_point_3d_errors()
        self.add(
            step, mode, before, snapshot(model),
            mean_error_px=round(float(model.compute_mean_reprojection_error()), 4),
            iterations=int(summary.num_iterations) if hasattr(summary, "num_iterations") else None,
            result=str(summary.termination_type).split(".")[-1] if summary else None,
            solver_usable=bool(summary.is_solution_usable()) if summary else None,
        )  # fmt: skip


def crop_matrix(K: np.ndarray, left: float, top: float, sx: float = 1.0, sy: float = 1.0):
    """Intrinsics after cutting `left`, `top` pixels and then resizing by `sx`, `sy`.

    Coordinates put pixel centres at half integers, as COLMAP does and as cv2.resize assumes.
    """
    change = np.array([[sx, 0, -left * sx], [0, sy, -top * sy], [0, 0, 1.0]])
    return change @ K


def turn_matrix(K: np.ndarray, width: int, height: int, clockwise: int):
    """Intrinsics and size after turning a width x height image by 0, 90, 180 or 270 degrees.

    The result belongs to a camera that is turned with the image, so both axes stay positive.
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    fx, fy, cx, cy, width, height = {
        0: (fx, fy, cx, cy, width, height),
        90: (fy, fx, height - cy, cx, height, width),
        180: (fx, fy, width - cx, height - cy, width, height),
        270: (fy, fx, cy, width - cx, height, width),
    }[clockwise % 360]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), (width, height)


def rebuild(
    model: pycolmap.Reconstruction,
    group: dict[str, str] | None = None,
    params: dict[str, list[float]] | None = None,
    drop: set[tuple[int, int]] | None = None,
    skip: set[int] | None = None,
) -> pycolmap.Reconstruction:
    """Copy a model, optionally with one camera per group, new lenses, or less evidence.

    `group` maps image names to sessions, `params` maps sessions to lens parameters, `drop` lists
    (point id, image id) observations and `skip` lists point ids to leave out. Image ids and point
    ids are kept. A point needs two observations to survive.
    """
    drop, skip = drop or set(), skip or set()
    images = [i for i in model.images.values() if i.has_pose]
    session = {i.image_id: group[i.name] if group else "all" for i in images}
    result = pycolmap.Reconstruction()
    number = {}
    for n, label in enumerate(sorted(set(session.values())), 1):
        source = next(i for i in images if session[i.image_id] == label)
        camera = pycolmap.Camera(model.cameras[source.camera_id].todict())
        camera.camera_id = number[label] = n
        if params:
            camera.params = np.array(params[label], float)
        result.add_camera_with_trivial_rig(camera)
    for image in sorted(images, key=lambda i: i.image_id):
        copy = pycolmap.Image(
            name=image.name,
            keypoints=np.array([p.xy for p in image.points2D]).reshape(-1, 2),
            camera_id=number[session[image.image_id]],
            image_id=image.image_id,
        )
        result.add_image_with_trivial_frame(copy, image.cam_from_world())
    for i, point in model.points3D.items():
        if i in skip:
            continue
        track = pycolmap.Track()
        for e in point.track.elements:
            if e.image_id in session and (i, e.image_id) not in drop:
                track.add_element(e.image_id, e.point2D_idx)
        if track.length() >= 2:
            result.add_point3D_with_id(i, pycolmap.Point3D(xyz=point.xyz, track=track))
    result.update_point_3d_errors()
    return result
