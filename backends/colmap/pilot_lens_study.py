"""Experimental: are fixed, free or per-session lenses better, and do the clips really agree?

Uses existing features, poses and depth maps on the CPU, and never writes into their folders.

calibrate  Lens of each session from the full scene, with the spread between image halves.
compare    Refit head poses under each lens policy and score them on observations that no fit saw.
cross      Compare depth maps between clips, independent of how many images were registered.

All errors are in pixels or relative to depth. No metric scale is implied.
"""

from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from lens import LensLog, rebuild, snapshot
from pilot_dense import largest_model


def sessions(run: Path) -> dict[str, str]:
    """Image name to clip label, numbered in name order. File names are not printed."""
    selected = json.loads((run / "selected.json").read_text())
    order = sorted({s["group"] for s in selected})
    return {Path(s["image"]).name: f"clip{order.index(s['group']) + 1}" for s in selected}


def fit(model, group, params, mode, log, step, rounds=2, **less):
    model = rebuild(model, group, params, **less)
    for k in range(rounds):
        log.adjust(model, mode, f"{step}, round {k}", tolerance=1e-7)
    return model


def by_session(model, group) -> dict[str, list[float]]:
    lens = snapshot(model)
    return {group[i.name]: lens[i.camera_id] for i in model.images.values()}


# --- calibrate ------------------------------------------------------------------------------


def calibrate(args) -> None:
    args.output.mkdir(parents=True)
    group = sessions(args.run)
    _, scene = largest_model(args.scene)
    log = LensLog(args.output / "lens.json")
    # A third of the points is plenty for three numbers per session, and much faster.
    long = [i for i, p in sorted(scene.points3D.items()) if p.track.length() >= 4]
    chosen = np.random.default_rng(0).choice(long, min(args.points, len(long)), replace=False)
    spare = set(scene.points3D) - {int(i) for i in chosen}
    result = {"shared": snapshot(scene)[min(scene.cameras)]}
    joint = fit(scene, group, None, "free", log, "sessions together", skip=spare)
    result["sessions_together"] = by_session(joint, group)
    names = sorted(i.name for i in scene.images.values() if i.has_pose)
    result["sessions_alone"], result["halves"] = {}, {}
    for label in sorted(set(group.values())):
        own = [n for n in names if group[n] == label]
        for part, chosen in (("all", own), ("first", own[: len(own) // 2]),
                             ("second", own[len(own) // 2 :])):  # fmt: skip
            keep = {scene.find_image_with_name(n).image_id for n in chosen}
            drop = {
                (i, e.image_id)
                for i, p in scene.points3D.items()
                if i not in spare
                for e in p.track.elements
                if e.image_id not in keep
            }
            alone = fit(
                scene, group, None, "free", log, f"{label} alone, {part}", drop=drop, skip=spare
            )
            lens = by_session(alone, group)[label]
            if part == "all":
                result["sessions_alone"][label] = lens
            else:
                result["halves"].setdefault(label, []).append(lens)
    (args.output / "calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    show = lambda p: f"focal {p[0]:.0f} px, distortion {p[3]:+.3f}"  # noqa: E731
    print("RESULT shared:", show(result["shared"]))
    for label in sorted(result["sessions_alone"]):
        print(f"RESULT {label}: together {show(result['sessions_together'][label])}; alone "
              f"{show(result['sessions_alone'][label])}; halves "
              f"{' | '.join(show(p) for p in result['halves'][label])}")  # fmt: skip


# --- compare --------------------------------------------------------------------------------


def hold_out(model, group, share: float, seed: int = 0):
    """Single observations of long tracks, and whole tracks that link clips."""
    rng = np.random.default_rng(seed)
    drop, skip = set(), set()
    name = {i.image_id: i.name for i in model.images.values()}
    for i, point in sorted(model.points3D.items()):
        ids = sorted({e.image_id for e in point.track.elements})
        linked = len({group[name[k]] for k in ids}) > 1
        if linked and rng.random() < 0.5:
            skip.add(i)
        elif len(ids) >= 4 and rng.random() < share:
            drop.add((i, ids[rng.integers(len(ids))]))
    return drop, skip


def project(model, image_id: int, xyz: np.ndarray) -> np.ndarray:
    image = model.images[image_id]
    pose = image.cam_from_world()
    local = np.atleast_2d(xyz) @ pose.rotation.matrix().T + pose.translation
    pixel = np.array(model.cameras[image.camera_id].img_from_cam(local), float)
    pixel[local[:, 2] <= 0] = np.nan
    return pixel


def triangulate(model, rays: list[tuple[int, np.ndarray]]) -> tuple[np.ndarray, float]:
    """Linear triangulation from (image id, pixel) pairs, and the widest angle between rays."""
    rows, directions = [], []
    for image_id, xy in rays:
        image = model.images[image_id]
        pose = image.cam_from_world()
        x, y = np.asarray(model.cameras[image.camera_id].cam_from_img(xy[None])).reshape(-1)[:2]
        matrix = np.column_stack([pose.rotation.matrix(), pose.translation])
        rows += [x * matrix[2] - matrix[0], y * matrix[2] - matrix[1]]
        ray = pose.rotation.matrix().T @ [x, y, 1]
        directions.append(ray / np.linalg.norm(ray))
    cosine = np.clip(np.array(directions) @ np.array(directions).T, -1, 1)
    point = np.linalg.svd(np.array(rows))[2][-1]
    return point[:3] / point[3], float(np.degrees(np.arccos(cosine.min())))


def observation_errors(model, source, drop) -> np.ndarray:
    """Error of held-out single observations. Points that the fit lost count as missing (nan)."""
    result = []
    for i, image_id in sorted(drop):
        index = next(
            e.point2D_idx for e in source.points3D[i].track.elements if e.image_id == image_id
        )
        if i not in model.points3D:
            result.append(np.nan)
            continue
        seen = project(model, image_id, model.points3D[i].xyz)[0]
        result.append(np.linalg.norm(seen - source.images[image_id].points2D[index].xy))
    return np.array(result)


def transfer_errors(model, source, group, skip) -> dict[str, np.ndarray]:
    """Triangulate a held-out track in one clip alone, then measure it in another clip."""
    result: dict[str, list[float]] = {}
    for i in sorted(skip):
        seen: dict[str, list] = {}
        for e in source.points3D[i].track.elements:
            image = source.images[e.image_id]
            seen.setdefault(group[image.name], []).append(
                (e.image_id, image.points2D[e.point2D_idx].xy)
            )
        for a in seen:
            if len({k for k, _ in seen[a]}) < 2:
                continue
            xyz, angle = triangulate(model, seen[a])
            if angle < 3:  # too little parallax to place the point
                continue
            for b in seen:
                if b != a:
                    pair = "-".join(sorted((a, b)))
                    for image_id, xy in seen[b]:
                        error = np.linalg.norm(project(model, image_id, xyz)[0] - xy)
                        result.setdefault(pair, []).append(error)
    return {k: np.array(v) for k, v in sorted(result.items())}


def shape_difference(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """How b differs from a after the best similarity, relative to the head size, and stretch."""
    keep = np.ones(len(a), bool)
    for _ in range(4):
        ca, cb = a[keep].mean(0), b[keep].mean(0)
        u, d, v = np.linalg.svd((a[keep] - ca).T @ (b[keep] - cb))
        sign = np.diag([1, 1, np.linalg.det(u @ v)])
        turn = u @ sign @ v
        scale = np.trace(np.diag(d) @ sign) / np.sum((b[keep] - cb) ** 2)
        moved = (b - cb) @ turn.T * scale + ca
        gap = np.linalg.norm(moved - a, axis=1)
        keep = gap <= np.percentile(gap, 90)
    size = np.linalg.norm(np.ptp(np.percentile(a, [2, 98], axis=0), axis=0))
    affine = np.linalg.lstsq(moved[keep] - ca, a[keep] - ca, rcond=None)[0]
    stretch = np.linalg.svd(affine)[1]
    return {
        "median_percent_of_head": round(float(np.median(gap)) / size * 100, 3),
        "p95_percent_of_head": round(float(np.percentile(gap, 95)) / size * 100, 3),
        "stretch_between_axes_percent": round(float(stretch[0] / stretch[-1] - 1) * 100, 2),
    }


def summarise(errors: np.ndarray) -> dict[str, float]:
    if not len(errors):
        return {"count": 0}
    filled = np.where(np.isfinite(errors), errors, np.inf)
    return {
        "count": len(errors),
        "median_px": round(float(np.percentile(filled, 50, method="lower")), 3),
        "p95_px": round(float(np.percentile(filled, 95, method="lower")), 2),
        "within_2_px": round(float((filled < 2).mean()), 3),
    }


def compare(args) -> None:
    args.output.mkdir(parents=True)
    group = sessions(args.run)
    known = json.loads((args.calibration / "calibration.json").read_text())
    labels = sorted(set(group.values()))
    shared = dict.fromkeys(labels, known["shared"])
    one = dict.fromkeys(group, "all")
    policies = {
        "fixed, one scene lens": (group, shared, "fixed"),
        "fixed, scene lens per clip": (group, known["sessions_together"], "fixed"),
        "free, one lens": (one, {"all": known["shared"]}, "free"),
        "free, lens per clip": (group, shared, "free"),
    }
    report = {}
    for start in args.starts:
        _, source = largest_model(start)
        drop, skip = hold_out(source, group, 0.3)
        log = LensLog(args.output / f"lens-{start.name}.json")
        fitted, rows = {}, {}
        for name, (split, params, mode) in policies.items():
            model = fit(source, split, params, mode, log, name, drop=drop, skip=skip)
            fitted[name] = model
            cross = transfer_errors(model, source, group, skip)
            rows[name] = {
                "lens": by_session(model, group),
                "held_out_observations": summarise(observation_errors(model, source, drop)),
                "held_out_between_clips": {k: summarise(v) for k, v in cross.items()},
                "between_clips_all": summarise(np.concatenate([*cross.values(), np.empty(0)])),
            }
        reference = fitted["fixed, one scene lens"]
        for name, model in fitted.items():
            both = sorted(set(model.points3D) & set(reference.points3D))
            rows[name]["shape_against_fixed_scene_lens"] = shape_difference(
                *(np.array([m.points3D[i].xyz for i in both]) for m in (reference, model))
            )
        report[start.name] = rows
        for name, row in rows.items():
            lens = " / ".join(f"{p[0]:.0f},{p[3]:+.3f}" for _, p in sorted(row["lens"].items()))
            print(f"RESULT {start.name} | {name} | lens {lens} | held out "
                  f"{row['held_out_observations']} | between clips {row['between_clips_all']} | "
                  f"shape {row['shape_against_fixed_scene_lens']}", flush=True)  # fmt: skip
            for pair, v in row["held_out_between_clips"].items():
                print(f"RESULT    {pair}: {v}", flush=True)
    (args.output / "compare.json").write_text(json.dumps(report, indent=2) + "\n")


# --- cross ----------------------------------------------------------------------------------


def read_map(path: Path) -> np.ndarray:
    width, height, _, body = path.read_bytes().split(b"&", 3)
    return np.frombuffer(body, "<f4").reshape(int(height), int(width))


def cross(args) -> None:
    """Relative depth disagreement, inside person masks, within and between clips."""
    group = sessions(args.run)
    report = {}
    for dense in args.dense:
        model = pycolmap.Reconstruction(dense / "sparse")
        images = {i.name: i for i in model.images.values()}
        depth, mask = {}, {}
        for name in images:
            path = dense / "stereo" / "depth_maps" / f"{name}.{args.kind}.bin"
            if path.exists():
                depth[name] = read_map(path)
        centre = np.median([p.xyz for p in model.points3D.values()], axis=0)
        view = {n: images[n].projection_center() - centre for n in depth}
        view = {n: v / np.linalg.norm(v) for n, v in view.items()}
        for name in depth:
            if args.masks:  # masks of other crops: reproject is not possible, so sizes must match
                found = cv2.imread(str(args.masks / f"{name}.png"), 0)
                size = depth[name].shape[::-1]
                mask[name] = cv2.resize(found, size, interpolation=cv2.INTER_AREA) > 200
            else:
                mask[name] = np.ones(depth[name].shape, bool)
        rng = np.random.default_rng(0)
        found: dict[str, list] = {}
        for a, b in permutations(sorted(depth), 2):
            angle = np.degrees(np.arccos(np.clip(view[a] @ view[b], -1, 1)))
            if angle > args.angle:
                continue
            rows, columns = np.nonzero((depth[a] > 0) & mask[a])
            if len(rows) < 200:
                continue
            pick = rng.choice(len(rows), min(1500, len(rows)), replace=False)
            rows, columns = rows[pick], columns[pick]
            here, there = (model.cameras[images[n].camera_id] for n in (a, b))
            z = depth[a][rows, columns].astype(float)
            fx, fy, cx, cy = here.params
            local = np.stack([(columns + 0.5 - cx) / fx * z, (rows + 0.5 - cy) / fy * z, z], 1)
            pose, other = images[a].cam_from_world(), images[b].cam_from_world()
            world = (local - pose.translation) @ pose.rotation.matrix()
            moved = world @ other.rotation.matrix().T + other.translation
            fx, fy, cx, cy = there.params
            x = np.floor(moved[:, 0] / moved[:, 2] * fx + cx).astype(int)
            y = np.floor(moved[:, 1] / moved[:, 2] * fy + cy).astype(int)
            height, width = depth[b].shape
            ok = (moved[:, 2] > 0) & (x >= 0) & (y >= 0) & (x < width) & (y < height)
            measured = depth[b][y[ok], x[ok]]
            use = (measured > 0) & mask[b][y[ok], x[ok]]
            relative = measured[use] / moved[ok, 2][use] - 1
            relative = relative[np.abs(relative) < 0.05]  # larger is occlusion, not disagreement
            pair = "-".join(sorted((group[a], group[b])))
            found.setdefault(pair, []).append((relative, angle))
        rows = {}
        for pair, parts in sorted(found.items()):
            gap = np.concatenate([p for p, _ in parts])
            if not len(gap):
                continue
            bias = [abs(np.median(p)) for p, _ in parts if len(p) > 100]
            rows[pair] = {
                "view_pairs": len(parts),
                "samples": len(gap),
                "median_percent": round(float(np.median(np.abs(gap))) * 100, 3),
                "p95_percent": round(float(np.percentile(np.abs(gap), 95)) * 100, 2),
                "within_0.4_percent": round(float((np.abs(gap) < 0.004).mean()), 3),
                "median_offset_of_a_view_pair_percent": round(float(np.median(bias)) * 100, 3)
                if bias
                else None,
            }
            print(f"RESULT {dense} | {pair} | {rows[pair]}", flush=True)
        report[str(dense)] = rows
    args.output.mkdir(parents=True)
    (args.output / "cross.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("calibrate")
    one.add_argument("--scene", type=Path, required=True, help="full-scene poses")
    one.add_argument("--points", type=int, default=20000)
    two = commands.add_parser("compare")
    two.add_argument("--starts", type=Path, nargs="+", required=True, help="head-only poses")
    two.add_argument("--calibration", type=Path, required=True, help="output of `calibrate`")
    three = commands.add_parser("cross")
    three.add_argument("--dense", type=Path, nargs="+", required=True)
    three.add_argument("--masks", type=Path, help="person masks of exactly these crops")
    three.add_argument("--kind", choices=("photometric", "geometric"), default="photometric")
    three.add_argument("--angle", type=float, default=25.0)
    for command, function in ((one, calibrate), (two, compare), (three, cross)):
        command.add_argument("--run", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True, help="new directory")
        command.set_defaults(function=function)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
