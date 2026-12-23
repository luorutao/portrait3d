"""Experimental: dense surface around the orbit centre, with gray previews for the user.

A pilot until M3 provides a tested stage. Nothing is filled in: Poisson surface far from
measured points is trimmed away, so unseen areas stay open. Scale is arbitrary unless the
capture held a known distance, and the result is not a printable solid.

Subcommands run separately, so that the slow stereo step is never repeated.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from meshio_lite import PAGE, draw, large_pieces, positions, read_ply, write_ply, write_stl
from pilot_poses import orbit


def largest_model(poses: Path) -> tuple[Path, pycolmap.Reconstruction]:
    found = [(p, pycolmap.Reconstruction(p)) for p in sorted((poses / "sparse").iterdir())]
    return max(found, key=lambda item: item[1].num_reg_images())


def choose_views(run: Path, o: dict, step: float, band: float = 12.0) -> list[str]:
    """The sharpest registered view in every `step` degrees around and `band` degrees up."""
    with (run / "frames.csv").open(encoding="utf-8") as handle:
        rows = {Path(r["image"]).name: r for r in csv.DictReader(handle) if r["image"]}
    best: dict[tuple[int, int], tuple[float, str]] = {}
    for name, azimuth, elevation in zip(
        o["names"], o["azimuth"] % 360, o["elevation"], strict=True
    ):
        cell = (int(azimuth // step), int(np.floor(elevation / band)))
        candidate = (float(rows[name]["full_resolution_focus"]), name)
        best[cell] = max(best.get(cell, (0.0, "")), candidate)
    return sorted(name for _, name in best.values())


def choose_sources(
    model: pycolmap.Reconstruction, o: dict, names: list[str], count: int
) -> dict[str, list[str]]:
    """For each view, those sharing most 3D points at a useful angle (4 to 45 degrees)."""
    seen, direction = {}, {}
    for name in names:
        image = model.find_image_with_name(name)
        seen[name] = {p.point3D_id for p in image.points2D if p.has_point3D()}
        offset = image.projection_center() - o["target"]
        direction[name] = offset / np.linalg.norm(offset)
    result = {}
    for name in names:
        ranked = []
        for other in names:
            cosine = np.clip(direction[name] @ direction[other], -1, 1)
            if other != name and 4 <= np.degrees(np.arccos(cosine)) <= 45:
                ranked.append((-len(seen[name] & seen[other]), other))
        result[name] = [other for shared, other in sorted(ranked)[:count] if shared < 0]
    return result


def stereo(args: argparse.Namespace) -> None:
    path, model = largest_model(args.poses)
    o = orbit(model)
    if args.reuse:  # same views and sources as another run, for a fair comparison
        lines = (args.reuse / "stereo" / "patch-match.cfg").read_text().splitlines()
        sources = {n: s.split(", ") for n, s in zip(lines[::2], lines[1::2], strict=True)}
        names = list(sources)
    else:
        names = choose_views(args.run, o, args.step)
        found = choose_sources(model, o, names, args.sources)
        sources = {n: s for n, s in found.items() if s}
    # COLMAP needs 3D points in a view to bound its depth, and aborts the run without them.
    blind = {n for n in names if model.find_image_with_name(n).num_points3D == 0}
    if blind:
        print(f"RESULT skipped {len(blind)} views without 3D points", flush=True)
        names = [n for n in names if n not in blind]
        sources = {
            n: [x for x in s if x not in blind] for n, s in sources.items() if n not in blind
        }
    args.output.mkdir(parents=True)
    undistort = pycolmap.UndistortCameraOptions()
    undistort.max_image_size = args.size
    pycolmap.undistort_images(
        args.output, path, args.run / "images", names, undistort_options=undistort
    )
    config = args.output / "stereo" / "patch-match.cfg"
    config.write_text("".join(f"{n}\n{', '.join(s)}\n" for n, s in sources.items()))
    options = pycolmap.PatchMatchOptions()
    options.num_iterations = 3
    counts = [len(s) for s in sources.values()]
    print(
        f"RESULT stereo on {len(sources)} of {len(names)} views, sources per view "
        f"{min(counts)} to {max(counts)}",
        flush=True,
    )
    start = time.monotonic()
    pycolmap.patch_match_stereo(args.output, options=options)
    print(f"RESULT stereo done in {time.monotonic() - start:.0f} s")


def surface(args: argparse.Namespace) -> None:
    _, model = largest_model(args.poses)
    o = orbit(model)
    args.output.mkdir(parents=True)
    fusion = pycolmap.StereoFusionOptions()
    fusion.min_num_pixels = args.min_views
    fused = args.output / "fused.ply"
    pycolmap.stereo_fusion(fused, args.dense, options=fusion, output_type="PLY")
    vertices, _ = read_ply(fused)
    unit = float(np.median(o["distance"]))
    offset = (positions(vertices) - o["target"]) / unit
    height = offset @ o["up"]
    radius = np.linalg.norm(offset - height[:, None] * o["up"], axis=1)
    keep = (radius < args.radius) & (height > args.bottom) & (height < args.top)
    print(f"RESULT fused {len(vertices)} points, {keep.sum()} near the orbit centre")
    write_ply(args.output / "subject_points.ply", vertices[keep])
    options = pycolmap.PoissonMeshingOptions()
    options.depth, options.trim = args.depth, args.trim
    raw = args.output / "surface_raw.ply"
    pycolmap.poisson_meshing(args.output / "subject_points.ply", raw, options)
    vertices, faces = read_ply(raw)
    kept = large_pieces(len(vertices), faces, args.min_piece)
    faces = faces[kept]
    # Upright axes: y up, z towards the first camera, 1 unit = median camera distance.
    offset = (positions(vertices) - o["target"]) / unit
    first = model.find_image_with_name(o["names"][0]).projection_center() - o["target"]
    ahead = first - (first @ o["up"]) * o["up"]
    ahead /= np.linalg.norm(ahead)
    upright = offset @ np.stack([np.cross(o["up"], ahead), o["up"], ahead], 1)
    used, faces = np.unique(faces, return_inverse=True)
    upright, faces = upright[used], faces.reshape(-1, 3)
    extent = np.ptp(upright, axis=0)
    mm = upright * args.height_mm / extent[1]
    out = np.zeros(len(mm), [("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    out["x"], out["y"], out["z"] = mm.T
    write_ply(args.output / "rough_model.ply", out, faces)
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    uses = np.unique(edges, axis=0, return_counts=True)[1]
    write_stl(args.output / "rough_model.stl", mm, faces)
    page = PAGE
    for azimuth in range(0, 360, 45):
        page += f"<figure><img src='gray_{azimuth:03d}.png' alt=''>"
        page += f"<figcaption>{azimuth}°</figcaption></figure>"
        cv2.imwrite(str(args.output / f"gray_{azimuth:03d}.png"), draw(mm, faces, azimuth, 5))
    (args.output / "preview.html").write_text(page + "</main></html>", encoding="utf-8")
    summary = {
        "faces": len(faces),
        "share_of_faces_kept": round(float(kept.mean()), 3),
        "extent_in_camera_distances": [round(float(v), 3) for v in extent],
        "open_edge_share": round(float((uses == 1).mean()), 4),
        "scale": f"arbitrary; height set to {args.height_mm} mm",
        "printable": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("RESULT", json.dumps(summary))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("stereo", help="depth maps on the GPU; slow")
    one.add_argument("--run", type=Path, required=True)
    one.add_argument("--size", type=int, default=960, help="longest image side in pixels")
    one.add_argument("--step", type=float, default=5.0, help="degrees between views")
    one.add_argument("--reuse", type=Path, help="copy view choice from this stereo run")
    one.add_argument("--sources", type=int, default=10)
    one.set_defaults(function=stereo)
    two = commands.add_parser("surface", help="fuse, crop, mesh and render")
    two.add_argument("--dense", type=Path, required=True)
    two.add_argument("--min-views", type=int, default=4)
    two.add_argument("--radius", type=float, default=0.4, help="crop, in camera distances")
    two.add_argument("--bottom", type=float, default=-0.45)
    two.add_argument("--top", type=float, default=0.4)
    two.add_argument("--depth", type=int, default=9)
    two.add_argument("--trim", type=float, default=7.0)
    two.add_argument("--min-piece", type=float, default=0.01, help="share of faces")
    two.add_argument("--height-mm", type=float, default=180.0)
    two.set_defaults(function=surface)
    for command in (one, two):
        command.add_argument("--poses", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
