# Roadmap

Use each milestone as an executable acceptance test. Mark partial results explicitly. Continue independent development when footage or hardware is unavailable.

| Stage | Deliverable | Acceptance test |
|---|---|---|
| M0 | Python package, CLI, uv-managed .venv and uv.lock, sample YAML, .gitignore and doctor | A clean uv sync --locked reproduces the setup and the diagnostic reports the project interpreter. Missing optional dependencies are reported accurately. No global changes. |
| M1 | Video and still ingestion, sharpness, exposure, duplicate filtering and reports | A generated test clip contains clear, blurred, duplicated and clipped frames. Confirm expected rankings, preserved resolution, timestamp mapping, deterministic reruns and errors on invalid inputs. Test rotation and a variable-rate fixture. |
| M2 | Camera reconstruction, coverage, movement diagnostics and optional segmentation | Reproject known synthetic points. On a static control inspect registered poses, overlap, split leakage, masks and missing sectors. Withhold an angle deliberately and check recapture guidance. |
| M3 | Classical dense reconstruction | Produce real depth maps, fused points, a mesh and gray inspection renders from a static control. Measure a known dimension excluded from calibration when available. |
| M4 | Printable baseline | Build a bust with base and verify STL and 3MF round trips. Test on broken meshes and a valid synthetic solid. Record Bambu Studio inspection separately. Print a small proof of the static control now, before any portrait work. |
| M5 | Real portrait | Produce a private local report with held-out contours, landmark overlays, regional weaknesses and recommended reshoots. Check likeness with the subject. |
| M6 (only if M5 misses the targets) | 2DGS and optional neural surface comparison | Reuse poses and splits. Compare gray geometry, resources and failure cases against M3. Keep the baseline available. |
| M7 (only if M5 misses the targets) | Adaptive facial refinement and experiment search | Demonstrate improvement or roll back. Verify budget enforcement and no final-test leakage. Include ablations for any priors or fusion. |
| M8 | Physical validation | Compare a print-scale face crop and full bust with gray renders. Record nozzle, layer height, orientation, seams, support marks and observed losses. |
| M9 | Local UI | Run the stable CLI through a local interface with progress, cancellation, resume, quality warnings and downloads. |

## Intended CLI

These commands define the interface to implement. Mark them as available only after tests pass.

    uv run --locked python -m portrait3d doctor
    uv run --locked python -m portrait3d demo --output runs/demo
    uv run --locked python -m portrait3d select --input /path/to/portrait.mov --output runs/pass01
    uv run --locked python -m portrait3d run --input /path/to/capture --backend classical --height-mm 180 --output runs/baseline
    uv run --locked python -m portrait3d compare --config configs/experiment.yaml
    uv run --locked python -m portrait3d export --run runs/baseline --formats stl 3mf --height-mm 180

Each stage must provide help, clear exit codes, a concise summary and a machine-readable manifest. `doctor`, `demo` and `select` are available. `run`, `compare` and `export` do not exist yet; `backends/sculpt/print_file.py` exports the print files meanwhile. Document sample capture layout, uv setup and optional activation, input privacy, known limitations and how to resume.
