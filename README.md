# Portrait3D

Turns smartphone footage of a person into a printable portrait bust, entirely on your own machine.

**Working now:** frame selection from video and photos (`doctor`, `demo`, `select`).
**Working as scripts, tried on one real person:** camera poses, dense reconstruction, refinement, and STL and 3MF export, in `backends/`.
**Not built yet:** one command that runs everything, and a validated physical print. See [STATUS.md](STATUS.md).

This repository holds code and documentation only. Photos, videos and 3D models of people never belong in it.

## Set up

You need Ubuntu, [uv](https://docs.astral.sh/uv/getting-started/installation/) and FFmpeg (`sudo apt install ffmpeg`).

    uv sync --locked
    uv run --locked python -m portrait3d doctor
    uv run --locked python -m portrait3d demo --output runs/demo

uv creates `.venv` with the pinned Python. You do not need to activate it. `demo` makes synthetic footage with known defects and checks that selection handles it.

## Select frames from a capture

Read [docs/CAPTURE_GUIDE.md](docs/CAPTURE_GUIDE.md) before filming. Keep captures outside this folder:

    ~/portrait3d-captures/2027-01-10-control/
        main.mov              one continuous pass; each video is its own group
        closeups/IMG_0001.HEIC    each folder of photos is one group

Then run:

    uv run --locked python -m portrait3d select \
        --input ~/portrait3d-captures/2027-01-10-control \
        --output runs/private/control-01

Inputs: MOV, MP4, M4V, HEIC, JPEG, PNG and TIFF. Originals are only read.

| Output | Content |
|---|---|
| `images/` | Selected frames, upright, original resolution, PNG |
| `selected.json` | Source, frame number and time of each image |
| `frames.csv` | Measurements, verdict and reason for every frame |
| `report.html` | Contact sheet, capture problems and how to fix them |
| `manifest.json` | Settings, hashes, tool versions, timing, status |

Useful options:

- `--roi 0.25,0.15,0.5,0.6` sets the face region if the face is not central.
- `--include main.mov:120` and `--exclude main.mov:300-360` override the choice.
- `--config configs/select.yaml` changes thresholds.
- `--resume` continues an interrupted run. It refuses if the input, settings or tools changed.

Existing results are never overwritten; use a new `--output` each time.

Exit codes: 0 success, 1 a check failed, 2 usage, 3 invalid input, 4 missing tool, 5 output conflict, 6 no usable frame, 130 interrupted.

## GPU reconstruction backend

COLMAP with CUDA lives in its own environment and needs only the NVIDIA driver:

    uv sync --locked --project backends/colmap
    uv run --locked --project backends/colmap python backends/colmap/verify_dense.py --output runs/verify-colmap

The check reconstructs a synthetic shape of known size and takes under a minute on an RTX 4070 Ti.

## Print files

`backends/sculpt/print_file.py` turns a refined mesh into closed solids in millimetres, standing upright:

    uv sync --locked --project backends/sculpt
    uv run --locked --project backends/sculpt python backends/sculpt/print_file.py \
        --model runs/private/<run>/v5d3.npz --baseline runs/private/v4c-baseline/v4c.npz \
        --height-mm 180 --output runs/private/print-01

| Output | Content |
|---|---|
| `bust.3mf`, `bust.stl` | The bust. Prefer the 3MF, which states its unit |
| `proof-eyes-nose-mouth.3mf`, `.stl` | Small piece at final scale. Print it first |
| `origin.npz` | For every point: measured, guided by AI, artistic, repaired, sculpted or cut |
| `report.json` | Transform, checks and hashes |

The bottom is cut flat at the lowest height where all of it touches the bed. Both files are read again and compared. The program never starts a print; open the 3MF in Bambu Studio yourself.

## Known limits

- Quality thresholds were set on synthetic footage and are not yet tuned on real captures.
- Subject movement, blinking and angular coverage are not measured yet. They need camera poses (M2).
- HDR video is tone mapped to 8 bits. Film in SDR instead.
- RAW (DNG) photos are not supported.

## Development

    uv run --locked python -m pytest -q
    uv run --locked ruff check
    uv run --locked ruff format --check
    (cd backends/colmap && uv run --locked python -m pytest -q)
    (cd backends/sculpt && uv run --locked python -m pytest -q)

All project steps explained: [English](docs/PROJECT_GUIDE.md), [中文](docs/PROJECT_GUIDE_ZH.md).

More: [requirements](docs/REQUIREMENTS.md), [architecture](docs/ARCHITECTURE.md), [roadmap](docs/ROADMAP.md), [privacy](docs/PRIVACY.md), [licences](docs/LICENSES.md), [experiments](docs/EXPERIMENTS.md).
