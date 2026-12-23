# Status

Updated 2026-12-22.

- **Last successful stage:** print files of the chosen version V5D3 ([E016](docs/EXPERIMENTS.md)). Nothing has been printed.
- **Last finished milestone:** M1, frame selection. The later stages run on real footage through scripts in `backends/`.
- **Next acceptance test:** M2. Reproject known synthetic points through the full pipeline, then inspect poses and coverage on a real capture of a static control object.

| Milestone | State |
|---|---|
| M0 Package and environment | Done |
| M1 Ingestion and selection | Done; also run on one real iPhone clip (E003) |
| M2 Camera reconstruction | Not started as a tested stage; pilot scripts in `backends/colmap`; clips captured separately need head-only poses (E007) |
| M3 Dense reconstruction | Pilot scripts; used for the real portrait |
| M4 Printable baseline | STL and 3MF export with checks works (`backends/sculpt/print_file.py`); the static control object and a real print are missing |
| M5 Real portrait | V5D3 chosen by the user; no reference measurement, so no accuracy claim |
| M6-M7 | Not started |
| M8 Physical validation | Not started |
| M9 Local interface | Not started |

## Verified on this machine

- Ubuntu 26.04.1, RTX 4070 Ti (12,282 MiB), driver 595.112.07, uv 0.13.10, Python 3.12.16, FFmpeg 8.0.1. No system CUDA toolkit; none needed so far.
- 70 tests pass, including rotation, variable frame times, HLG, invalid input, reruns, resume and the six findings of the first [external review](docs/REVIEWS.md).
- `doctor`, `demo` and `select` run with exit code 0.
- A clean copy of the M1 files installed with `uv sync --locked` and passed the 45 tests of that time.
- Backend tests: 29 in `backends/colmap`, 55 in `backends/sculpt`. The comparison page was exercised in headless Chrome on a made-up shape.
- V1-V3 ([E012](docs/EXPERIMENTS.md)) and V4A-V4C ([E013](docs/EXPERIMENTS.md)) of the real capture exist. The user chose V4C, which is frozen. V5A-V5C ([E014](docs/EXPERIMENTS.md)) change only its lower cheeks, nose tip and eyes. V5C eyes were rejected as artificial. V5D1-V5D3 ([E015](docs/EXPERIMENTS.md)) keep the V4C eyelids; the user chose V5D3.
- Print files of V5D3 pass every geometry check after being read again: 180.0 mm tall, one closed part, no surface passing through itself, the whole bottom on the bed. Bambu Studio 2.9.2.65 reads the file as one manifold part of the same size and slices it offline.
- `backends/colmap` performs GPU patch-match stereo on synthetic images ([E001](docs/EXPERIMENTS.md)).

## Not verified

- Memory of this machine. The kernel crashed twice on 2026-12-22 with stray bits in values that should be zero (bit 48 both times). Run a memory test before trusting long jobs.
- Selection quality on real footage. One real clip ran without errors, but its chosen frames have not been reviewed and the thresholds still come from synthetic clips.
- HEIC photos. The decoder is installed, but there is no synthetic HEIC fixture.
- Tone quality of real iPhone HDR. A Dolby Vision profile 8 clip decodes and is tone mapped, but nobody has judged the result.
- A real print. Strength, supports, seams and the visibility of the shallow iris are unknown.
- Automatic orientation and support previews. Supports are set in Bambu Studio.

## Decisions

- Frames are spread evenly over apparent view change, not time, so pauses do not use up the target. Apparent change is not a camera angle; M2 must measure real coverage.
- Sharpness is compared with neighbouring frames, because absolute sharpness depends on content. A clip that is soft throughout is reported, not rejected.
- `pi-heif` replaces `pillow-heif` to avoid a bundled GPL encoder.
- The bust stands on a flat cut instead of a separate pedestal, as the user asked: the whole bottom touches the bed.
- `run`, `compare` and `export` are absent from the CLI until they work.

## Fixed on the way

- The frame-number bar code in synthetic clips made some duplicates look different. It now uses Gray code.
