# Licences

Checked on 2026-12-22. This is an engineering inventory, not legal advice. Review it again before any commercial release.

**Rule:** the default pipeline uses only components that allow commercial use. Anything limited to research stays optional, in its own environment under `backends/`.

## In use

| Component | Version | Licence | Note |
|---|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause and others | |
| opencv-python-headless | 5.1.0.95 | Apache-2.0 | Wheel bundles FFmpeg libraries (LGPL) |
| pillow | 13.0.0 | MIT-CMU | |
| pi-heif | 1.4.0 | BSD-3-Clause | Bundles libheif and libde265 (LGPL). Decode-only; chosen over pillow-heif to avoid its bundled GPL encoder |
| pydantic, pydantic-core | 2.14.4, 2.50.5 | MIT | |
| annotated-types, typing-inspection | 0.8.0, 0.4.5 | MIT | |
| typing-extensions | 4.16.0 | PSF-2.0 | |
| PyYAML | 6.0.5 | MIT | |
| pytest, ruff | 9.2.0, 0.17.8 | MIT | Development only |
| FFmpeg | Ubuntu 8.0.1 | GPL build | Separate program, not distributed with this project |
| pycolmap-cuda12 | 4.2.1 | BSD-3-Clause | Isolated in `backends/colmap`; third-party parts not yet audited |
| cuda-toolkit, nvidia-cuda-runtime-cu12, nvidia-curand-cu12 | 12.9 | NVIDIA proprietary terms | Isolated in `backends/colmap`; check redistribution terms before shipping |

| onnxruntime | 1.32.0 | MIT | Isolated in `backends/david`; licence not re-read |
| scipy | 1.18.1 | BSD-3-Clause | In `backends/david`, `backends/colmap` and `backends/sculpt`; licence not re-read |
| PyYAML | 6.0.5 | MIT | Also in `backends/colmap` |
| mediapipe | 1.5.0 | Apache-2.0 | Isolated in `backends/regions`, run without network access |
| numba | 0.68.1 | BSD-2-Clause | Isolated in `backends/sculpt`; licence not re-read |
| scikit-image, networkx, lazy-loader, tifffile | 0.26.0, 3.7, 0.6, 2026.12.12 | BSD-3-Clause | In `backends/sculpt`; package metadata |
| ImageIO | 2.39.0 | BSD-2-Clause | As above |
| cupy-cuda12x | 14.3.0 | MIT | GPU arrays in `backends/sculpt`; package metadata |
| cuda-core, cuda-bindings, cuda-pathfinder, nvmath-python | 1.3.1, 12.9.11, 1.10.2, 1.1.0 | Apache-2.0 | Needed by cupy; package metadata |
| nvidia-cuda-runtime-cu12, nvidia-cuda-nvrtc-cu12 | 12.9.79, 12.9.86 | NVIDIA proprietary terms | Isolated in `backends/sculpt`; check redistribution terms before shipping. The code also runs without them, on the CPU |
| manifold3d | 4.0.0 | Apache-2.0 | Solid operations for the print files in `backends/sculpt`; package metadata |
| Bambu Studio | 2.9.2.65 | AGPL-3.0 | Separate program for slicing, not distributed; licence not re-read |
| ExifTool | 13.70 | Perl licence (Artistic or GPL) | Separate program in the user cache, not distributed; licence not re-read |

### Pretrained models

| Model | Licence | Source |
|---|---|---|
| DAViD surface normals, ViT-L/16 | MIT | [microsoft/DAViD](https://github.com/microsoft/DAViD), model card and README read |
| DAViD soft foreground segmentation, ViT-L/16 | MIT | As above |
| MediaPipe `face_landmarker.task` | Apache-2.0 | Google; hash checked in `backends/regions/predict.py` |
| MediaPipe `selfie_multiclass_256x256.tflite` | Apache-2.0 | As above |
| GNM Head (parametric head) | Apache-2.0 | [google/GNM](https://github.com/google/GNM). Only used to test it as a prior; rejected, no result contains it (E013) |

Weights are stored in `~/.cache/portrait3d/david`, and their hashes are checked in `backends/david/predict.py`. DAViD was trained on synthetic people.

## Candidates

"Upstream" means the licence file in the official repository was read on the date above. "Unverified" entries must be checked before use.

| Component | Licence | Commercial use | Source |
|---|---|---|---|
| SAM 2 | Apache-2.0 | Yes | Upstream |
| LightGlue, code and weights | Apache-2.0 | Yes, but not with SuperPoint | Upstream |
| ALIKED or DISK features, for LightGlue | BSD-3-Clause; Apache-2.0 | Yes | As stated in the LightGlue README |
| gsplat | Apache-2.0 | Yes | Upstream |
| Open3D, Trimesh | MIT | Yes | Upstream |
| Sapiens2 | Sapiens2 License | Custom terms. No general commercial ban seen, but users must accept an agreement and biometric processing is prohibited; not used | Upstream |
| VGGT | VGGT License | Code and the separate VGGT-1B-Commercial checkpoint only, with use limits; the original checkpoint is non-commercial | Upstream |
| OpenMVS | AGPL-3.0 | Strong copyleft; keep as an optional external program | Upstream |
| PyMeshLab | GPL-3.0 | Copyleft; prefer Manifold and Trimesh | Unverified |
| Blender | GPL | External program only | Unverified |
| **SuperPoint, code and weights** | Magic Leap | **No, research only** | Upstream |
| **2D Gaussian Splatting and its rasterizer** | Inria/MPII | **No, research only** | Upstream |
| **DECA** | Max Planck | **No, research only** | Upstream |
| **MICA** | Max Planck | **No, research only**; also needs FLAME and InsightFace weights | Upstream |
| **InsightFace pretrained models** | Non-commercial research terms | **No, research only** | Upstream README |
| FLAME 2023 Open | CC-BY-4.0 | Yes, but the download needs a personal account | Upstream licence page |
| FLAME, other releases | Non-commercial | **No, research only** | Upstream licence page |
| **MoGe weights** | CC BY-NC-SA | **No, research only** | Upstream |
| NeuS2 | Unknown | Assume no | Unverified; no licence file at the expected path |
