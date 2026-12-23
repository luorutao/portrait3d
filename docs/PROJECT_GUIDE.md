# Portrait3D: project steps explained

[中文版](PROJECT_GUIDE_ZH.md)

Updated 2026-12-22. This guide explains the steps from filming to a printed bust, why each one is needed, and how far the project has got. [STATUS.md](../STATUS.md) has the latest progress.

## In one sentence

Film a walk around a person with an iPhone, calculate the 3D shape of the head on your own computer, and turn it into a single-colour bust about 180 mm tall that a Bambu Lab X2D can print.

The bust should be **recognizable without colour**, so accurate facial shape matters more than an attractive render.

## Overview

```
 Film → 1 Select frames → 2 Camera positions → 3 Isolate head → 4 Check movement
                                                                       ↓
 Print ← 9 Slice ← 8 Make solid ← 7 Check quality ← 6 Points and mesh ← 5 Depth
```

| Step | Input | Output | Runs on | State |
|---|---|---|---|---|
| 0 Film | Person | Video, photos | iPhone | Capture guide written |
| 1 Select frames | Video | Sharp images | CPU | **Finished and tested** |
| 2 Camera positions | Images | Where each image was taken | GPU and CPU | Pilot script works |
| 3 Isolate the head | Images, rough model | Head masks | CPU, includes AI | Pilot script works |
| 4 Handle head movement | Images, masks | Camera positions based on the head only | GPU and CPU | Used on the new footage |
| 5 Calculate depth | Images, positions | Distance of every pixel | GPU, slowest | Pilot script works |
| 6 Points and mesh | Depth maps | 3D surface | CPU | Pilot script works |
| 6b Refine detail | Surface, images | Cleaner detail | GPU and CPU, includes AI | Five rounds done; V5D3 chosen |
| 7 Check quality | Mesh, photos | Errors and reshoot advice | CPU and your eyes | Partly done: comparison pages and metrics, no absolute accuracy |
| 8 Make a solid | Mesh | STL and 3MF with a flat bottom | CPU | **Made; geometry checks pass** |
| 9 Slice and print | STL, 3MF | Physical bust | Bambu Studio, X2D | Trial slicing works; nothing printed yet |

"Finished" means it has a command, automated tests and documentation. "Pilot script" means it has worked on real video but has no tests yet, so results may be unreliable.

## Which steps need the GPU

| Step | GPU | What it is used for | Measured time (RTX 4070 Ti) |
|---|---|---|---|
| 0 Film | No | | |
| 1 Select frames | No | Decoding and scoring use the CPU | About 70 s for 472 frames at 1080p; a few minutes for 1,938 frames at 4K |
| 2 Camera positions | **Used** | Finding features and matching images; solving the positions is mostly CPU | 4K footage: about 2 min on the GPU, then 7 min of solving (239 images) |
| 3 Isolate the head | Optional | DAViD person outline, currently on the CPU | Part of the step 6b prediction |
| 4 Handle head movement | **Used** | Finding and matching features again, on the head only | About 1.5 min (239 images) |
| 5 Calculate depth | **Required** | All of it; COLMAP supports only NVIDIA CUDA here | Head at high resolution: about 23 min (101 images of 1.4 megapixels). Shoulders: about 7 min (72 images) |
| 6 Points and mesh | No | Fusion, Poisson and rendering use the CPU | A few minutes at most |
| 6b Refine detail with AI | Optional | DAViD runs on the CPU now; a GPU is faster but gives essentially the same result | About 6 min to predict (101 images) |
| Refinement V4A-V4C | Optional | Equation solving, surface fitting, voxel processing and averaging use the GPU; the rest the CPU | About 6 minutes, plus about 4 for the evaluation |
| 7 Check quality | Optional | Surface calculations when comparing versions | About 4 min |
| 8 Make a solid | No | Solid operations and checks use the CPU | About 3 min |
| 9 Slice and print | Not for calculation | Bambu Studio only uses it for display | |
| M6 Learned methods (optional) | **Needed** | Training gsplat or similar | Not measured |

**In short: steps 2, 4 and 5 use the GPU today, and only step 5 cannot run without it.** Steps 2 and 4 can run on the CPU, but much more slowly. The AI does not require a GPU.

**Total time:** three 4K clips, about 65 seconds together, take roughly an hour from frame selection to a model. Step 5 is about half of that.

Memory use is low: the whole card used about 1.3 GB during high-resolution work, out of 12 GB. Larger images need more memory and time. Only the NVIDIA driver is needed, not a system CUDA installation.

## Each step in detail

### Step 0: film

**What happens:** the person sits still while the operator walks around them with the phone.

**Why it matters:** later steps can only recover what was filmed. Areas that were blurred, overexposed, hidden or moving cannot be restored afterwards.

**Main rules:**

- The person stays still and the camera moves. Turning the phone on the spot does not work, because measuring distance requires seeing the same point from **different positions**.
- Film three passes: a full circle at eye level; a low front half circle for the chin and nostrils; a high front half circle for the crown.
- Use 4K, HDR off, the 1x lens, and locked focus and exposure.
- Use even light and a still background with visible detail.
- If you need real-world size, fix a ruler next to the person.

See [CAPTURE_GUIDE.md](CAPTURE_GUIDE.md) for the full procedure.

### Step 1: select frames

**What happens:** choose sharp, well exposed images, evenly spread around the head, from hundreds of video frames.

**Why it is needed:** many frames are blurred or almost identical to the one before. Using them all is slower and adds noise.

**How it works:**

1. Read each frame's exact time, rotation and colour information. HDR is converted to ordinary 8-bit images.
2. Score every frame quickly at reduced size for sharpness, clipping and duplication. The centre counts more, so a sharp background does not hide a soft face.
3. Compare sharpness only with frames up to one second away, because sharpness values from different scenes are not comparable.
4. Divide the video evenly by **change of view**, not by time, so pauses do not use up the quota.
5. Take several candidates per section, compare them again at original resolution, and keep the sharpest.

**Output:** images, the reason for keeping or rejecting every frame, a contact sheet, and advice on capture problems. The original video is only read, never changed.

### Step 2: calculate camera positions

**What happens:** work out where each image was taken from and in which direction, together with the lens focal length and distortion.

**How it works:** find small distinctive points in each image (SIFT features), then find the same point in other images. Seeing one point at different places in several images reveals where the cameras were. This is called structure from motion, and it uses the open-source program COLMAP.

**How to judge the result:**

- **Registration rate:** the share of images whose position was found. Closer to 100% is better.
- **Reprojection error:** how many pixels the calculated 3D points miss by when drawn back into the images. Lower is better.
- **Angular gap:** the largest empty section of the circle, in degrees.

### Step 3: isolate the head

**What happens:** mark which pixels in each image belong to the person, and which to the head.

**Why it is needed:** background can leak into the model. The head and body may also move separately, so they need separate treatment.

**How it works:**

- Project the 3D points found so far back into each image to locate the head, then **crop only that area and process it at higher resolution**.
- Use the AI model DAViD to outline the person and remove the background.

### Step 4: handle head movement

**What happens:** work out the camera positions from the head alone, not from the whole picture.

**Why it is needed:** most feature points fall on clothing and the body. If the head turns slightly on the shoulders, or the pose changes between clips, positions based on the whole picture are wrong for the face. The result is noise and holes.

**How it works:**

1. Hide everything except the head and find features only there.
2. Choose image pairs by viewing direction, so that different clips are matched thoroughly.
3. Keep the lens focal length fixed while solving the positions. With little data, a free focal length distorts the result.
4. Compare the old and new positions with a small depth trial. **Use whichever lets more pixels agree between views.**

**Limit:** this only handles movement of the head as a whole. Changes of expression, blinking and talking cannot be fixed; film again.

### Step 5: calculate depth (dense reconstruction)

**What happens:** find how far every pixel in each image is from the camera.

**How it works:** compare the same small patch of skin from neighbouring angles and find the distance at which they match best (PatchMatch stereo). It runs twice: the first pass only checks that the images match, and the second also requires agreement between views.

**What is difficult:** skin is smooth with little texture, and hair is fine and shiny. Both tend to produce noise and holes.

**This step uses the GPU most.** On an RTX 4070 Ti, 70 images at 960 pixels took about 7 minutes.

### Step 6: build the point cloud and mesh

**What happens:**

1. Merge all depth maps, keeping only points that several views agree on. This gives a point cloud.
2. Crop everything except the head and shoulders.
3. Connect the points into a surface with the Poisson method.
4. Remove surface that is too far from measured points. **Areas that were not seen stay open; nothing is invented.**

**Output:** a 3D model, gray renders from 8 angles, and a local preview page.

### Step 6b: refine detail with AI

**What happens:** reduce noise on the skin and make the eyes, nose and lips clearer.

**How it works:** DAViD, an open-source Microsoft model, predicts which way the skin surface faces in each image. Predictions from dozens of angles are averaged and used to refine the surface.

**Division of work:** measurement decides shape larger than about 25 mm, and only finer detail follows the AI. Detail in this version is therefore **partly inferred**. The model's information file says so, and a purely measured version without AI is kept as well. Unseen areas stay open.

The project keeps four separate models, and none overwrites another:

1. Original reconstruction, before any repair
2. High-resolution master, never reduced to suit the printer
3. Refined face
4. Print-optimized version

### Step 7: check quality

**What happens:** judge whether the model is accurate and looks like the person.

- Keep some photos out of the reconstruction and use them to check outlines and feature positions.
- Assess the eyes, nose, mouth, chin, ears and hairline separately.
- Find where data is missing and give specific reshoot advice.
- You make the final decision on likeness, from the gray renders and the print.

**Accuracy target:** 0.5–1.0 mm error at life size, with an experimental 0.2–0.5 mm for key features. These are targets, not results. Absolute accuracy cannot be claimed without a reference measurement, such as a ruler or a scanner.

### Step 8: make a printable solid

**What happens:** the mesh is only a shell with holes, but a printer needs a closed solid.

1. Find tiny folds where the surface passes through itself, flatten only those, and record the movement.
2. Close the bottom and cut it flat, at the lowest height where all of it touches the bed. There is no separate base.
3. Scale evenly to the chosen height, 180 mm by default.
4. Export STL and 3MF, then read them back to check size, volume, holes, crossings, floating parts, thin areas and balance.
5. Also cut out a small piece with the eyes, nose and mouth at final scale.

`backends/sculpt/print_file.py` does this. See E016 in [EXPERIMENTS.md](EXPERIMENTS.md) for V5D3.

If an eye or the nose is missing, it is not quietly filled in. The project asks for a reshoot.

### Step 9: slice and print

1. Choose orientation and supports in Bambu Studio, keeping supports and seams off the face where possible.
2. Print a small sample of the nose, mouth and eyes first.
3. Start with a 0.4 mm nozzle, and try 0.2 mm if more detail is needed.
4. The X2D's auxiliary nozzle can print a separate support material.
5. Record how the print differs from the gray renders.

You always start the print yourself. The program never submits a job.

## Development milestones

| Milestone | Content | Steps | State |
|---|---|---|---|
| M0 | Environment, command line, system check | Preparation | Done |
| M1 | Frame selection and reports | 1 | Done |
| M2 | Camera positions, coverage, head movement, segmentation | 2–4 | Pilot scripts only |
| M3 | Dense reconstruction | 5–6 | Pilot scripts, used for the real portrait |
| M4 | Printable baseline, plus a small print of a static object | 8–9 | STL and 3MF of the real portrait exist; nothing printed, no static object yet |
| M5 | Real portrait and likeness check | 0–7 | V5D3 chosen; no reference measurement, so no accuracy claim |
| M6 | Try learned reconstruction methods | 5–6 | Only if M5 misses its targets |
| M7 | Face refinement and parameter experiments | 6–7 | Only if M5 misses its targets |
| M8 | Full physical validation | 9 | Not started |
| M9 | Local user interface | All | Not started |

[ROADMAP.md](ROADMAP.md) lists the acceptance tests.

## Results so far

### First trial: one 1080p clip of 15.75 seconds

- 210 images joined into a full circle. The head, nose, ears, hairstyle and collar are visible, but the person is **not recognizable**.
- Two poor settings were found: images were halved in size before processing, and the depth tolerance was too loose.

### Second trial: three 4K clips at eye level, low and high

- All 239 images received a position: a full circle at eye level, plus low and high front arcs of about 165 degrees each. The head is about 3 times taller in pixels than in the first trial.
- **Problem found:** the clips were only weakly connected. Just 12 of 16,800 head points were seen by two clips, and most depth results contradicted each other. The first model based on whole-picture positions was therefore dropped.
- With positions based on the head alone, 1,486 head points are shared between clips, and 218 images are usable.
- In a small trial on the same 43 views, the share of head pixels confirmed by other views rose from 9% to 66%, measured in the middle of the image and with a refitted lens. With a fixed lens it was 59%.
- The full calculation used 98 sharper images. The share was 44%: 47%, 47% and 33% for the three clips. The image sizes differ, so do not compare it with the 66%.
- The shoulders do not align closely with the head, so there may be a step at the neck. You still need to judge the likeness.

**Lesson:** "every image was positioned" does not mean the positions are accurate. Also check how many points different clips share, and whether depths agree.

[EXPERIMENTS.md](EXPERIMENTS.md) records the numbers from each trial.

## How to run it

Run these commands in a **terminal**. First go to the project folder:

```bash
cd ~/projects/portrait3d
```

### Finished commands

```bash
# Check the computer
uv run --locked python -m portrait3d doctor

# Self-test on synthetic video
uv run --locked python -m portrait3d demo --output runs/my-demo

# Step 1: select frames
uv run --locked python -m portrait3d select \
    --input ~/portrait3d-captures/CAPTURE_FOLDER \
    --output runs/private/test01
```

### Pilot scripts

This is the basic route. The scripts for head-only positions, high-resolution crops and AI refinement are still changing and will be added once they settle.

```bash
# First use: install the GPU reconstruction environment
uv sync --locked --project backends/colmap

# Step 2: camera positions
uv run --locked --project backends/colmap python backends/colmap/pilot_poses.py \
    --run runs/private/test01 --output runs/private/test01-poses

# Step 5: depth, slow
uv run --locked --project backends/colmap python backends/colmap/pilot_dense.py stereo \
    --run runs/private/test01 --poses runs/private/test01-poses \
    --output runs/private/test01-dense

# Step 6: mesh and preview
uv run --locked --project backends/colmap python backends/colmap/pilot_dense.py surface \
    --poses runs/private/test01-poses --dense runs/private/test01-dense \
    --output runs/private/test01-model

# View it in the browser
xdg-open runs/private/test01-model/preview.html

# Step 8: print files (V5D3)
uv run --locked --project backends/sculpt python backends/sculpt/print_file.py \
    --model runs/private/v5d-4/v5d3.npz --baseline runs/private/v4c-baseline/v4c.npz \
    --height-mm 180 --output runs/private/print-01
```

Use a new output folder name each time. Existing results are not overwritten.

## Folder layout

| Location | Content |
|---|---|
| `src/portrait3d/` | Finished program |
| `tests/` | Automated tests, synthetic footage only |
| `backends/colmap/` | GPU reconstruction environment and pilot scripts |
| `backends/david/` | DAViD environment and detail refinement script |
| `backends/regions/` | Finds hair, skin and facial features |
| `backends/sculpt/` | Five rounds of refinement, comparison pages and print files, with tests |
| `configs/select.yaml` | Frame selection settings |
| `docs/` | Requirements, architecture, capture, privacy, licences and experiments |
| `runs/private/` | Results from real people, kept out of Git |
| `~/portrait3d-captures/` | Suggested place for original videos, outside the project |

## Privacy

- All video processing and 3D reconstruction happens on this computer. The program uploads nothing.
- Images, videos, meshes, print files and gray renders of real people are private. They stay out of Git and GitHub, which hold only code and documentation.
- Images pasted into a chat are sent to the AI service, so describe results in words where possible.

See [PRIVACY.md](PRIVACY.md).

## Does it use AI?

Yes, but only in two supporting roles, and entirely on this computer:

| Task | AI? | Tool |
|---|---|---|
| Frame selection, camera positions, depth, mesh | No | FFmpeg, OpenCV, COLMAP |
| Person outline, direction of the skin surface | **Yes** | DAViD, open source from Microsoft, MIT licence; fine facial relief in V4B and V4C also follows it |
| Finding hair, skin, clothing and facial landmarks | **Yes** | MediaPipe, open source from Google, Apache 2.0; it labels regions and creates no shape |

Generative AI that guesses a whole face is not used, because a guessed face may look good without being the person.

Later versions may add SAM 2 (segmentation), LightGlue (feature matching) or gsplat (surface reconstruction). Research-only tools stay out of the main pipeline so that commercial use remains possible. See [LICENSES.md](LICENSES.md).

## Third round: V1, V2 and V3

V1 conservative, V2 balanced and V3 sculpture are each made from the same measured model. Every region has its own smoothing strength and a limit on how far a point may move. This step uses only the CPU; the extra depth for the back of the head took about 6 minutes on the GPU. A local page compares five versions side by side. Print preparation waits until one is chosen. See E012 in [EXPERIMENTS.md](EXPERIMENTS.md).

## Fourth round: V4A, V4B and V4C

V3 was the preferred version, but small pits, bumps and fragments remained. The fourth round starts from V3:

| Version | What it does | What is not measured |
|---|---|---|
| V4A geometric restoration | Finds pits, bumps and fragments and draws a heatmap first, then removes fragments, closes small tunnels and rebuilds bad patches from reliable surroundings | Areas the camera missed are still filled in |
| V4B AI-assisted | Rebuilds the face of V4A: positions are measured, relief narrower than about 4.5 to 12 mm (by region, print size) follows DAViD | Fine facial relief |
| V4C professional sculpture | Combs the hair of V4B along the strands and makes neck and clothing calmer | Hair the camera missed is artistic; seen hair also gets faint added clumps |

- Choose "来源" (origin) on the page to see what is measured, filled in, guided by AI or artistic.
- Every calculation that suits the GPU runs there; the equation solver is about 60 times faster. It also works without a GPU, only slower.
- Google's parametric head model GNM was tried. It was worse than plain geometry on most held-out regions, so it is not used.
- Print preparation waits until a version is chosen. See E013 in [EXPERIMENTS.md](EXPERIMENTS.md).

## Fifth round: three places only (V5A, V5B, V5C)

V4C was chosen as the reference and frozen. This round changes only the lower cheeks, the nose tip and the eyes. No other point moves.

- Eyelid opening, iris position and gaze come from the photos. Eyeball curvature, lid thickness and engraving are sculpted.
- V5A has no engraved iris, V5B a shallow iris and pupil, and V5C deeper ones, like a classical sculpture.
- The V5C eyes looked mechanical and too wide open, so V5D1 to V5D3 keep the V4C eyelids and make only shallow changes inside the opening.
- **V5D3 was chosen in the end**; the print files are made from it.
- See E014 and E015 in [EXPERIMENTS.md](EXPERIMENTS.md).

## Glossary

| Term | Meaning |
|---|---|
| Frame | One still picture from a video |
| Feature point | A small distinctive spot in an image, such as a mole, fabric pattern or book corner |
| Pose | The position and direction of a camera |
| Reprojection error | Distance in pixels between a 3D point drawn back into an image and where it was seen |
| Depth map | An image that stores how far each pixel is from the camera |
| Point cloud | Many 3D points that are not yet joined into a surface |
| Mesh | A surface made of small triangles; an STL file is a mesh |
| Gray render | A picture of the model without colour, closest to a single-colour print |
| Mask | A black and white image marking which pixels belong to the subject |
| Normal | The direction a point on the surface faces, used to describe fine relief |
