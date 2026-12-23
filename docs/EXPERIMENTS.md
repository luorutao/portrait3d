# Experiments

One entry per comparison or measured check. Record failures too. Use only aggregate numbers from real captures. Change one factor at a time, and keep the split, scale and evaluation code the same between candidates.

## Template

- **ID, date, question**
- **Setup:** input, split, seed, versions, command
- **Changed factor**
- **Results:** metric, unit, sample count, resources
- **Decision**, and what remains uncertain

## E001, 2026-12-22: does pycolmap-cuda12 do real GPU dense reconstruction?

- **Setup:** pycolmap-cuda12 4.2.1, Python 3.12.16, RTX 4070 Ti, driver 595.112.07, no system CUDA toolkit. Synthetic textured ellipsoid (150 x 230 x 190 mm) before a textured wall; 9 views of 640 x 480 px over 64 degrees; poses estimated, not given. Scale and frame come from the true camera centres. Seed 0. Command: `backends/colmap/verify_dense.py`.
- **Results:**

| Measure | Value |
|---|---|
| Registered views | 9 of 9 |
| Mean reprojection error | 0.08 px at 640 x 480 |
| Geometric depth maps | 9 |
| Fused points on the body | 16,772 |
| Distance to true surface, median / p95 | 0.19 mm / 0.42 mm |
| Facing surface with a point within 2 mm | 100% of samples |
| Peak GPU memory of the process | 888 MiB |
| Patch-match time | 37 s |

- **Decision:** adopt this backend for M2 and M3.
- **Limits:** the scene is ideal: dense texture, no noise, no lens distortion, nothing moves. These numbers show that the software works. They do **not** predict accuracy on a face. Distances are point to surface, for points nearer the body than the wall, which hides large outliers.
- **Earlier attempts:** 17 views at 960 x 720 px did not finish within a 200 s limit, so the scene was reduced. A first point-count threshold set for that larger image failed and was replaced by surface coverage. Dense time on real 4K captures is unknown and may be long; pilot it at reduced size.

## E002, 2026-12-22: selection speed on 4K HDR

- **Setup:** synthetic 4 s clip, 3840 x 2160, 30 fps, 10-bit HEVC HLG, 120 frames, target 20.
- **Results:** 27.9 s wall time, 1.7 GB peak memory of the Python process.
- **Decision:** acceptable. A 60 s clip may take several minutes; this was not measured.

## E003, 2026-12-22: can one casual handheld clip be reconstructed?

- **Setup:** real portrait clip, 1080 x 1920, about 30 fps, 15.75 s, Dolby Vision HDR, 472 frames. `select` with defaults, then an ad hoc pose pilot in `backends/colmap` (not yet a pipeline stage). Seed 0. Only aggregate numbers were inspected.
- **Selection:** 142 frames selected; 60 rejected as blurred, 39 of them between 6 and 8 s. Warnings: `hdr_source`, `brightness_drift`. 71 s wall time.
- **Poses:**

| Run | Matching | Largest model | Second model | Median / p95 reprojection error, largest |
|---|---|---|---|---|
| A: every second image, 71 | Exhaustive | 51 views | 17 views | 0.79 / 1.93 px |
| B: all 142 images | Sequential, overlap 25, no loop closure | 89 views, 0.2-4.7 s and 10.5-15.6 s | 54 views, 7.4-12.0 s | 0.87 / 1.96 px |

- **Reading:** the camera did circle the subject, but the track breaks at about 4.7-7.4 s. The largest model leaves about 154 degrees of azimuth uncovered. Camera height varies by only about 9 degrees, so the crown and the underside of the chin are poorly covered. Runs A and B differ in two factors, so they do not compare matching methods.
- **Decision:** ask for a new capture before spending GPU time on dense reconstruction.
- **Unknown:** whether the subject moved relative to the background.
- **Superseded on poses by E004:** adding every frame from the break and matching more pairs joined the full circle.

## E004, 2026-12-22: rough model from the same clip

- **Setup:** as E003, plus all frames from 4.5 to 7.6 s, including blurred ones: 210 images. Lower SIFT contrast threshold (0.0035), 6,870 chosen pairs (30 neighbours plus every 4th image against each other), minimum 20 pose inliers. Then patch-match on 70 views, the sharpest in every 5 degrees, 960 px long side, 10 sources, 3 iterations. Scripts: `backends/colmap/pilot_poses.py` and `pilot_dense.py`.
- **Poses:** 210 of 210 views in one model; largest azimuth gap 9 degrees; elevation 5 to 11 degrees; reprojection error median 1.02 px, p95 2.12 px. Several factors changed at once, so the cause of the improvement is not isolated.
- **Dense:** 419 s; 151,700 fused points with at least 4 views, 94,823 near the subject.
- **Limits:** no subject mask, no scale, no ground truth, crown and chin underside seen only at grazing angles. The mesh is open and not printable. Its likeness has not been judged; only the user may view it.
- **Failed attempt:** automatic source selection aborted because it referred to views that had not been exported. Sources are now listed explicitly.
- **User review:** head, nose, eye sockets and ears are in place, but the person is not recognizable. Noisy surface; large holes in the hair, crown and sides.

## E005, 2026-12-22: does correcting for head movement help?

- **Question:** in E004, sparse points on the head had a higher error than the rest (median 1.43 against 0.98 px). Is that head movement?
- **Setup:** head masks projected from the rough model. Dense stereo repeated with the same views, sources and settings, changing only the poses. Metric: share of head-mask pixels whose depth passes the geometric consistency check. It is a proxy, not accuracy.
- **Attempt A, solving poses from head features alone:** rejected. Focal length drifted from 1.17 to 0.92 image widths and the geometry collapsed. Its apparent 30 degree head rotation was an artefact.
- **Attempt B, small corrections with fixed calibration** (`pilot_refine.py`):

| Azimuth from first view | Before | After |
|---|---|---|
| -45 to 0 | 0.71 | 0.73 |
| 0 to 45 | 0.70 | 0.68 |
| 45 to 90 | 0.44 | 0.54 |
| -90 to -45 | 0.72 | 0.65 |
| All, median | 0.432 (70 views) | 0.465 (69 views) |

- **Decision:** not adopted. The front does not improve, results are mixed elsewhere, and only 40 of 69 views got better.
- **Reading:** movement does not look like the main cause of the noise. The test does not exclude small movement or changes of expression.
- **Incident:** COLMAP aborted because one view had no head points to bound its depth. The script now skips such views.

## E006, 2026-12-22: checks on E004, and DAViD normals

- **Settings found to be poor:** images were processed at half size, leaving the head about 275 px tall, and fusion accepted 1% depth error, about 5 mm at 50 cm. Neighbouring views disagreed by a median of 0.22% and a 90th percentile of 0.99% of distance.
- **Ruled out:** a smooth per-image warp, as from stabilization, explains none of the residual (cross-validated).
- **Refinement:** DAViD normals averaged over views, applied below about 25 mm. Angle to predictions in held-out views fell from 32 to 19 degrees. This measures agreement with DAViD, not accuracy. DAViD reports a median error of about 12 degrees on faces.

## E007, 2026-12-22: three 4K clips

- **Setup:** eye level, low and high passes; 1,938 frames; 239 selected. HDR was on.
- **Full-scene poses:** 239 of 239 registered, median error 1.00 px. This looked good but was misleading: only 12 of 16,797 head points were seen by two clips. Only every fourth image was matched across clips, and most features lie on the body.
- **Full dense run on those poses:** head 101 crops of 1.4 megapixels in 1,359 s; shoulders 72 views in 439 s. Only about 9% of person pixels in the head crops passed the consistency check, so the result was dropped.
- **Head-only poses** (`pilot_head_poses.py`, fixed calibration): main model 186 of 239 views, 20,577 points, 1,458 shared between clips, median error 0.98 px, largest azimuth gap 76 degrees.
- **Trial on 43 common views, 0.4 megapixels:** share of head pixels passing the consistency check was 0.089 with full-scene poses, 0.586 with head-only poses and fixed focal length, and 0.659 with head-only poses and free focal length (0.62, 0.72 and 0.38 for the three clips).
- **Poses in use:** head-only, second version: 218 of 239 views (96/108, 59/59, 63/72), 25,033 points, 1,486 shared between clips, median error 0.87 px, largest azimuth gap 60 degrees at the back.
- **Lesson:** report cross-clip tracks and depth consistency with registration counts.

## E008, 2026-12-22: full model from the head-only poses

- **Stereo:** 98 head crops, median 1.4 megapixels, 1,329 s. Median share of head pixels passing the consistency check: 0.441 (0.469, 0.472 and 0.334 for the three clips). The dropped full-scene run had about 0.09. Do not compare with the trial in E007, which used smaller images.
- **Fusion:** 1,157,525 head points used, 197,046 shoulder points used.
- **Shoulder alignment:** 127 views, median residual 2.0% of camera distance. This is large, so a step or tilt at the neck is possible.
- **DAViD refinement:** angle to predictions in held-out views fell from 16.5 to 12.0 degrees. Head vertices moved by 0.37% of camera distance at the 95th percentile. These numbers show agreement with DAViD, not accuracy.
- **Limits:** no scale and no ground truth. The mesh is open and not printable. The "measured" version uses DAViD person masks to remove background, but no predicted shape. Likeness has not been judged; only the user may view it.
- **User review:** front and sides look very much like the person, no doubled features. Neck and below are poor; the crown and the back have holes. The DAViD version is smoother but loses detail such as the eyes.

## E009, 2026-12-22: closing holes and keeping detail

- **Scripts:** `backends/colmap/pilot_complete.py`, then `backends/david/refine.py --detail`. No new stereo.
- **Alignment:** the full-frame cloud is now laid on the head by its surface. Scale changed by a factor of 1.064. Median gap at the neck fell from 0.41% to 0.22% of camera distance, and the 90th percentile from 0.86% to 0.62%.
- **Back of the head:** 8,395 measured points from the first clip were added. The older video was rejected: its median gap on one side was 3.6%, against 0.35%.
- **Closing:** untrimmed Poisson over a flat floor. About 23% of the head surface and 20% of the whole surface without the floor is inferred, meaning over 0.8% of camera distance from any measured point. It is marked in `base.ply` and orange in the preview.
- **Detail:** stereo relief is kept where it is strong, and DAViD normals are used elsewhere. Mean weight of measured detail: eyes 0.78, upper head 0.66, lower face 0.28. The limits were tuned on this one capture.
- **Limits:** 45 edges are not shared by exactly two faces. Wall thickness and slicing are not checked. The user has not yet judged the likeness.

## E010, 2026-12-22: which lens policy, and do the clips agree?

- **Correction to E007:** the 0.659 trial result used a **free** lens: focal length 3228 px, distortion +0.097. The fixed scene lens (3371 px, -0.018) gave 0.586. Both numbers cover a fixed box in the middle of each crop, not a person mask. The poses in use were made with a free lens too (3238 px, +0.121). Earlier results are unchanged on disk.
- **Method:** `backends/colmap/pilot_lens_study.py`, CPU only, existing features and depth maps. All policies start from the same model and are scored on the same evidence, which no fit saw: 30% of the points seen in four or more views lose one observation, and half of the tracks that link clips are left out. No metric scale is implied.
- **Lens from the full scene (focal length, distortion):**

| Clip | All clips together | Clip alone | First half, second half |
|---|---|---|---|
| 1 | 3274, -0.027 | 3304, -0.025 | 3370, -0.019; 3322, -0.025 |
| 2 | 3385, -0.010 | 3340, -0.018 | 3318, -0.027; 3342, -0.013 |
| 3 | 3392, -0.013 | 3462, -0.006 | 3521, +0.008; 3385, -0.023 |

- **Held-out error, median px.** The two starts are the 186-view and 218-view head poses:

| Policy | Single observations | Between clips | Shape change against the fixed scene lens, median / p95, % of head size |
|---|---|---|---|
| Fixed, one scene lens | 1.53 / 1.57 | 2.78 / 2.81 | reference |
| Fixed, scene lens per clip | 1.53 / 1.57 | 2.84 / 2.86 | 0.04 / 0.2 |
| Free, one lens | 1.44 / 1.43 | 2.68 / 2.66 | 0.2-0.3 / 1.4-1.6 |
| Free, lens per clip | 1.44 / 1.43 | 2.68 / 2.64 | 0.2-0.3 / 1.4-1.6 |

- **Reading:** a lens per clip gives no useful gain, and the clips differ no more than halves of one clip. A free lens is 5-9% better on held-out points, so it is not only overfitting, but its distortion lies far outside every full-scene estimate. It probably absorbs something else, such as small head movement or stabilization. Which shape is closer to the person cannot be decided without a reference.
- **Depth agreement between clips,** current model, person pixels, median relative difference:

| Pair | Same clip | Between clips |
|---|---|---|
| 1 and 2 | 0.25%, 0.26% | 0.33% |
| 1 and 3 | 0.25%, 0.41% | 0.50% |
| 2 and 3 | 0.26%, 0.41% | no overlapping view pairs within 25 degrees |

- The typical offset of a whole view pair between clips is 0.02-0.04%, so the clips are not displaced as a whole. The old full-scene poses gave 1.8-1.9% between clips although every image was registered. Clip 3 is the weakest, also by itself.
- **Limits:** between-clip errors include triangulation from few views, so they do not measure misalignment alone. Samples more than 5% apart are treated as occlusion and left out.

## E011, 2026-12-22: what the camera metadata says, and does the lens cause surface noise?

- **Metadata** (ffprobe, ExifTool 13.70): all three clips use the 1x main camera, 6.86 mm at f/1.78, 24 mm equivalent, no digital zoom, 3840x2160 stored with a 90 degree turn, about 30 fps HEVC. No field describes stabilization or cropping. `configs/cameras/iphone-14-pro-max.yaml` stores this as a profile per capture mode. The 24 mm equivalent is never used as a focal length.
- **Stabilization:** a free focal length and centre per frame lowers held-out error only from 1.054 to 1.018 px. Clip medians are 3363, 3387 and 3372 px, and frames stay within about 2%. No meaningful dynamic crop or zoom was found. The points were held fixed, so the test is slightly biased towards finding none.
- **Transforms:** rotation, crop and resize of K pass a synthetic test; real crops show a bias of 0.001 px.
- **Noise:** median fine depth noise over 41 views is 0.162% of camera distance with the fixed lens and 0.168% with the free lens, lower with the free lens in 9 views. The lens does not cause the pitted skin or noisy hair.
- **Open:** the head poses in use have distortion +0.121, outside the plausible range of the profile (-0.027 to +0.008). The effect on shape is small and smooth (E010). A checkerboard clip would settle it.

## E012, 2026-12-22: region-aware refinement

- **Cause of the artifacts** (`backends/sculpt/diagnose.py`): on the face, noise inside single depth maps (0.16-0.22% of camera distance) exceeds disagreement between views (0.04-0.07%). At the neck, shoulders and clothing the views disagree by 0.48-0.95%, because head and body moved relative to each other. The old previews also shade each triangle flat, which exaggerates noise.
- **Method** (`backends/sculpt/fairing.py`): one solve per variant, always from the measured start mesh, with a wavelength and a hard displacement limit per region. Hair is smoothed along strand directions measured in the photos. No learned surface detail is used.
- **Against other methods,** synthetic cheek with a fold, RMS error x1e-4, best setting of each: before 6.0, this method 3.3, bilateral normals 3.8, moving least squares 4.8, Taubin 5.5. A fold as narrow as an eyelid keeps more than 80% of its depth at the settings used for eyes, but only 70% at the wavelength that is best for plain skin.
- **How much smoothing is harmless** (`halves.py`): two surfaces from alternate halves of the photos were compared. Eyes, nose and lips get worse beyond about 2 mm (print scale), cheeks and chin beyond about 3.5-5 mm, the jawline hardly at all. The halves share source images, so errors common to both stay invisible. V2 goes past this point on plain skin on purpose, V3 further.
- **Base mesh** (`backends/colmap/pilot_clean_base.py`): at least 4 different images per head point; new depth from 29 rear views, tied to the rest by the shared video frames.
- **Failure:** an artificial wall around the bust made a second sheet without measurements, 40% more area. Without the wall the area is 1.59, against 1.62 for the original.
- **Results,** print millimetres at 180 mm height (252 mm per unit), not real head millimetres. Roughness is in micrometres, and movement is p95 from the start mesh:

| Region | Roughness: original, AI, V1, V2, V3 | Movement: V1, V2, V3 |
|---|---|---|
| Forehead | 250, 255, 229, 181, 137 | 0.21, 0.45, 0.73 |
| Cheeks | 149, 142, 128, 96, 75 | 0.15, 0.35, 0.59 |
| Eyes | 220, 213, 240, 235, 217 | 0.05, 0.14, 0.22 |
| Lips | 156, 160, 186, 194, 197 | 0.04, 0.06, 0.10 |
| Hair | 248, 242, 209, 157, 109 | 0.31, 0.73, 1.00 |
| Neck | 194, 192, 139, 82, 62 | 0.38, 0.82, 1.18 |
| Clothing | 152, 171, 141, 94, 69 | 0.34, 0.77, 1.30 |

- Head outline changes by 0.16, 0.40 and 0.63 mm on average (p95 0.67, 1.35, 1.68), mostly in hair. The largest landmark movement is on the jaw or brows: 0.08, 0.50 and 0.80 mm.
- **Limits:** eyes, nose and lips are not smoother than in the original; whether that is detail or noise is for the user to judge. About a quarter of the head surface is still inferred, mainly the crown and back. Most rear points have only two images. The start mesh has 82 edges not shared by exactly two faces. Likeness, wall thickness and printing are not checked.

## E013, 2026-12-22: V4, repairing what V3 left behind

Lengths are print millimetres at 180 mm height. Defect limits are our own choice (`backends/sculpt/defects.py`), so counts compare versions and prove nothing about likeness.

- **V4A** (`restore.py`): multi-scale defect detection on V3, cleanup in a 0.5 mm distance grid (fragments, thin flaps and tunnels), then local refitting. Euler number went from -103 to 1; 3% of vertices were rebuilt.
- **V4B** (`sculpture.py`): the face is solved again from measured positions, with DAViD normals as a soft target for relief narrower than 4.5-12 mm. Between surfaces from alternate photo halves this lowered the error at nose, lips, chin, cheeks and eyes (lips 0.37 to 0.15 mm, eyes 0.34 to 0.29), and changed forehead, ears and jawline little.
- **V4C:** hair relief combed along measured strands, softer neck and clothing. Unseen hair gets invented clumps and seen hair a faint share of them. The `artistic` field marks both.
- **Pits + bumps:**

| Region | V3 | V4A | V4B | V4C |
|---|---|---|---|---|
| Forehead | 40 | 7 | 8 | 7 |
| Cheeks | 52 | 5 | 4 | 4 |
| Chin and jawline | 7 | 0 | 1 | 0 |
| Eyes | 8 | 7 | 1 | 0 |
| Nose and lips | 2 | 3 | 0 | 0 |
| Ears | 17 | 0 | 2 | 0 |
| Hair | 229 | 4 | 5 | 8 |
| Neck | 126 | 0 | 0 | 0 |
| Shoulders and clothing | 332 | 36 | 36 | 58 |
| **All** | **813** | **62** | **57** | **77** |

- **Regressions against V3:** brow landmarks move up to 2.9 mm (V3 0.7), eye corners 0.5-0.7 (0.1), nose 0.3-0.5 (0.1), mouth 0.2-0.4 (0.1). Median distance from the photo outlines is 0.86-0.89 mm (0.78). V4C has more marks on clothing than V4B, although it is less rough.
- **Weakest place:** 7-8% of the forehead stays marked, at the edge of the hair. There the photo halves hardly correlate (0.1-0.2), so the shape is not well measured.
- **AI models:** GNM Head (Apache-2.0) fitted within 0.16 mm median but was worse than geometry in most held-out regions and over 3 mm off at the eyes; rejected. DECA, MICA, InsightFace and MoGe weights are research-only, and FLAME needs a personal account; none were installed.
- **Failure 1:** the chin landmark lay on the clothing, 60 mm below the lip instead of 19, because rays passed the chin. Unstable landmarks now come from crossing rays. This changed the region of 20% of all vertices. V1-V3 and E012 used the wrong regions and were left as they are.
- **Failure 2:** the first repair moved eyes and lips by 0.4 mm (p95), because a crease looks like a pit. The repair limit there is now 0.15-0.2 mm, with a regression test.
- **GPU:** the solver takes 0.6 s instead of 35 s. V4B and V4C together take about 3.5 minutes.
- **Limits:** likeness is for the user to judge. The underside is still open. Most of the back of the head is inferred.

## E014, 2026-12-22: V5, local repairs on the frozen V4C

Lengths are print millimetres at 180 mm height. The user chose V4C; it is frozen read-only with a checksum in `runs/private/v4c-baseline`. `backends/sculpt/local_repair.py` may change the lower cheeks, the nose tip and the eyes only.

- **Range:** no vertex outside these places moved in any variant. Cheeks move at most 0.36 mm, the nose tip 0.37 mm. The head outline changes by 0.003 mm on average.
- **Lower cheeks:** marked spots (sizes 3, 6 and 10 mm together) went from 46 to 18 on the image-left side and from 19 to 14 on the other. The marked area at 6 mm fell by 64%. In 71% of what is left, both halves of the photos show relief of the same sign, so most of it is probably real shape. Wider patches did not lower the count but pulled the cheeks inwards by 0.09 mm on average, so they were rejected.
- **Nose tip:** the dent was concave (curvature -0.25 per mm) where normals predicted from the photos are convex (+0.29). It is now +0.28. The repair only fills, up to 0.37 mm. The dent is also in the raw stereo surface of both photo halves; a moving highlight is a likely but unproven cause.
- **Eyes, measured:** eyelid opening and iris position come from 19 near-frontal photos without blinks. Alternate photo halves agree within 0.15-0.22 mm (lids) and 0.35 mm (iris). The iris does not follow the camera (correlation below 0.2), so the gaze is fixed. Two estimates of the eyeball depth, from the iris and from stereo, differ by 0.3-0.5 mm.
- **Eyes, sculpted:** eyeball radius (2.03 times the iris radius), lid thickness, corneal bulge and all engraving are artistic and marked `sculpted`. Depth at the eyelids changes by up to 1.7 mm (V5A) and 2.0 mm (V5C).
- **Failures:** folds already in V4C became 439 backward triangles after refinement; they are now flattened (0). Grain, creases and a disc-like pupil were found by rendering an invented eye with the same code.
- **Printing, simulated only:** engraved depth left by the nozzle, assuming upright printing with 0.12 and 0.08 mm layers:

| | Design | 0.4 mm nozzle | 0.2 mm nozzle |
|---|---|---|---|
| V5B iris line | 0.20 | 0.17 | 0.19 |
| V5B pupil | 0.45 | 0.45 | 0.45 |
| V5C iris line | 0.40 | 0.30 | 0.38 |
| V5C pupil | 0.83 | 0.83 | 0.83 |

- The upper eyelid overhangs by up to 0.46 (V5A), 0.53 (V5B) and 0.70 mm (V5C) in one 0.12 mm layer. That is more than a 0.42 mm line, so its edge may droop slightly without support.
- **Limits:** nothing was printed. Likeness and gaze are for the user to judge.

## E015, 2026-12-22: V5D, quiet eyes with the eyelids of V4C

The user found V5C artificial and too wide open. V5D (`backends/sculpt/quiet_eyes.py`) keeps the cheek and nose repairs of V5 bit for bit and changes V4C only inside the eyelid opening. Lengths are print millimetres.

- **Cause of the staring look:** face landmarks place the lower lid 0.45-0.5 mm too low and count the lashes as opening. V5 also rebuilt the lids. Brightness edges in 19 aligned source photos give an opening of 3.2 and 3.4 mm instead of 4.1 and 4.0.
- **Iris:** the upper lid covers about 1.8 mm and the lower lid 0.9 mm of its 6 mm. Photo halves agree within 0.25 mm sideways. Its height is uncertain by several tenths of a millimetre because top and bottom are hidden; the mean of two estimates is used.
- **Method:** the surface moves towards an eyeball fitted to V4C itself by at most 0.35 mm, with a soft recess of 0.32 mm below the upper lid and 0.06 above the lower one. The iris is a hollow with one soft edge at the sides that fades towards both lids. There is no ring and no corneal bulge.

| | V5C | V5D1 | V5D2 | V5D3 |
|---|---|---|---|---|
| Iris depth | 0.40 | 0 | 0.08 | 0.12 |
| Pupil depth, iris included | 0.83 | 0 | 0.27 | 0.43 |
| Movement at the eyes, p95 / max | 1.26 / 2.04 | 0.64 / 0.94 | 0.68 / 0.94 | 0.73 / 0.96 |
| Points moved outside the approved places | 0 | 0 | 0 | 0 |

- For V5D the approved eye area is the opening alone. Tiny folds of V4C in the eye corners (0.3 mm2) were flattened there, which is where the largest movement comes from.
- **Printing, simulated only:** both nozzles keep these depths. A hollow of 0.08-0.12 mm is so shallow that it may hardly show in a real print, above all with a 0.4 mm nozzle.
- **Limits:** curvature, recess, iris and pupil depth are sculpted, not measured. Appearance was checked on an invented eye only.

## E016, 2026-12-22: print files of V5D3

The user chose V5D3 and asked for a bottom that stands on the bed as a whole, without a pedestal. `backends/sculpt/print_file.py` makes the files and never starts a print. Lengths are final print millimetres unless noted.

- **Folds:** 5,642 triangles of V5D3 passed through others, in about 100 small places that were already in V4C, mostly on shoulders and clothing. Relaxing only those places removed all of them in two rounds. 2.6% of the points moved: 95% of these by at most 0.13 mm, and at most 0.12 at the eyes, 0.11 at the nose, 0.27 on the forehead and 0.97 on a shoulder (before scaling).
- **Bottom:** V5D3 as it was rested on a small area behind its centre of mass and would have fallen over. The cut is 8.5 mm above its lowest point, the lowest height where the cut touches at least 97% of the outline of the lowest 15 mm. The rest is cloth leaning outwards at the sides. The remainder is scaled by 1.067 to reach 180 mm.

| Check, after reading the files again | Bust | Proof piece |
|---|---|---|
| Size | 187.2 x 169.1 x 180.0 | 62.1 x 31.6 x 69.5 |
| Volume | 1,409 cm3 | 78 cm3 |
| Closed parts | 1 | 1 |
| Open or non-manifold edges, degenerate triangles | 0 | 0 |
| Triangles passing through others | 0 | 0 |
| Surface steeper than 45 degrees, facing down | 21 cm2 | 5 cm2 |
| Trial slice, 0.4 mm nozzle, 0.12 mm layers, 15% infill, tree supports | 25.5 h, 367 g | 2.2 h, 30 g |

- No part starts in the air at a resolution of 0.4 mm. Nothing over 1 mm3 is thinner than 0.8 mm; two places (4 mm3 at most) are thinner than 1.2 mm.
- The bottom touches 144 cm2. The bust tips over only when tilted by more than about 14 degrees.
- STL and 3MF agree with the solid within 0.0001 mm in size and 0.0001% in volume. Bambu Studio 2.9.2.65, run without network, reads one manifold part of the same size and slices it with the X2D profiles.
- **Failures:** the first version added a small plate and left the centre of mass 21 mm outside it. The first crossing test skipped large triangles and neighbours at a corner. It was rewritten and agrees with an independent brute-force method on synthetic meshes, which is now a regression test.
- **Limits:** nothing was printed. Times and weights are slicer estimates. Supports were generated but nobody has looked at where they touch the face.
