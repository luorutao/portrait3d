# Requirements

## Accuracy targets

- Engineering target: 0.5-1.0 mm facial surface error at real-world scale.
- Experimental target: 0.2-0.5 mm in the eyes, nose, lips and ears.
- These are targets, not claims. State absolute accuracy only from a comparison with a reference measurement, such as a scan or calipers on a rigid control object. Otherwise label numbers as proxies.
- At a 180 mm bust the head is roughly half life size, so a 0.4 mm nozzle line covers about 0.8 mm of the real face. This guides the print mesh only. It never limits the master mesh.

## Capture and input quality

Accept MOV, MP4 and still-image sequences, including mixed video and close-up photographs. Preserve time stamps, orientation, color information and usable camera metadata. Start with a static textured sculpture as a control, then a consented portrait. Use diffuse light, the same physical lens, stable focus and exposure, no portrait blur or beauty effects. Have the operator move around the subject. Keep a natural fixed gaze and expression. Keep capture intervals short enough to avoid movement. Assume a cooperative adult who can stay approximately still for 40-60 seconds, but measure movement instead of assuming stillness. If possible, use synchronized cameras for subjects who cannot remain still.

Aim for overlapping views of the front, both three-quarter angles, profiles, ears, back of head, crown and underside of chin. For close-ups include wider overlapping views connecting them to the main pass. Treat 100–200 selected frames as an initial experiment, not a quota. Do not substitute adjacent near-duplicates for angular coverage. Include a known rigid reference distance visible across several views if millimeter accuracy is needed. Keep the reference in the same stationary scene.

## Likeness and validation

- Reserve validation and final test views by angular sector or capture segment with a temporal buffer. Keep near-duplicates in the same partition. Exclude reserved pixels from dense fitting, training, refinement and fusion. Estimate their poses against the fixed training model without updating it. Record any pose estimation dependencies. Keep final test views untouched during tuning. Report missing coverage if a reliable split is impossible.
- Compare the training geometry with held-out photographs using the same calibrated perspective. Render uniform matte gray with no texture or baked illumination, plus silhouettes, depth and normals. Include front, both 45-degree views, both profiles, rear, top and a low angle. Mark canonical renders without matching photos as inspection-only. Produce overlays of projected landmarks and contours. Use consistent lighting and include a second raking-light view to reveal surface defects.
- Evaluate eye rims, nose bridge and tip, nostrils, lips, chin, jaw, cheeks, ears and hairline separately. Preserve visible asymmetries. Check whether registration aligns the head as well as the background. Flag double surfaces, blinking, moving hair or mouth, and smooth areas with weak depth evidence.
- Report registered views over attempted views, median and p95 reprojection error in pixels at the stated resolution, silhouette IoU, visible landmark error normalized by a stated facial scale, view coverage and depth consistency. Record sample counts and missing measurements. Reserve independently annotated landmarks for validation where possible. Do not use the same fitting residual as independent proof of accuracy.
- With a reference scan, report bidirectional surface distances, median, p95, Chamfer definition, normal deviation and completeness at declared tolerances. Use area-weighted surface samples and rigid alignment after scale calibration. Separate visible face from hair, occlusions and base. Without a reference, label image metrics as proxies. Do not claim absolute accuracy or a percentage of likeness from them. PSNR, SSIM and LPIPS are optional rendering diagnostics only.
- Compare baseline, refined master and print mesh with identical poses, lighting and scale. Ask for human review of the gray renders and physical proof. Report limitations in hair strands, transparent glasses, teeth, glossy skin and unseen areas.

## Acceptance and physical output

Keep four separate outputs, none overwriting another:

1. Original reconstruction, before any repair.
2. High-resolution master mesh, immutable, never reduced to suit a printer.
3. Refined facial mesh.
4. Print-optimized mesh.

Choose simplification by measured shape deviation at print scale. Record facial p95 and maximum deviation, with locations of outliers. Avoid fixed triangle quotas. Flag damage to lip contours, eyelids or the nose even when whole-head metrics improve.

Support a 180 mm bust by default, with configurable dimensions including the base. Include the head, neck and a small part of the shoulders, and make the face as large as that allows. Distinguish chosen print height from measured real-world scale. Export STL with documented millimeter convention and 3MF with explicit millimeter units. Offer PLY, OBJ or GLB for inspection. Reload outputs and compare dimensions, orientation, component count and volume. Report open edges, non-manifold edges and vertices, degenerate faces, intersections, inconsistent normals, detached parts and thin regions. A failed or missing required check prevents a verified-printable label.

Provide X2D orientation and support previews. Consider the auxiliary nozzle for a separate support material; the shared build volume is then about 235 x 256 x 256 mm. Keep seams and support contacts away from the face where feasible. Start with a 0.4 mm nozzle proof, then evaluate a compatible 0.2 mm profile for finer details. Print a cropped nose, lip and eye sample at final scale before the full bust. Verify in Bambu Studio and record actual physical observations separately. No automatic printer submission.
