# External code reviews

Limits and rules are in [CLAUDE.md](../CLAUDE.md). Codex sees a code-only copy of the project, never `runs/`.

## Review 1 of 2, 2026-12-22: Codex, frame selection

Each finding was reproduced on the unfixed code before it was changed. Tests are in `tests/test_review_findings.py`.

| # | Finding | Evidence before the fix | Fix |
|---|---|---|---|
| 1 | Manually included frames were buffered for a whole view step | 40 of 40 full-size frames in memory at once | Frames are passed on one at a time. If a step mixes manual frames and candidates, a first decoding pass finds the winner. |
| 2 | An excluded frame could suppress an identical eligible one | Excluding one of two identical stills left none | Excluded frames are no longer duplicate representatives. They still count towards view movement. |
| 3 | Contact sheet exceeded the JPEG height limit | 1,542 frames written, 1,543 failed | Extra pages `contact_sheet_002.jpg` and so on, listed in the report and manifest |
| 4 | The FFmpeg frame list could exceed the 128 KiB argument limit | `Argument list too long` | At most 2,000 ranges. The smallest gaps are closed and the extra frames are dropped after decoding. |
| 5 | Scores were stored before checking that the inputs had not changed | Wrong scores reused by `--resume` | The check runs before storing. The file signature is taken before hashing. |
| 6 | A malformed `select:` section crashed or silently meant defaults | `TypeError` for 42; `false` accepted | Rejected with exit code 3. An empty section still means defaults. |

**Compatibility:** on one synthetic clip, old and new code gave byte-identical outputs (except `report.html`, which was not compared) for a plain run, partial inclusion, full inclusion and one exclusion. Completed old runs can still be reused, except those with exclusions, whose results may have been wrong. Unfinished old runs are scored again.

## Review 2 of 2, 2026-12-22: Codex, reconstruction

Verdict: needs attention. All six earlier findings are reported as resolved. The unedited report is in [reviews/2026-12-22-codex-2.md](reviews/2026-12-22-codex-2.md). Its new findings are neither validated nor acted on; the user decides. E007 was out of date when reviewed: it did not yet contain the later head-only poses or the trial that compared them.

### Verification of review 2, 2026-12-22

Checked against the current code and the 218-view result. "Phase" is the plan the user set.

| # | Finding | Class | Evidence | Next |
|---|---|---|---|---|
| 1 | Final adjustment unlocks the lens | Confirmed defect, **fixed** | Lens moved from 3228 px, +0.097 to 3238 px, +0.121. Library defaults refine it. | Phase 1, done |
| 2 | Clips weakly linked by full-scene poses | Already resolved | Poses replaced: 1,486 shared points, 218 views. No automatic gate yet. | Gate proposed |
| 3 | Head-only poses depend on the first solution | Potential risk | Masks and pairs do come from it. 21 of 239 views are lost, 60 degree gap at the back. | Later |
| 4 | One lens for all clips | Potential risk, **tested** | A lens per clip gives no gain (E010). | None |
| 5 | Body alignment accepts any similarity | Confirmed defect | No limits. Surface alignment later corrected its scale by 6.4%. | Later |
| 6 | Neck spliced without a check | Confirmed defect | Gap now measured (0.22%) but not gated. Body unmasked. | Later |
| 7 | Refinement has no anchor | Confirmed defect | Limit applies per round. Actual movement in the latest version: p95 0.1%, max 0.7% of camera distance. | Phase 3 |
| 8 | Invented camera distance | Confirmed defect | `UNIT_MM = 500` | Phase 2 |
| 9 | Occlusion and single-view normals | Potential risk | Visibility is coarse. 0.6% of head vertices rely on one view, median 31 views. | Phase 3 |
| 10 | Normal axes may be ambiguous | Potential risk | Not ambiguous here: the best rotation differs by 5 degrees. Nothing would stop a bad case. | Phase 3 |
| 11 | Trimming taken as proof of measurement | Confirmed defect | True for `pilot_dense.py` and `pilot_base.py`. `pilot_complete.py` marks surface by distance to measurements. | Phase 2 |
| 12 | Sources chosen by scene overlap | Already resolved | Head poses only contain points inside the head masks. Still true for the shoulder run. | None |
| 13 | Crop filter can leave no sources | Potential risk | Current run: at least 3, median 10. No check exists. | Guard proposed |
| 14 | Fusion counts pixels, not views | Confirmed defect | 23% of fused head points come from only 2 or 3 images although 4 were asked for. | Phase 2 |
| 15 | STL is not a checked solid | Planned | The new version is nearly closed, 45 bad edges, thickness unknown. | Later |
| 16 | Crops do not keep every pixel | Confirmed defect | Crops are reduced to 1.4 megapixels. The description is wrong. | Phase 2 |
| 17 | Files of different runs can be mixed | Confirmed defect | No hashes or identities are compared. No mix-up found in the current run. | Phase 2 |
| 18 | Held-out views are not independent | Confirmed defect | The base mesh and the axis estimate use them. | Phase 2 |
| 19 | Nearest-vertex distances | Confirmed defect | As described | Phase 2 |
| 20 | Synthetic check too lenient | Confirmed defect | p95 is reported, not gated | Phase 2 |
| 21 | Changed file with equal size and time | Confirmed defect, very unlikely | Contents are not hashed again | Small fix |

**Update, E012:** 7 is addressed in `backends/sculpt` (one solve from the measured start, hard limit per region, tested). 8 no longer applies there: lengths use a stated print scale. 9 is addressed with triangle visibility. 14 is addressed in `pilot_clean_base.py` by counting different images. For 5 and 6, overlap distances and normals are now measured and reported, but nothing rejects a bad alignment. 10 is not relevant to the new variants, which use no predicted normals; `backends/david/refine.py` is unchanged and still has 7, 8, 9 and 10.

Totals: 13 confirmed defects, 5 potential risks, 2 already resolved, 1 planned, 0 not applicable.
