# Capture guide

For an iPhone 14 Pro Max, one operator and a cooperative adult. The capture decides the result: later steps cannot recover detail that was blurred, clipped, hidden or moving.

These settings are a starting point based on general photogrammetry practice. They have not yet been tested with this pipeline.

## Do these in order

1. **Practice on a static object.** Use a matte, textured sculpture or similar, about head sized. Measure one distance on it with calipers and write it down.
2. Capture a person only after the static object reconstructs well.

## Prepare the scene

- **Light:** large, soft and even, such as an overcast window plus white walls, or two diffused lamps. Avoid direct sun, hard shadows and a single overhead lamp. Lights stay fixed; your shadow must not cross the face.
- **Space:** at least 1 m free all around the chair.
- **Background:** still and detailed, such as a bookshelf or posters. Plain white walls make camera tracking harder. No screens, mirrors or moving people.
- **Scale:** put a rigid object of known length, such as a steel ruler, next to the shoulder where many views see it. It must not move. Without it, real-world size is unknown.

## Prepare the subject

- Explain the process and get consent.
- Seat them upright in a chair with support behind the upper back. The head should not touch anything that hides the neck or hair.
- Choose one point at eye level to look at. Eyes stay there; they do not follow the phone.
- Relaxed, neutral face, lips closed, teeth lightly together. Breathe gently. Blink before the pass, then as little as is comfortable.
- Remove glasses and shiny jewellery. Tie back loose hair and keep ears visible if that suits the portrait.
- Blot shiny skin. Matte powder helps; heavy make-up hides natural texture.

## Set up the phone

Clean the lens. Then, in Settings > Camera (names may differ between iOS versions):

| Setting | Value | Why |
|---|---|---|
| Record Video | 4K at 30 fps, or 60 fps in bright light | Detail |
| HDR Video | Off | HDR must be compressed to 8 bits |
| Lock Camera / disable automatic lens switching | On | One lens means one calibration |
| Enhanced Stabilization, Action mode | Off | They crop and warp frames |
| Macro Control | On, then macro off | Prevents a silent lens change |
| Cinematic, Portrait, filters | Never | They alter or blur the image |

- Use the **1x main lens** for everything. No zoom.
- Hold a finger on the face until **AE/AF Lock** appears, then lower exposure slightly so that no skin is pure white.
- An app with manual control is better. Fix shutter at 1/120 s or faster, ISO as low as the light allows, and fix focus and white balance.

## Film

Stay about 50-70 cm from the face, with the head filling about two thirds of the frame. Keep that distance. **Walk around the subject; do not stand still and turn the phone.** Move smoothly, without stopping or jerking.

| Pass | Path | Time |
|---|---|---|
| 1. Eye level | Full circle, starting and ending at the same place | 25-30 s |
| 2. Low | Front arc, ear to ear, from chin height looking up under the chin and nose | 10-15 s |
| 3. High | Front arc, ear to ear, from above looking down at the crown | 10-15 s |

Aim for 40-60 s in total, as one continuous clip if possible. If the subject moves, blinks for long or changes expression, stop and start again: a clean short take beats a long doubtful one.

### Photos

Straight after the video, with the same light, lens and expression, take 20-40 sharp photos around the front of the face. Add closer views of the eyes, nose, lips and both ears. Take wider steps in between so that every close-up overlaps its neighbours by more than half. No flash and no Portrait mode. HEIC or JPEG is fine; RAW is not supported.

## Check before the subject leaves

- [ ] Skin and eyebrows are sharp when you zoom in, also in the middle of the pass.
- [ ] No white patches on forehead, nose or cheeks.
- [ ] Both ears, the back of the head, the crown and under the chin all appear.
- [ ] The eyes, mouth and head look the same at the start and the end of the circle.
- [ ] The ruler is visible in several views and never moved.

Then copy the originals by cable or AirDrop, not through messaging apps, which compress them. Run:

    uv run --locked python -m portrait3d select --input ~/portrait3d-captures/NAME --output runs/private/NAME-01

## Fix common problems

| Finding | What to change |
|---|---|
| `many_blurred` | Walk more slowly, add light, use a faster shutter |
| `many_clipped` | Lock exposure on the brightest skin and lower it |
| `soft_overall` | Clean the lens, refocus and lock, check the distance |
| `brightness_drift` | Lock exposure and white balance; make the light more even |
| `little_view_change` | Walk around the subject instead of panning |
| `view_jumps` | Record one continuous, slow pass |
| `long_capture` | Use shorter passes and let the subject rest between them |
| `hdr_source` | Turn off HDR Video |
| `low_resolution` | Record in 4K |

`select` does not yet detect head movement, blinking or missing angles. Check those by eye until M2 is done.
