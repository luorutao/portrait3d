"""Face landmarks and person parts for a folder of images, computed locally on the CPU.

Writes <image>.npz with `parts` (class scores, uint8, small), `landmarks` (478 x 2 pixels, or
empty) and `turn` (head yaw in degrees). MediaPipe models are Apache 2.0. Run it without network:

    bwrap --dev-bind / / --unshare-net uv run --locked --offline --project backends/regions ...
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as tasks
from mediapipe.tasks.python import vision

PARTS = ("background", "hair", "body_skin", "face_skin", "clothes", "other")
MODELS = {
    "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "selfie_multiclass_256x256.tflite": "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0",  # noqa: E501
}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument(
        "--weights", type=Path, default=Path.home() / ".cache" / "portrait3d" / "mediapipe"
    )
    args = parser.parse_args()
    for name, expected in MODELS.items():
        if hashlib.sha256((args.weights / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{name} does not match the recorded hash")
    args.output.mkdir(parents=True)
    face = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=tasks.BaseOptions(str(args.weights / "face_landmarker.task")),
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.4,
        )
    )
    person = vision.ImageSegmenter.create_from_options(
        vision.ImageSegmenterOptions(
            base_options=tasks.BaseOptions(str(args.weights / "selfie_multiclass_256x256.tflite")),
            output_confidence_masks=True,
        )
    )
    found = 0
    paths = sorted(args.images.glob("*.png"))
    for path in paths:
        image = mp.Image.create_from_file(str(path))
        if image.channels == 4:
            image = mp.Image(mp.ImageFormat.SRGB, np.ascontiguousarray(image.numpy_view()[..., :3]))
        scores = [m.numpy_view().squeeze() for m in person.segment(image).confidence_masks]
        step = max(1, min(scores[0].shape) // 384)
        parts = np.stack([(s[::step, ::step] * 255).astype(np.uint8) for s in scores])
        result = face.detect(image)
        landmarks, turn = np.empty((0, 2), np.float32), np.nan
        if result.face_landmarks:
            found += 1
            size = [image.width, image.height]
            landmarks = np.array([[p.x, p.y] for p in result.face_landmarks[0]]) * size
            pose = result.facial_transformation_matrixes[0]
            turn = float(np.degrees(np.arctan2(pose[0, 2], pose[2, 2])))
        np.savez_compressed(
            args.output / f"{path.name}.npz", parts=parts, step=step, turn=turn,
            landmarks=landmarks.astype(np.float32),
        )  # fmt: skip
    print(f"RESULT {len(paths)} images, face found in {found}")


if __name__ == "__main__":
    main()
