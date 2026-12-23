"""Experimental: DAViD surface normals and person masks for head crops, on the local CPU.

DAViD (https://github.com/microsoft/DAViD, MIT licence) predicts them from single images.
These are inferences, not measurements. Prints numbers only.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODELS = Path.home() / ".cache" / "portrait3d" / "david"
NORMAL = "normal-model-vitl16_384.onnx"
PERSON = "foreground-segmentation-model-vitl16_384.onnx"
SHA256 = {
    NORMAL: "759cdfe092befb0ef3358caa346b581e03d454906c57c21d657022db99e461d3",
    PERSON: "ff003d3c0dff61a19af4d3721716c4e7eeba3830e70e2b6abc53d6ecde8683bf",
}
SIZE = 512


def load(name: str) -> ort.InferenceSession:
    path = MODELS / name
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SHA256[name]:
            raise SystemExit(f"{name} does not match the recorded hash")
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def infer(session: ort.InferenceSession, image: np.ndarray) -> np.ndarray:
    """Run on a BGR image padded to a square; return H x W x C at the input resolution."""
    height, width = image.shape[:2]
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    square = cv2.copyMakeBorder(
        image, top, side - height - top, left, side - width - left, cv2.BORDER_REPLICATE
    )
    mode = cv2.INTER_AREA if side > SIZE else cv2.INTER_LINEAR
    tensor = cv2.resize(square, (SIZE, SIZE), interpolation=mode).astype(np.float32) / 255
    tensor = tensor.transpose(2, 0, 1)[None]
    output = np.asarray(session.run(None, {session.get_inputs()[0].name: tensor})[0])
    output = output.reshape(-1, SIZE, SIZE).transpose(1, 2, 0)
    output = cv2.resize(output, (side, side), interpolation=cv2.INTER_LINEAR)
    return output[top : top + height, left : left + width]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    (args.output / "normals").mkdir(parents=True)
    (args.output / "masks").mkdir()
    paths = sorted(args.images.glob("*.png"))[: args.limit]
    normal, person = load(NORMAL), load(PERSON)
    start, coverage = time.monotonic(), []
    for path in paths:
        image = cv2.imread(str(path))
        mask = np.clip(infer(person, image), 0, 1)
        mask = mask[..., 0] if mask.ndim == 3 else mask
        value = infer(normal, image)
        length = np.linalg.norm(value, axis=2, keepdims=True)
        np.save(
            args.output / "normals" / f"{path.name}.npy",
            (value / (length + 1e-8)).astype(np.float16),
        )
        cv2.imwrite(str(args.output / "masks" / f"{path.name}.png"), (mask * 255).astype(np.uint8))
        coverage.append(float((mask > 0.5).mean()))
    print(
        f"RESULT {len(paths)} images in {time.monotonic() - start:.0f} s, person covers "
        f"{np.median(coverage):.0%} of the crop (range {min(coverage):.0%}-{max(coverage):.0%})"
    )


if __name__ == "__main__":
    main()
