"""Image quality measurements on upright RGB images.

All measurements are weighted towards the subject. Without a segmentation mask (planned for
M2) the subject region is the configured ROI, or a central Gaussian by default.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from portrait3d.config import Roi

CLIP_HIGH = 250
CLIP_LOW = 4
THUMB_LONG_EDGE = 240


@dataclass
class FrameMetrics:
    focus: float  # weighted mean squared gradient; comparable only for similar content
    background_focus: float  # the same outside the subject region
    blur: float  # 0 sharp to 1 blurred (Crete et al. 2007); comparable across content
    streak: float  # 0 to 1, dominance of one gradient direction
    clipped_highlights: float
    clipped_shadows: float
    luma: float


def proxy_size(width: int, height: int, long_edge: int) -> tuple[int, int]:
    """Scaled size with even sides. Never enlarges."""
    scale = min(1.0, long_edge / max(width, height))
    return max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)


def subject_weights(width: int, height: int, roi: Roi | None) -> np.ndarray:
    """Per-pixel weights that sum to one."""
    if roi is None:
        x = (np.arange(width) + 0.5) / width - 0.5
        y = (np.arange(height) + 0.5) / height - 0.5
        weights = np.outer(np.exp(-0.5 * (y / 0.18) ** 2), np.exp(-0.5 * (x / 0.18) ** 2))
    else:
        weights = np.zeros((height, width))
        left, top = int(roi.x * width), int(roi.y * height)
        right = max(left + 1, round((roi.x + roi.width) * width))
        bottom = max(top + 1, round((roi.y + roi.height) * height))
        weights[top:bottom, left:right] = 1.0
    return (weights / weights.sum()).astype(np.float32)


def _directional_blur(gray: np.ndarray, weights: np.ndarray, axis: int) -> float:
    """Share of neighbour differences that survives an extra blur along one axis."""
    kernel = (9, 1) if axis == 1 else (1, 9)
    reblurred = cv2.blur(gray, kernel)
    original = np.abs(np.diff(gray, axis=axis))
    remaining = np.abs(np.diff(reblurred, axis=axis))
    lost = np.maximum(0.0, original - remaining)
    w = weights[:, 1:] if axis == 1 else weights[1:, :]
    total = float(np.sum(original * w))
    return 1.0 if total < 1e-6 else (total - float(np.sum(lost * w))) / total


def measure(rgb: np.ndarray, weights: np.ndarray) -> FrameMetrics:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    energy = gx * gx + gy * gy
    xx, yy = float(np.sum(gx * gx * weights)), float(np.sum(gy * gy * weights))
    xy = float(np.sum(gx * gy * weights))
    outside = weights < 0.1 * weights.max()
    brightest = rgb.max(axis=2)
    return FrameMetrics(
        focus=float(np.sum(energy * weights)),
        background_focus=float(energy[outside].mean()) if outside.any() else 0.0,
        blur=max(_directional_blur(gray, weights, 0), _directional_blur(gray, weights, 1)),
        streak=float(np.hypot(xx - yy, 2 * xy) / (xx + yy)) if xx + yy > 1e-9 else 0.0,
        clipped_highlights=float(np.sum(weights[brightest >= CLIP_HIGH])),
        clipped_shadows=float(np.sum(weights[brightest <= CLIP_LOW])),
        luma=float(np.sum(gray * weights)),
    )


def thumbnail(rgb: np.ndarray) -> np.ndarray:
    """Small smoothed grey image for comparing frames."""
    height, width = rgb.shape[:2]
    size = proxy_size(width, height, THUMB_LONG_EDGE)
    gray = cv2.cvtColor(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    return cv2.GaussianBlur(gray, (3, 3), 0)


def mean_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference in 8-bit levels; infinite when shapes differ."""
    return float(cv2.absdiff(a, b).mean()) if a.shape == b.shape else float("inf")


class ViewChange:
    """Apparent image motion between frames, as a fraction of image width."""

    # A larger step is a cut or a flow failure, not measurable camera motion.
    LIMIT = 0.10

    def __init__(self) -> None:
        self._flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def __call__(self, a: np.ndarray, b: np.ndarray) -> float:
        flow = self._flow.calc(a, b, None)
        magnitude = np.hypot(flow[..., 0], flow[..., 1])
        return min(self.LIMIT, float(np.percentile(magnitude, 75)) / a.shape[1])
