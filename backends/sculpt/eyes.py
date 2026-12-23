"""Eyeballs, eyelid margins and engraved irises for a monochrome print.

Eyelid opening and iris position are measured by crossing the viewing rays of face landmarks from
near-frontal photos without blinks. Stereo cannot see a wet eyeball, so its curvature is a sphere
with the size of a real eye relative to the measured iris. That sphere, the lid thickness and any
engraving are sculpted, not measured.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from geometry import View
from regions import EYES, crossing
from scipy.interpolate import CloughTocher2DInterpolator, RBFInterpolator, splev, splprep
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

IRIS = (468, 473)
RINGS = (range(469, 473), range(474, 478))
# Adult averages: eyeball radius 12 mm, visible iris radius 5.9 mm. The ratio varies little.
EYEBALL_PER_IRIS = 2.03


def ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * t * (t * (6 * t - 15) + 10)


def face_axes(marks: np.ndarray) -> np.ndarray:
    """Rows: right (from landmark 33 to 263), up, forward."""
    right = marks[263] - marks[33]
    right = right / np.linalg.norm(right)
    forward = np.cross(right, [0.0, 1.0, 0.0])
    forward /= np.linalg.norm(forward)
    if forward @ (marks[1] - (marks[234] + marks[454]) / 2) < 0:
        forward = -forward
    up = np.cross(forward, right)
    return np.stack([right, up if up[1] > 0 else -up, forward])


@dataclass
class Eye:
    """One eye in its own frame (print millimetres): x right, y up, z forward from the middle."""

    origin: np.ndarray
    axes: np.ndarray
    mm: float
    outline: np.ndarray  # closed, smooth eyelid opening, x and y
    lids: np.ndarray  # measured opening landmarks, 3D
    iris: np.ndarray  # centre, 3D
    iris_radius: float
    spread_mm: dict = field(default_factory=dict)
    depth: float = 0.0  # z of the eyeball centre
    height: float = 0.0  # y of the eyeball centre
    side: float = 0.0  # x of the eyeball centre

    @property
    def radius(self) -> float:
        return EYEBALL_PER_IRIS * self.iris_radius

    def local(self, p):
        return (p - self.origin) @ self.axes.T * self.mm

    def world(self, q):
        return q @ self.axes / self.mm + self.origin

    def ball(self, x, y):
        flat = (x - self.side) ** 2 + (y - self.height) ** 2
        return self.depth + np.sqrt(np.maximum(self.radius**2 - flat, 0.05 * self.radius**2))

    def outside(self, x, y) -> np.ndarray:
        """Distance to the eyelid opening, negative inside it."""
        q = np.stack([x, y], 1)
        gap, _ = cKDTree(self.outline).query(q)
        a = self.outline
        inside = np.zeros(len(q), bool)
        for (x0, y0), (x1, y1) in zip(a[::8], np.roll(a[::8], -1, 0), strict=True):
            cross = (y0 > y) != (y1 > y)
            if cross.any():
                inside ^= cross & (x < x0 + (y - y0) / (y1 - y0 + 1e-30) * (x1 - x0))
        return np.where(inside, -gap, gap)


def open_frontal_views(cameras, folder, marks, angle=40.0, error=8.0) -> tuple[list, np.ndarray]:
    """Views that show both eyes well: near the front, consistent landmarks, no blink."""
    axes, middle = face_axes(marks), (marks[33] + marks[263]) / 2
    stable = [1, 4, 33, 133, 362, 263, 61, 291]
    views, found, wide = [], [], []
    for camera in cameras:
        path = folder / f"{camera['name']}.npz"
        if not path.exists():
            continue
        points = np.load(path)["landmarks"].astype(float)
        if not len(points):
            continue
        view = View(camera)
        way = axes @ (view.centre - middle)
        turn = np.degrees(np.arctan2(way[0], way[2]))
        miss = np.linalg.norm(view.project(marks[stable])[0] - points[stable], axis=1)
        if abs(turn) > angle or np.median(miss) > error:
            continue
        views.append(view)
        found.append(points)
        wide.append([
            np.linalg.norm(points[a] - points[b]) / np.linalg.norm(points[c] - points[d])
            for a, b, c, d in ((159, 145, 33, 133), (386, 374, 362, 263))
        ] / np.cos(np.radians(turn)) ** -1)  # fmt: skip
    wide = np.array(wide)
    keep = np.flatnonzero((wide > 0.75 * np.median(wide, 0)).all(1))
    return [views[i] for i in keep], np.array(found)[keep]


def measure(cameras, folder, marks, mm: float) -> list[Eye]:
    views, found = open_frontal_views(cameras, folder, marks)
    if len(views) < 6:
        raise ValueError("Too few near-frontal photos with open eyes")
    axes = face_axes(marks)

    def cross(k, use):
        centres = np.array([views[i].centre for i in use])
        rays = [np.linalg.solve(views[i].K, [*found[i, k], 1.0]) @ views[i].R for i in use]
        return crossing(centres, np.array(rays))[0]

    every, halves = np.arange(len(views)), (np.arange(len(views))[::2], np.arange(len(views))[1::2])
    eyes = []
    for loop, centre, ring in zip(EYES, IRIS, RINGS, strict=True):
        points = np.array([cross(k, every) for k in loop])
        origin = (points[0] + points[8]) / 2
        lids = (points - origin) @ axes.T * mm
        iris = (cross(centre, every) - origin) @ axes.T * mm
        sizes = [
            np.linalg.norm(found[i, list(ring)] - found[i, centre], axis=1).max()
            * view.project(cross(centre, every)[None])[1][0] / view.K[0, 0] * mm
            for i, view in enumerate(views)
        ]  # fmt: skip
        curve, _ = splprep([*np.vstack([lids[:, :2], lids[:1, :2]]).T], s=0.15, per=True)
        outline = np.stack(splev(np.linspace(0, 1, 4000, endpoint=False), curve), 1)
        apart = [np.array([cross(k, h) for k in (*loop, centre)]) for h in halves]
        apart = np.linalg.norm((apart[0] - apart[1]) @ axes[:2].T, axis=1) * mm
        eyes.append(Eye(origin, axes, mm, outline, lids, iris, float(np.median(sizes)), {
            "views": len(views), "lids_between_halves": round(float(np.median(apart[:-1])), 3),
            "iris_between_halves": round(float(apart[-1]), 3),
            "iris_radius_p10_p90": [round(float(v), 2) for v in np.percentile(sizes, [10, 90])],
        }))  # fmt: skip
    return eyes


def height_of(eye: Eye, p, f, reach: float = 12.0) -> CloughTocher2DInterpolator:
    """Front surface as a height above the eye's own plane."""
    q = eye.local(p)
    near = (np.abs(q[:, 0]) < reach) & (np.abs(q[:, 1]) < reach) & (np.abs(q[:, 2]) < 8)
    return CloughTocher2DInterpolator(q[near, :2], q[near, 2])


def place(eye: Eye, surface, raw) -> dict:
    """Depth of the eyeball. Returns independent estimates of it for the report."""
    # The ball sits between the corners and a little above their line. The iris stays where the
    # photos show it, which makes the gaze level or very slightly lowered.
    eye.side = float(eye.iris[0]) * 0.5
    eye.height = float(eye.iris[1]) * 1.3
    eye.depth = 0.0
    x, y = eye.outline.T
    lid = surface(x, y) - eye.ball(x, y)
    grid = np.stack(np.meshgrid(np.linspace(-8, 8, 81), np.linspace(-4, 4, 41)), -1).reshape(-1, 2)
    inner = grid[eye.outside(*grid.T) < -0.5]
    seen = raw(*inner.T) - eye.ball(*inner.T)
    away = np.hypot(eye.iris[0] - eye.side, eye.iris[1] - eye.height)
    from_iris = float(eye.iris[2] - np.sqrt(eye.radius**2 - eye.iris_radius**2 - away**2))
    eye.depth = (from_iris + float(np.nanmedian(seen))) / 2
    return {
        "from_iris": from_iris,
        "from_lids": float(np.nanmedian(lid)),
        "lids_iqr": float(np.subtract(*np.nanpercentile(lid, [75, 25]))),
        "from_stereo": float(np.nanmedian(seen)),
        "stereo_iqr": float(np.subtract(*np.nanpercentile(seen, [75, 25]))),
    }  # fmt: skip


@dataclass(frozen=True)
class Style:
    """Print millimetres. Everything here is a sculptor's choice, not a measurement."""

    upper: float = 1.0  # height of the upper lid margin above the eyeball
    lower: float = 0.4
    corner: float = 0.3
    rim: float = 0.0  # extra roundness of the lid just outside its margin
    deepest: float = 1.3  # the eye never lies further behind the lid margins than this
    cornea: float = 0.25  # gentle bulge without an edge
    groove: tuple[float, float] = (0.0, 0.0)  # width and depth of the ring around the iris
    dish: float = 0.0  # hollow of the iris
    pupil: tuple[float, float] = (0.0, 0.0)  # radius relative to the iris, and depth


STYLES = {
    "v5a": Style(),
    "v5b": Style(cornea=0.15, groove=(0.5, 0.2), pupil=(0.36, 0.4)),
    "v5c": Style(upper=1.2, lower=0.5, rim=0.12, deepest=1.5, cornea=0.0, groove=(0.6, 0.35),
                 dish=0.2, pupil=(0.40, 0.6)),
}  # fmt: skip
REACH = 3.2  # nothing further than this from the eyelid opening changes


def engraving(eye: Eye, style: Style, x, y) -> np.ndarray:
    """Height added to the eyeball. The eyelids cover whatever lies outside the opening."""
    r = np.hypot(x - eye.iris[0], y - eye.iris[1])
    size = eye.iris_radius
    level = np.clip(1 - (r / size) ** 2, 0, 1)
    result = style.cornea * level**1.5 - style.dish * level
    width, depth = style.groove
    if width:
        # Steep on the outside and rising gently inwards, so it casts one line and not two.
        steep = 0.45 * width
        result -= depth * (1 - ramp(r, size - steep, size)) * ramp(r, size - width, size - steep)
    share, depth = style.pupil
    if share:
        # A bowl: its upper edge throws a soft shadow, and there is no flat disc inside.
        t = r / (share * size)
        result -= depth * np.exp(-(t**4)) * (1 - 0.35 * np.minimum(t, 1) ** 2)
    return result


def sculpt_eye(eye: Eye, style: Style, surface, x, y, z) -> tuple[np.ndarray, np.ndarray]:
    """New heights at (x, y), where the surface now has height z, and how far each is sculpted."""
    out = eye.outside(x, y)
    cx, cy = eye.outline.T
    half = np.ptp(cx) / 2
    toward = np.clip(1 - ((cx - cx.mean()) / half) ** 2, 0, 1) ** 0.7  # 0 at the corners
    # Which side of the line between the corners: upper or lower lid.
    above = ramp(cy, -0.3, 0.6)
    full = style.lower + (style.upper - style.lower) * above
    step = style.corner + toward * (full - style.corner)
    now = surface(cx, cy)
    now = np.where(np.isfinite(now), now, np.nanmedian(now))
    now = gaussian_filter1d(now, 60, mode="wrap")
    ball = eye.ball(cx, cy)
    # Near the corners there is no eyeball behind the lids, so they keep their place.
    change = gaussian_filter1d((ball + step - now) * ramp(toward, 0.05, 0.95), 120, mode="wrap")
    margin = now + change
    _, nearest = cKDTree(eye.outline).query(np.stack([x, y], 1))
    fade = 1 - ramp(out, -0.2, REACH)
    lid = z + change[nearest] * fade
    lid += style.rim * toward[nearest] * np.exp(-(((out - 0.55) / 0.35) ** 2))
    sheet = RBFInterpolator(eye.outline[::50], margin[::50], smoothing=0.05)(np.stack([x, y], 1))
    along = np.clip(1 - ((x - cx.mean()) / half) ** 2, 0, 1)
    floor = sheet - (style.corner + (style.deepest - style.corner) * along)
    globe = eye.ball(x, y)
    soft = 0.35  # no visible crease where the eyeball ends and the corner tissue begins
    inner = soft * np.logaddexp(globe / soft, floor / soft) + engraving(eye, style, x, y)
    edge = ramp(out, -0.2, 0.35)  # sloped, so that the upper lid prints without support
    new = np.where(out < REACH, inner * (1 - edge) + lid * edge, z)
    made = np.where(out < REACH, np.maximum(1 - edge, np.clip(np.abs(new - z) / 0.1, 0, 1)), 0)
    return new, made


def photo_patch(eye: Eye, views, images, surface, step: float = 0.05) -> np.ndarray:
    """Aligned brightness patches of one eye, one per photo, seen from straight ahead.

    Rows run from y = 6 down to -6 and columns from x = -9 to 9. This is private data.
    """
    x, y = np.meshgrid(np.arange(-9, 9, step), np.arange(6, -6, -step))
    z = np.nan_to_num(surface(x, y))
    points = eye.world(np.stack([x, y, z], -1).reshape(-1, 3))
    patches = []
    for view in views:
        photo = cv2.imread(str(images / view.name)).astype(np.float32).mean(-1)
        at = (view.project(points)[0].reshape(*x.shape, 2) - 0.5).astype(np.float32)
        patches.append(cv2.remap(photo, at[..., 0], at[..., 1], cv2.INTER_LANCZOS4))
    patches = np.array(patches)
    middle, window = patches.mean(0), cv2.createHanningWindow(x.shape[::-1], cv2.CV_32F)
    for _ in range(3):
        moved = []
        for patch in patches:
            a, b = (cv2.GaussianBlur(np.float32(v), (0, 0), 2) for v in (middle, patch))
            (dx, dy), _ = cv2.phaseCorrelate(a, b, window)
            back = np.float32([[1, 0, -dx], [0, 1, -dy]])
            moved.append(
                cv2.warpAffine(patch, back, x.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
            )
        middle = np.median(moved, 0)
    return np.array(moved)


def read_patch(patch: np.ndarray, eye: Eye, step: float = 0.05) -> dict:
    """Eyelid edges above and below the iris, and the iris itself, from brightness."""
    soft = gaussian_filter(patch.astype(float), 1.6)

    def at(x, y):
        x, y = np.broadcast_arrays(x, y)
        return map_coordinates(soft, [(6 - y) / step, (x + 9) / step], order=1, mode="nearest")

    down = np.arange(5, -3.5, -step)
    cx, cy, r = *eye.iris[:2], eye.iris_radius
    upper, lower = [], []
    for x in np.linspace(cx - 0.5 * r, cx + 0.5 * r, 9):
        change = np.diff(at(x, down)) / step
        y = down[:-1]
        t = (y > cy) & (y < cy + 3.6)
        upper.append(y[t][np.argmin(change[t])])
        t = (y < cy - 0.6) & (y > cy - r - 1.2)
        lower.append(y[t][np.argmax(change[t])])
    along, sides = np.arange(-4.6, 4.61, step), ([], [])
    for y in np.arange(-0.3, 1.71, 0.1):
        change = np.diff(gaussian_filter(at(along, y), 2)) / step
        x = along[:-1]
        for found, t, sign in ((sides[0], (x < cx - 1.5) & (x > cx - 4), -1),
                               (sides[1], (x > cx + 1.5) & (x < cx + 4), 1)):  # fmt: skip
            found.append(x[t][np.argmax(sign * change[t])])
    left, right = np.median(sides[0]), np.median(sides[1])
    a, b = np.meshgrid(np.arange(-1.2, 1.21, step), np.arange(0.2, 2.41, step))
    dark = at((left + right) / 2 + a, b)
    weight = np.clip(np.percentile(dark, 25) - dark, 0, None)
    return {
        "upper": float(np.median(upper)), "lower": float(np.median(lower)),
        "iris_x": float((left + right) / 2), "half_width": float((right - left) / 2),
        "pupil_y": float((b * weight).sum() / weight.sum()),
    }  # fmt: skip


LASHES = 0.2  # the upper edge in a photo is the top of the lashes, the lid ends below it


def correct(eye: Eye, seen: dict) -> Eye:
    """Eyelid opening and iris as the photos show them. Landmarks alone open the eye too far."""
    x, y = eye.outline.T
    near = np.abs(x - eye.iris[0]) < 0.5 * eye.iris_radius
    up = (seen["upper"] - LASHES) / np.median(y[near & (y > 0)])
    down = seen["lower"] / np.median(y[near & (y < 0)])
    blend = ramp(y, -0.15, 0.15)
    outline = np.stack([x, y * (down + (up - down) * blend)], 1)
    # The height of the iris is the least certain value: its top and bottom are covered.
    iris = np.array([seen["iris_x"], (eye.iris[1] + seen["pupil_y"]) / 2, eye.iris[2]])
    return replace(eye, outline=outline, iris=iris)


@dataclass(frozen=True)
class Quiet:
    """Small changes inside the eyelid opening of the baseline. The lids themselves stay."""

    curve: float = 0.7  # share of the way from the baseline towards an eyeball
    most: float = 0.35  # the curvature never moves the surface further than this
    under_upper: float = 0.32  # depth of the shadow below the upper lid
    under_lower: float = 0.06
    iris: float = 0.0  # depth of the soft iris hollow
    pupil: float = 0.0


QUIET = {
    "v5d1": Quiet(),
    "v5d2": Quiet(iris=0.08, pupil=0.20),
    "v5d3": Quiet(iris=0.12, pupil=0.32),
}


def fit_ball(eye: Eye, x, y, z) -> Eye:
    """Eyeball that follows the baseline surface best, so that nothing starts to protrude."""

    def miss(q):
        ball = q[2] + np.sqrt(np.maximum(eye.radius**2 - (x - q[0]) ** 2 - (y - q[1]) ** 2, 1.0))
        return np.r_[ball - z, 0.5 * (q[0] - eye.iris[0] / 2), 0.2 * q[1]]

    q = least_squares(miss, [0.0, 1.0, np.median(z) - eye.radius], loss="soft_l1", f_scale=0.3).x
    return replace(eye, side=float(q[0]), height=float(q[1]), depth=float(q[2]))


def calm_eye(eye: Eye, style: Quiet, x, y, z) -> tuple[np.ndarray, np.ndarray]:
    """New heights inside the opening. Outside it the result is exactly z."""
    deep = np.maximum(-eye.outside(x, y), 0)  # distance to the nearest lid margin
    inner = deep > 0.8
    ball = fit_ball(eye, x[inner], y[inner], z[inner])
    change = style.curve * (ball.ball(x, y) - z)
    change = style.most * np.tanh(change / style.most) * ramp(deep, 0, 1.0)
    cx, cy = eye.outline.T
    half = np.ptp(cx) / 2
    toward = np.clip(1 - ((x - cx.mean()) / half) ** 2, 0, 1)
    points = np.stack([x, y], 1)
    for side, depth, near, far in ((cy > 0, style.under_upper, 0.6, 2.2),
                                   (cy < 0, style.under_lower, 0.3, 1.2)):  # fmt: skip
        gap = cKDTree(eye.outline[side]).query(points)[0]
        change -= depth * toward * ramp(deep, 0, 0.45) * (1 - ramp(gap, near, far))
    r, size = np.hypot(x - eye.iris[0], y - eye.iris[1]), eye.iris_radius
    # One soft edge at the sides that dies away towards both lids: no ring and no groove.
    high, low = (y - eye.iris[1]) / size, (eye.iris[1] - y) / size
    fade = (1 - 0.8 * ramp(high, 0.0, 0.8)) * (1 - 0.7 * ramp(low, 0.2, 0.95)) * ramp(deep, 0, 0.8)
    change -= style.iris * (1 - ramp(r, size - 0.4, size + 0.4)) * fade
    change -= style.pupil * np.exp(-((r / (0.31 * size)) ** 2)) * ramp(deep, 0, 0.8)
    return z + change, np.clip(np.abs(change) / 0.03, 0, 1) * (deep > 0)
