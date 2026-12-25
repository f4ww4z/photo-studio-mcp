"""Deterministic, explainable auto-crop and straighten.

Inputs are face boxes, area masks and the source pixels; no other model is involved.

Hard constraints (a candidate breaking one is never chosen)
  * every face is inside, with FACE_MARGIN face-heights around it where the source allows
    (a detection under TINY_FACE px that is not on a person is taken for a false alarm)
  * every lit screen keeps all of what the source frame shows of it, with a little space
  * at least MIN_AREA of the source area is kept
  * no blank corners after straightening

Soft score (see WEIGHT): eye_line, subject, headroom, empty, slicing, slivers, area.
A crop must beat the full frame by FULL_FRAME_MARGIN, otherwise the full frame is returned.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

ASPECTS = {"original": None, "1:1": 1.0, "4:5": 4 / 5, "3:2": 3 / 2, "16:9": 16 / 9,
           "9:16": 9 / 16}
AUTO = ("original", "3:2", "4:5", "16:9", "1:1")
WORK_SIDE = 480            # the search runs on copies of this size
MIN_AREA = 0.45
FACE_MARGIN = 0.5          # in face heights
SCREEN_MARGIN = 0.06       # in screen widths/heights
FULL_FRAME_MARGIN = 0.12
TINY_FACE = 16             # px high in the source
SIMILAR = 1.5              # the biggest face leads only if it has this many times the area
NEW_ASPECT_COST = 0.10     # "auto" keeps the original shape unless another is clearly better
FLIP_COST = 0.40           # extra cost in "auto" for turning portrait into landscape or back
LIT = 0.35                 # median brightness above which a display counts as switched on
BLANK = 0.06               # brightness spread below which it is an empty whiteboard
MIN_ROLL, MAX_ROLL = 0.4, 4.0

WEIGHT = dict(
    eye_line=1.0,    # face-area weighted eye line near the upper third
    subject=0.8,     # main face near a third line; a group of similar faces centred
    headroom=0.5,    # a little space above the highest head, not a lot
    empty=-1.0,      # share of the crop that is bare ceiling or floor
    slicing=-1.2,    # crop edges running through people (bottom edge counts less)
    slivers=-0.4,    # per person of whom only a thin part is left at the edge
    area=1.0,        # mild preference for keeping the picture
)


@dataclass
class Crop:
    box: tuple[int, int, int, int]   # x0, y0, x1, y1 in the (straightened) source frame
    angle: float                     # degrees counter-clockwise applied before cropping
    aspect: str
    full_frame: bool
    reasons: list[str] = field(default_factory=list)


def estimate_roll(gray: np.ndarray, ignore: np.ndarray | None = None) -> float:
    """Counter-clockwise rotation (degrees) that would level the picture, or 0 if the straight
    lines do not clearly agree or the tilt is outside MIN_ROLL..MAX_ROLL."""
    f = 1000 / max(gray.shape)
    g = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(cv2.GaussianBlur(g, (0, 0), 1.0), 50, 150)
    if ignore is not None:  # lines on people say nothing about level
        edges[cv2.resize(ignore.astype("f4"), (g.shape[1], g.shape[0])) > 0.5] = 0
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, 60, minLineLength=80, maxLineGap=4)
    if lines is None:
        return 0.0
    x0, y0, x1, y1 = lines.reshape(-1, 4).astype(float).T
    dx, dy = x1 - x0, y1 - y0
    length = np.hypot(dx, dy)
    horizontal = np.abs(dx) >= np.abs(dy)
    sx = np.where(dx < 0, -1, 1)
    sy = np.where(dy < 0, -1, 1)
    deviation = np.degrees(np.where(horizontal, np.arctan2(dy * sx, dx * sx),
                                    np.arctan2(-dx * sy, dy * sy)))

    def estimate(select, agreement):
        select = select & (np.abs(deviation) <= 10)
        if select.sum() < 6:
            return None
        d, w = deviation[select], length[select]
        order = np.argsort(d)
        median = d[order][np.searchsorted(np.cumsum(w[order]), w.sum() / 2)]
        near = np.abs(d - median) <= 0.75
        if w[near].sum() / w.sum() < agreement:
            return None
        return float(np.average(d[near], weights=w[near]))

    vertical = estimate(~horizontal, 0.5)
    level = estimate(horizontal, 0.5)
    if vertical is not None and level is not None:
        if abs(vertical - level) > 1.0:
            return 0.0
        roll = 0.6 * vertical + 0.4 * level
    elif vertical is not None:
        roll = vertical
    else:
        # horizontals alone are easily bent by perspective: ask for more agreement
        roll = estimate(horizontal, 0.7)
    if roll is None or not MIN_ROLL <= abs(roll) <= MAX_ROLL:
        return 0.0
    return round(roll, 2)


def rotate(image: np.ndarray, angle: float, interpolation=cv2.INTER_LANCZOS4) -> np.ndarray:
    """Rotate counter-clockwise about the centre, keeping the canvas size."""
    if not angle:
        return image
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(image, m, (w, h), flags=interpolation)


def apply(image: np.ndarray, crop: Crop, scale: float = 1) -> np.ndarray:
    """Straighten and cut an image that is `scale` times the size the crop was planned on."""
    x0, y0, x1, y1 = (round(v * scale) for v in crop.box)
    return rotate(image, crop.angle)[y0:y1, x0:x1].copy()


def _integral(a: np.ndarray) -> np.ndarray:
    return cv2.integral(a.astype("f4"), sdepth=cv2.CV_64F)


def _sum(ii, x0, y0, x1, y1):
    return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]


class _Scene:
    """The picture at working size, with everything the constraints and terms need."""

    def __init__(self, rgb, faces, masks, angle):
        H, W = rgb.shape[:2]
        f = min(1.0, WORK_SIDE / max(W, H))
        self.ww, self.wh = ww, wh = round(W * f), round(H * f)
        fx, fy = ww / W, wh / H
        matrix = cv2.getRotationMatrix2D((ww / 2, wh / 2), angle, 1)
        self.rotated = bool(angle)

        def warp(a, interpolation=cv2.INTER_LINEAR):
            a = cv2.resize(a.astype("f4"), (ww, wh), interpolation=cv2.INTER_AREA)
            return cv2.warpAffine(a, matrix, (ww, wh), flags=interpolation) if angle else a

        def turn(points):
            points = points * (fx, fy)
            return points @ matrix[:, :2].T + matrix[:, 2] if angle else points

        valid = warp(np.ones((H, W)), cv2.INTER_NEAREST) > 0.5
        if angle:
            valid = cv2.erode(valid.astype("u1"), np.ones((3, 3)), borderValue=0) > 0
        self.invalid = _integral(~valid)
        zeros = np.zeros((wh, ww), "f4")

        def mask(k):
            return warp(masks[k]) if k in masks else zeros

        person = mask("person")
        self.person = _integral(person)
        self.empty = _integral(np.clip(mask("ceiling") + mask("floor"), 0, 1))

        # faces: centre turns with the picture, size stays
        boxes, eyes, frontal = [], [], []
        for face in faces:
            cx, cy = turn(np.array([face.centre]))[0]
            w, h = face.w * fx, face.h * fy
            boxes.append((cx - w / 2, cy - h / 2, w, h))
            pts = turn(face.landmarks)
            eyes.append(pts[:2, 1].mean())
            eye_dist = np.linalg.norm(face.landmarks[1] - face.landmarks[0]) + 1e-6
            off = abs(face.landmarks[2, 0] - face.landmarks[:2, 0].mean()) / eye_dist
            frontal.append(off < 0.35)
        self.boxes = np.array(boxes, "f8").reshape(-1, 4)
        self.eyes = np.array(eyes, "f8")
        self.frontal = np.array(frontal, bool)

        # required rectangles (x0, y0, x1, y1), clipped to what the source has
        self.required = []
        for x, y, w, h in boxes:
            m = FACE_MARGIN * h
            self.required.append(self._clip(x - m, y - m, x + w + m, y + h + m))
        self.screens = 0
        if "screen" in masks:  # TVs are often labelled as posters, so both count
            grey = warp(rgb.astype("f4").mean(-1) / 255)
            n, label, stats, _ = cv2.connectedComponentsWithStats(
                (mask("screen") > 0.5).astype("u1"))
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                if area >= 0.005 * ww * wh and np.median(grey[label == i]) > LIT \
                        and grey[label == i].std() > BLANK:
                    # breathing room, so the crop edge never touches the screen
                    sx, sy = SCREEN_MARGIN * w, SCREEN_MARGIN * h
                    self.required.append(self._clip(x - sx, y - sy, x + w + sx, y + h + sy))
                    self.screens += 1

        n, label, stats, _ = cv2.connectedComponentsWithStats((person > 0.5).astype("u1"))
        big = sorted((i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.002 * ww * wh),
                     key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:12]
        self.people = [(_integral(label == i), float(stats[i, cv2.CC_STAT_AREA])) for i in big]

        self.subject_x, self.group = None, True
        if len(boxes):
            weight = self.boxes[:, 2] * self.boxes[:, 3] * np.where(self.frontal, 1.0, 0.6)
            # "similar size" is about size alone; frontality only picks who leads
            areas = np.sort(self.boxes[:, 2] * self.boxes[:, 3])[::-1]
            centres = self.boxes[:, 0] + self.boxes[:, 2] / 2
            if len(areas) == 1 or areas[0] >= SIMILAR * areas[1]:
                self.subject_x, self.group = float(centres[np.argmax(weight)]), False
            else:
                self.subject_x = float(np.average(centres, weights=weight))

    def _clip(self, x0, y0, x1, y1):
        return (int(np.clip(np.floor(x0), 0, self.ww)), int(np.clip(np.floor(y0), 0, self.wh)),
                int(np.clip(np.ceil(x1), 0, self.ww)), int(np.clip(np.ceil(y1), 0, self.wh)))

    def feasible(self, x0, y0, x1, y1):
        ok = _sum(self.invalid, x0, y0, x1, y1) < 0.5
        ok &= (x1 - x0) * (y1 - y0) >= MIN_AREA * self.ww * self.wh * 0.995
        for a, b, c, d in self.required:
            if self.rotated:  # the margin may reach a blank corner
                a, b, c, d = self._shrink(a, b, c, d)
            ok &= (x0 <= a) & (y0 <= b) & (x1 >= c) & (y1 >= d)
        return ok

    def _shrink(self, a, b, c, d):
        """Pull a required rectangle out of the blank corners ("where the source allows")."""
        while c - a > 2 and d - b > 2 and _sum(self.invalid, a, b, c, d) > 0.5:
            a, b, c, d = a + 1, b + 1, c - 1, d - 1
        return a, b, c, d

    def terms(self, x0, y0, x1, y1) -> dict[str, np.ndarray]:
        """Unweighted score terms for arrays of candidate rectangles."""
        ww, wh = self.ww, self.wh
        cw, ch = x1 - x0, y1 - y0
        area = cw * ch
        t = {}
        zero = np.zeros(len(x0))
        if len(self.boxes):
            sizes = self.boxes[:, 2] * self.boxes[:, 3]
            eye = np.average(self.eyes, weights=sizes)
            t["eye_line"] = np.exp(-(((eye - y0) / ch - 1 / 3) / 0.13) ** 2)
            rel = (self.subject_x - x0) / cw
            if self.group:
                t["subject"] = np.exp(-((rel - 0.5) / 0.15) ** 2)
            else:
                third = np.minimum(abs(rel - 1 / 3), abs(rel - 2 / 3))
                t["subject"] = np.exp(-(third / 0.12) ** 2)
            top = max(0.0, float((self.boxes[:, 1] - 0.35 * self.boxes[:, 3]).min()))
            t["headroom"] = np.exp(-(((top - y0) / ch - 0.12) / 0.12) ** 2)
        else:
            t["eye_line"] = t["subject"] = t["headroom"] = zero
        t["empty"] = _sum(self.empty, x0, y0, x1, y1) / area
        # person share along each edge that is not already the edge of the source
        band = 2

        def side(a, b, c, d):
            return _sum(self.person, a, b, c, d) / ((c - a) * (d - b))

        t["slicing"] = (
            np.where(y0 > 0, side(x0, y0, x1, y0 + band), 0)
            + np.where(x0 > 0, side(x0, y0, x0 + band, y1), 0)
            + np.where(x1 < ww, side(x1 - band, y0, x1, y1), 0)
            + 0.4 * np.where(y1 < wh, side(x0, y1 - band, x1, y1), 0))
        slivers = zero.copy()
        for ii, size in self.people:
            kept = _sum(ii, x0, y0, x1, y1) / size
            slivers += (kept > 0.01) & (kept < 0.3)
        t["slivers"] = slivers
        t["area"] = area / (ww * wh)
        return t

    def score(self, *rects):
        t = self.terms(*rects)
        return sum(WEIGHT[k] * v for k, v in t.items())

    def candidates(self, ratio: float):
        """Coarse grid of rectangles with width/height == ratio."""
        ww, wh = self.ww, self.wh
        widest = min(ww, wh * ratio)
        narrowest = min(widest, np.sqrt(MIN_AREA * ww * wh * ratio))
        step = max(1, max(ww, wh) // 48)
        out = []
        for width in np.linspace(widest, narrowest, 16):
            w, h = min(ww, round(width)), min(wh, round(width / ratio))
            xs = np.unique(np.append(np.arange(0, ww - w + 1, step), ww - w))
            ys = np.unique(np.append(np.arange(0, wh - h + 1, step), wh - h))
            gx, gy = np.meshgrid(xs, ys)
            out.append(np.stack([gx.ravel(), gy.ravel(), gx.ravel() + w, gy.ravel() + h]))
        return np.concatenate(out, axis=1), step

    def best(self, ratio: float):
        """(score, rect) of the best feasible rectangle of this shape, or None."""
        rects, step = self.candidates(ratio)
        rects = rects[:, self.feasible(*rects)]
        if not rects.shape[1]:
            return None
        scores = self.score(*rects)
        fine = []
        offsets = np.arange(-step, step + 1)
        for i in np.argsort(-scores, kind="stable")[:6]:
            x0, y0, x1, y1 = rects[:, i]
            for dw in range(-step, step + 1):
                w = int(x1 - x0 + dw)
                h = round(w / ratio)
                if not (0 < w <= self.ww and 0 < h <= self.wh):
                    continue
                gx, gy = np.meshgrid(np.clip(x0 + offsets, 0, self.ww - w),
                                     np.clip(y0 + offsets, 0, self.wh - h))
                fine.append(np.stack([gx.ravel(), gy.ravel(), gx.ravel() + w, gy.ravel() + h]))
        if fine:
            f = np.concatenate(fine, axis=1)
            f = f[:, self.feasible(*f)]
            rects = np.concatenate([rects, f], axis=1)
            scores = np.concatenate([scores, self.score(*f)])
        i = int(np.argmax(scores))
        return float(scores[i]), tuple(int(v) for v in rects[:, i])

    def largest(self, ratio: float):
        """The biggest usable rectangle of the source's shape: the "full frame"."""
        if not self.rotated:
            return (0, 0, self.ww, self.wh)
        rects, _ = self.candidates(ratio)
        rects = rects[:, self.feasible(*rects)]
        if not rects.shape[1]:
            return None
        area = (rects[2] - rects[0]) * (rects[3] - rects[1])
        rects = rects[:, area == area.max()]
        return tuple(int(v) for v in rects[:, rects.shape[1] // 2])

    def evaluate(self, rect) -> dict[str, float]:
        return {k: float(v[0]) for k, v in self.terms(*(np.array([v]) for v in rect)).items()}


def _explain(scene: _Scene, rect, full) -> list[str]:
    new, old = scene.evaluate(rect), scene.evaluate(full)
    x0, y0, x1, y1 = rect
    cw, ch = x1 - x0, y1 - y0
    out = [f"keeps {new['area']:.0%} of the source area"]
    if len(scene.boxes):
        sizes = scene.boxes[:, 2] * scene.boxes[:, 3]
        eye = np.average(scene.eyes, weights=sizes)
        before = (eye - full[1]) / (full[3] - full[1])
        out.append(f"all {len(scene.boxes)} face(s) stay inside with margin")
        out.append(f"eye line at {(eye - y0) / ch:.0%} from the top (was {before:.0%}; aim 33%)")
        who = "group centre" if scene.group else "main subject"
        before = (scene.subject_x - full[0]) / (full[2] - full[0])
        aim = "50%" if scene.group else "33% or 67%"
        out.append(f"{who} at {(scene.subject_x - x0) / cw:.0%} across "
                   f"(was {before:.0%}; aim {aim})")
    if old["empty"] - new["empty"] > 0.02:
        out.append(f"less bare ceiling/floor: {old['empty']:.0%} -> {new['empty']:.0%}")
    if new["slicing"] > 0.15:
        out.append("note: a crop edge runs through a person")
    if new["slivers"]:
        out.append("note: a person is reduced to a sliver at the edge")
    return out


def _plausible(face, person, width: int, height: int) -> bool:
    """Real tiny faces sit on a person; a ceiling fan "face" does not."""
    if face.h >= TINY_FACE or person is None:
        return True
    ph, pw = person.shape
    x0, x1 = int(face.x * pw / width), int(np.ceil((face.x + face.w) * pw / width))
    y0, y1 = int(face.y * ph / height), int(np.ceil((face.y + face.h) * ph / height))
    patch = person[max(0, y0):y1, max(0, x0):x1]
    return patch.size > 0 and float((patch > 0.5).mean()) >= 0.3


def plan(rgb: np.ndarray, faces: list, masks: dict, aspect: str = "auto",
         straighten: bool = True) -> Crop:
    """Choose straighten angle and crop box for a uint8 RGB picture."""
    if aspect != "auto" and aspect not in ASPECTS:
        raise ValueError(f"aspect must be one of auto, {', '.join(ASPECTS)}; got {aspect!r}")
    H, W = rgb.shape[:2]
    notes = []
    real = [f for f in faces if _plausible(f, masks.get("person"), W, H)]
    if len(real) < len(faces):
        notes.append(f"ignored {len(faces) - len(real)} tiny face-like detection(s) that are not "
                     "on a person")
        faces = real
    angle = 0.0
    if straighten:
        angle = estimate_roll(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), masks.get("person"))
    scene = _Scene(rgb, faces, masks, angle)
    full = scene.largest(W / H)
    if angle and full is None:
        notes.append(f"a {angle:+.2f} degree straighten would cut a face or screen, so none")
        angle = 0.0
        scene = _Scene(rgb, faces, masks, angle)
        full = scene.largest(W / H)
    if angle:
        notes.append(f"straightened by {angle:+.2f} degrees (counter-clockwise positive), "
                     "blank corners cropped away")

    names = AUTO if aspect == "auto" else (aspect,)
    found = []
    for name in names:
        ratio = ASPECTS[name] or W / H
        best = scene.best(ratio)
        if best:
            cost = NEW_ASPECT_COST if aspect == "auto" and name != "original" else 0.0
            if aspect == "auto" and (ratio - 1) * (W / H - 1) < 0:
                cost += FLIP_COST
            found.append((best[0] - cost, name, best[1]))

    full_score = float(scene.score(*(np.array([v]) for v in full))[0])
    same_shape = aspect == "auto" or abs((ASPECTS[aspect] or W / H) - W / H) < 0.01
    choice = max(found, key=lambda c: c[0]) if found else None
    keep_full = choice is None or (same_shape and choice[0] < full_score + FULL_FRAME_MARGIN)
    if keep_full:
        if choice is None:
            notes.append(f"no {aspect} crop can keep every face and lit screen whole and at least "
                         f"{MIN_AREA:.0%} of the area, so the full frame is kept")
        else:
            notes.append("no crop is clearly better than the full frame")
        rect, name = full, "original"
    else:
        _, name, rect = choice
        notes += _explain(scene, rect, full)
        if name != "original":
            notes.append(f"aspect {name}" + (" picked automatically" if aspect == "auto" else ""))
    if not len(scene.boxes):
        notes.append("no faces found, so only area and empty-space rules applied")
    if scene.screens:
        notes.append(f"{scene.screens} lit screen(s) kept as whole as the source shows them")

    fx, fy = W / scene.ww, H / scene.wh
    x0, y0, x1, y1 = rect
    box = (round(x0 * fx), round(y0 * fy), min(W, round(x1 * fx)), min(H, round(y1 * fy)))
    return Crop(box=box, angle=angle, aspect=name,
                full_frame=not angle and box == (0, 0, W, H), reasons=notes)
