"""Face detection (YuNet) and identity-checked sharpening (SwinIR + 4xFaceUpDAT + SFace).

No generative face restoration: plain super-resolution networks, blended partially, and kept
only if a face recogniser still sees the same person.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from . import models

MIN_HEIGHT = 16        # px in the source; smaller faces are left alone
MAX_HEIGHT = 400       # px in the source; bigger faces already have enough pixels
MARGIN = 0.7           # crop margin around the face, times max(w, h)
WEIGHTS = (.95, .8, .65, .5, .35)
FULL_HEIGHT = 28       # px; below this the strongest allowed weight falls, or skin turns waxy
SMALL_WEIGHT = .75     # strongest weight for a face of MIN_HEIGHT
THRESHOLD = .60        # minimum SFace cosine similarity to the original


@dataclass
class Face:
    """YuNet result in source pixels."""
    x: float
    y: float
    w: float
    h: float
    landmarks: np.ndarray  # 5x2: eyes, nose tip, mouth corners
    score: float = 1.0

    @property
    def centre(self):
        return self.x + self.w / 2, self.y + self.h / 2

    def row(self, scale: float = 1.0, offset=(0, 0)) -> np.ndarray:
        """The 15-value row SFace's alignCrop expects, in a scaled and shifted frame."""
        ox, oy = offset
        pts = self.landmarks * scale - (ox, oy)
        return np.array([self.x * scale - ox, self.y * scale - oy, self.w * scale,
                         self.h * scale, *pts.ravel(), self.score], "f4")


def _iou(a: Face, b: Face) -> float:
    ix = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    return inter / (a.w * a.h + b.w * b.h - inter + 1e-6)


def _detect_at(rgb: np.ndarray, scale: float) -> list[Face]:
    img = cv2.resize(rgb[..., ::-1], None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    with models.LOCK:
        detector = models.face_detector()
        detector.setInputSize((img.shape[1], img.shape[0]))
        rows = detector.detect(img)[1]
    if rows is None:
        return []
    return [Face(*(r[:4] / scale).tolist(), r[4:14].reshape(5, 2) / scale, float(r[14]))
            for r in rows]


def detect(rgb: np.ndarray) -> list[Face]:
    """Faces with score >= .6, largest first. Detection runs on a 2x copy (small faces); large
    pictures are capped and get a second small-scale pass for close-up faces."""
    long_side = max(rgb.shape[:2])
    found = _detect_at(rgb, min(2.0, 3200 / long_side))
    if long_side > 1600:
        for f in _detect_at(rgb, 640 / long_side):
            if all(_iou(f, g) < .3 for g in found):
                found.append(f)
    return sorted(found, key=lambda f: -f.h)


def crop_rect(face: Face, width: int, height: int) -> tuple[int, int, int, int]:
    m = max(face.w, face.h) * MARGIN
    return (int(max(0, face.x - m)), int(max(0, face.y - m)),
            int(min(width, face.x + face.w + m)), int(min(height, face.y + face.h + m)))


def head_mask(face: Face, rect, scale: int, size: float = 1.0) -> np.ndarray:
    """Feathered ellipse over head and hair, for the source rect at output scale."""
    x0, y0, x1, y1 = rect
    yy, xx = np.mgrid[0:(y1 - y0) * scale, 0:(x1 - x0) * scale].astype("f4")
    cx = (face.centre[0] - x0) * scale
    cy = (face.centre[1] - .08 * face.h - y0) * scale
    d = np.hypot((xx - cx) / (.72 * size * face.w * scale), (yy - cy) / (.78 * size * face.h * scale))
    t = ((1.25 - d) / .4).clip(0, 1)
    return t * t * (3 - 2 * t)


def own_mask(i: int, found: list[Face], rect, scale: int) -> np.ndarray:
    """Head mask of face i with every other face cut out, so sharpening one person never
    touches a neighbour who was skipped, or who has a different strength."""
    mask = head_mask(found[i], rect, scale)
    for j, other in enumerate(found):
        if j != i and _iou(found[i], other) < .5:  # above that: the same face detected twice
            mask = mask * (1 - head_mask(other, rect, scale, size=.8))
    return mask


@dataclass
class Patch:
    """A sharpened face, placed at rect=(x0,y0,x1,y1) in output pixels."""
    rect: tuple[int, int, int, int]
    rgb: np.ndarray    # float32 [0,1]
    mask: np.ndarray   # float32 [0,1]


def restore(clean: np.ndarray, face: Face, scale: int) -> Patch:
    """Super-resolve the face crop of the de-JPEGed source and size it to the output scale."""
    x0, y0, x1, y1 = rect = crop_rect(face, clean.shape[1], clean.shape[0])
    # SwinIR (trained for fidelity, not to please) draws the crisp edges; FaceUpDAT keeps skin
    # from looking painted
    crisp, soft = (models.run(name, clean[y0:y1, x0:x1], scale=4, tile=256, tile_above=384 * 384)
                   for name in ("swinir_real_psnr.pth", "4xFaceUpDAT.safetensors"))
    big = .7 * crisp + .3 * soft
    big = big + .5 * (big - cv2.GaussianBlur(big, (0, 0), 2.2))  # radius fits the 4x size
    rgb = cv2.resize(big, ((x1 - x0) * scale, (y1 - y0) * scale), interpolation=cv2.INTER_AREA)
    return Patch(tuple(v * scale for v in rect), rgb.clip(0, 1), head_mask(face, rect, scale))


def overlap(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def merge(base: np.ndarray, placed: list[tuple[Patch, float]], rect) -> np.ndarray:
    """The region `rect` of base with all (patch, weight) pairs blended in.

    Overlapping faces are combined per pixel (the stronger mask dominates, coverage adds
    smoothly), so the result has no seams and does not depend on the order of the faces."""
    x0, y0, x1, y1 = rect
    out = base[y0:y1, x0:x1].copy()
    num = np.zeros_like(out)
    den = np.zeros((*out.shape[:2], 1), "f4")
    keep = np.ones_like(den)
    for patch, weight in placed:
        o = overlap(rect, patch.rect)
        if not o:
            continue
        here = np.s_[o[1] - y0:o[3] - y0, o[0] - x0:o[2] - x0]
        px, py = patch.rect[:2]
        there = np.s_[o[1] - py:o[3] - py, o[0] - px:o[2] - px]
        a = (patch.mask[there] * weight)[..., None]
        num[here] += a ** 4 * patch.rgb[there]
        den[here] += a ** 4
        keep[here] *= 1 - a
    mixed = np.where(den > 1e-12, num / np.maximum(den, 1e-12), out)
    return out * keep + mixed * (1 - keep)


def max_weight(height: float) -> float:
    """Tiny faces hold too little detail to sharpen fully: they keep more of their own pixels."""
    t = min(1.0, max(0.0, (height - MIN_HEIGHT) / (FULL_HEIGHT - MIN_HEIGHT)))
    return round(SMALL_WEIGHT + (WEIGHTS[0] - SMALL_WEIGHT) * t, 3)


def gate(base: np.ndarray, patches: list[Patch], score, weights=WEIGHTS, threshold=THRESHOLD,
         caps=None):
    """Blend each patch at the strongest weight that keeps the identity.

    caps: optional strongest weight per patch.
    score(i, region) -> similarity of face i, given the blended `base` region of patches[i].rect.
    Returns (blended copy of base, [(weight or None, similarity)] per patch)."""
    accepted: dict[int, float] = {}
    tried = [0.0] * len(patches)
    for i, patch in enumerate(patches):
        cap = caps[i] if caps else 1.0
        for weight in sorted({min(w, cap) for w in weights}, reverse=True):
            trial = accepted | {i: weight}
            placed = [(patches[j], w) for j, w in trial.items()]
            near = [j for j in trial if overlap(patch.rect, patches[j].rect)]
            sims = {j: score(j, merge(base, placed, patches[j].rect)) for j in near}
            tried[i] = sims[i]
            if min(sims.values()) >= threshold:
                accepted = trial
                break
    placed = [(patches[j], w) for j, w in accepted.items()]
    out = base.copy()
    for j in accepted:
        x0, y0, x1, y1 = patches[j].rect
        out[y0:y1, x0:x1] = merge(base, placed, patches[j].rect)
    report = [(accepted.get(i), score(i, merge(base, placed, p.rect)) if i in accepted
               else tried[i]) for i, p in enumerate(patches)]
    return out, report


def embedding(rgb: np.ndarray, row: np.ndarray) -> np.ndarray:
    """SFace feature of a float [0,1] RGB image, aligned with the given landmarks."""
    bgr = (rgb[..., ::-1] * 255).round().clip(0, 255).astype("u1")
    with models.LOCK:
        rec = models.face_recognizer()
        return rec.feature(rec.alignCrop(bgr, row)).copy()


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    with models.LOCK:
        return float(models.face_recognizer().match(a, b, cv2.FaceRecognizerSF_FR_COSINE))


def sharpen(layers, source: np.ndarray, clean: np.ndarray, found: list[Face], scale: int,
            cache: dict):
    """Blend sharpened faces into layers.people. Returns (people layer, per-face report)."""
    reports = [{"box": [round(v) for v in (f.x, f.y, f.w, f.h)], "height_px": round(f.h),
                "weight": None, "similarity": None, "status": ""} for f in found]
    todo = []
    for i, f in enumerate(found):
        x0, y0, x1, y1 = [max(0, int(v * scale)) for v in (f.x, f.y, f.x + f.w, f.y + f.h)]
        if f.h < MIN_HEIGHT:
            reports[i]["status"] = f"left alone: under {MIN_HEIGHT} px high"
        elif f.h > MAX_HEIGHT:
            reports[i]["status"] = "left alone: already large enough"
        elif layers.le[y0:y1, x0:x1].mean() > .5:
            reports[i]["status"] = "left alone: inside a screen/poster, kept as original"
        else:
            todo.append(i)
            if i not in cache:
                p = cache[i] = restore(clean, found[i], scale)
                p.mask = own_mask(i, found, crop_rect(found[i], clean.shape[1], clean.shape[0]),
                                  scale)
    if not todo:
        return layers.people, reports
    patches = [cache[i] for i in todo]
    height, width = source.shape[:2]
    big = cv2.resize(source, (width * scale, height * scale), interpolation=cv2.INTER_CUBIC)
    refs = []
    for i, p in zip(todo, patches):
        x0, y0, x1, y1 = p.rect
        refs.append(embedding(big[y0:y1, x0:x1].astype("f4") / 255,
                              found[i].row(scale, (x0, y0))))

    def score(j, region):
        rect = patches[j].rect
        blended = layers.compose(region, rect)
        return similarity(refs[j], embedding(blended, found[todo[j]].row(scale, rect[:2])))

    people, result = gate(layers.people, patches, score,
                          caps=[max_weight(found[i].h) for i in todo])
    for i, (weight, sim) in zip(todo, result):
        reports[i].update(
            weight=weight, similarity=round(sim, 3),
            status="sharpened" if weight else "skipped: identity check failed at every weight")
    return people, reports
