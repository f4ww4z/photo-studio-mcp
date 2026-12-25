"""Area-aware grading (CPU). The constants were tuned by eye; change them with care."""
from dataclasses import dataclass

import cv2
import numpy as np

from . import looks
from .areas import AREAS

DEFAULTS = dict(wall_target=.77, max_gain=1.9, person_lift=.16, skin_lift=.10, ceiling=-.06,
                floor=-.08, wb=.9, chair_sat=.80, floor_sat=.82, vibrance=.14, clarity=.28,
                sharpen=.55, contrast=.38, vignette=.10, warmth=0.0,
                burn=.45, dodge=.4, face_rescue=.7, skin_even=.35, grade=1.0, grain=.5, output_scale=0)
# Without AI repair, sharpening also brings out JPEG blocks and halos, so it stays gentle, and the
# picture keeps its size
CLASSIC = dict(sharpen=.15, clarity=.12, grain=.3, output_scale=1)
# key -> (min, max, meaning)
SETTINGS = {
    "wall_target": (.4, .95, "brightness the walls are exposed to (sRGB 0..1)"),
    "max_gain": (1, 4, "largest overall exposure multiplier"),
    "person_lift": (-.3, .6, "extra exposure on people"),
    "skin_lift": (-.3, .5, "extra exposure on skin"),
    "ceiling": (-.5, .3, "exposure offset of the ceiling"),
    "floor": (-.5, .3, "exposure offset of the floor"),
    "wb": (0, 1, "white balance strength, measured from walls/ceiling"),
    "chair_sat": (0, 1.5, "saturation of blue chairs/tables"),
    "floor_sat": (0, 1.5, "saturation of blue floors/carpets"),
    "vibrance": (-.5, .6, "saturation of muted colours"),
    "clarity": (0, 1, "local contrast on fabric and objects"),
    "sharpen": (0, 2, "fine sharpening"),
    "contrast": (-.5, 1, "S-curve contrast"),
    "vignette": (0, .6, "corner darkening (skips people)"),
    "burn": (0, 1.5, "stops the background is darkened away from people"),
    "dodge": (0, 1, "stops people are brightened, mostly in midtones"),
    "face_rescue": (0, 1, "how much of a face lost in shadow is recovered"),
    "skin_even": (0, 1, "pull of skin hue to a natural line"),
    "grade": (0, 2, "strength of the look's colour grading"),
    "grain": (0, 3, "fine film grain; hides smoothness left by noise reduction"),
    "output_scale": (0, 2, "output size relative to the source, 0.25 or more; 0 = chosen from "
                     "face size; big photos are never enlarged"),
    "warmth": (-.05, .05, "warm (+) or cool (-) highlights"),
}


def validate_settings(settings: dict | None, look: str = "natural", ai: bool = True) -> dict:
    """Defaults updated with the given settings; ValueError explains anything unusable."""
    if look not in looks.LOOKS:
        raise ValueError(f"look must be one of {', '.join(looks.LOOKS)}; got {look!r}")
    merged = DEFAULTS | looks.LOOKS[look]["settings"] | ({} if ai else CLASSIC)
    if settings is None:
        return merged
    if not isinstance(settings, dict):
        raise ValueError("settings must be an object of {name: number}")
    known = ", ".join(f"{k} [{lo}..{hi}]" for k, (lo, hi, _) in SETTINGS.items())
    errors = []
    for key, value in settings.items():
        if key not in SETTINGS:
            errors.append(f"unknown setting '{key}'")
            continue
        lo, hi, meaning = SETTINGS[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"'{key}' must be a number, got {value!r}")
        elif not lo <= value <= hi:
            errors.append(f"'{key}'={value} is outside {lo}..{hi} ({meaning})")
        else:
            merged[key] = float(value)
    if errors:
        raise ValueError("; ".join(errors) + ". Known settings: " + known)
    return merged


box = lambda a, r: cv2.blur(a, (2 * r + 1,) * 2)


def guided(I, p, r, eps):
    """Guided filter: smooth p following the edges of I."""
    mi, mp = box(I, r), box(p, r)
    a = (box(I * p, r) - mi * mp) / (box(I * I, r) - mi * mi + eps)
    b = mp - a * mi
    return box(a, r) * I + box(b, r)


lin = lambda s: np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4).astype("f4")
srgb = lambda l: np.where(l <= .0031308, l * 12.92,
                          1.055 * np.maximum(l, 1e-8) ** (1 / 2.4) - .055).astype("f4")
lum = lambda x: x @ np.array([.2126, .7152, .0722], "f4")
lab = lambda x: cv2.cvtColor(x.astype("f4"), cv2.COLOR_RGB2LAB)
unlab = lambda x: cv2.cvtColor(x.astype("f4"), cv2.COLOR_LAB2RGB)


@dataclass
class Layers:
    """Everything at output resolution, float [0,1] RGB."""
    orig: np.ndarray      # source, Lanczos-resized
    lz: np.ndarray        # cleaned source, Lanczos-resized
    obj: np.ndarray       # picture used for objects (mostly AI detail)
    people: np.ndarray    # picture used for people (half original, half AI detail)
    ppl: np.ndarray       # HxWx1 weight of the people layer
    le: np.ndarray        # HxWx1 weight of untouched original (lettering/screens)
    M: dict               # edge-aware area masks

    def compose(self, people: np.ndarray, rect=None) -> np.ndarray:
        """Ungraded picture for a given people layer, optionally only for rect=(x0,y0,x1,y1).
        `people` must already be the size of rect."""
        s = np.s_[:, :] if rect is None else np.s_[rect[1]:rect[3], rect[0]:rect[2]]
        ppl, le = self.ppl[s], self.le[s]
        pic = self.obj[s] * (1 - ppl) + people * ppl
        return pic * (1 - le) + self.orig[s] * le


def leaked_wall(source: np.ndarray, masks: dict) -> np.ndarray:
    """Plain wall wrongly labelled as screen (bool, mask size). A real screen has a frame, so
    wall that runs into the "screen" without crossing any edge is still wall."""
    screen = masks["screen"].astype("f4") > .3
    if not screen.any():
        return screen
    if source.shape[:2] != screen.shape:  # masks of big photos are smaller than the photo
        source = cv2.resize(source, screen.shape[::-1], interpolation=cv2.INTER_AREA)
    q = cv2.GaussianBlur(lab(source.astype("f4") / 255), (0, 0), 1.5)
    slope = np.zeros(screen.shape, "f4")
    for c in range(3):
        slope = np.maximum(slope, np.hypot(cv2.Sobel(q[..., c], cv2.CV_32F, 1, 0, scale=1 / 8),
                                           cv2.Sobel(q[..., c], cv2.CV_32F, 0, 1, scale=1 / 8)))
    plain = ((slope < 1.2) & (q[..., 0] > 35)).astype("u1")
    core = cv2.erode(plain, np.ones((7, 7)))  # do not slip through small gaps in a frame
    wall = (masks["wall"].astype("f4") > .6) & ~screen
    n, label, stats, _ = cv2.connectedComponentsWithStats(core)
    leaked = np.zeros_like(screen)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 5e-4 * screen.size:
            continue
        part = label == i
        if (part & screen).any() and (part & wall).sum() > .002 * screen.size:
            leaked |= part
    grown = cv2.dilate(leaked.astype("u1"), np.ones((15, 15))) > 0
    return grown & (plain > 0) & screen


def prepare(source: np.ndarray, up: np.ndarray, lz: np.ndarray, masks: dict) -> Layers:
    """source: uint8 RGB at source size; up, lz: uint8 RGB at output size."""
    up, lz = up.astype("f4") / 255, lz.astype("f4") / 255
    H, W = up.shape[:2]
    g = lum(lz)
    orig = cv2.resize(source.astype("f4") / 255, (W, H), interpolation=cv2.INTER_LANCZOS4).clip(0, 1)
    leaked = leaked_wall(source, masks)
    if leaked.any():
        masks = dict(masks, screen=np.where(leaked, 0, masks["screen"]),
                     wall=np.where(leaked, np.maximum(masks["wall"], 1 - masks["person"]),
                                   masks["wall"]))
    M = {k: guided(g, cv2.resize(masks[k].astype("f4"), (W, H)), 8, 1e-4).clip(0, 1) for k in AREAS}
    # tighten the people mask so their exposure lift does not glow onto the wall behind
    t = ((M["person"] - .35) / .5).clip(0, 1)
    M["person"] = t * t * (3 - 2 * t)
    lettering = cv2.dilate((cv2.resize(masks["screen"].astype("f4"), (W, H)) > .3).astype("u1"),
                           np.ones((5, 5))).astype("f4")
    # blank boards carry no lettering: drop low-detail regions so they are graded like the wall
    n, lbl = cv2.connectedComponents((lettering > 0).astype("u1"))
    for i in range(1, n):
        inner = g[cv2.erode((lbl == i).astype("u1"), np.ones((41, 41))) > 0]
        if (inner.size and inner.std() < .06) or (lbl == i).mean() < 5e-4:
            lettering[lbl == i] = 0
            M["screen"][lbl == i] = 0
    lettering = cv2.GaussianBlur(lettering, (0, 0), 1.5)
    person = M["person"]
    # Screens/lettering keep ONLY original pixels. Objects get no more AI detail than people:
    # furniture crisper than the faces makes the faces look blurred
    ppl = np.maximum(cv2.GaussianBlur(person, (0, 0), 4), person)[..., None]
    return Layers(orig=orig, lz=lz, obj=lz * .45 + up * .55,
                  people=orig * .25 + lz * .25 + up * .5,
                  ppl=ppl, le=lettering[..., None], M=M)


def finish(layers: Layers, pic: np.ndarray, settings: dict, look: str = "natural",
           found=(), scale: int = 1) -> np.ndarray:
    """Grade the composed picture; returns uint8 RGB."""
    P, M, le, orig = settings, layers.M, layers.le, layers.orig
    lz = layers.lz
    H, W = lz.shape[:2]
    g = lum(lz)
    lettering = le[..., 0]
    person, screen = M["person"], np.maximum(M["screen"], M["light"])
    # skin = person area AND skin chroma
    l0 = lab(lz)
    A, B = l0[..., 1], l0[..., 2]
    skin = person * np.exp(-(((A - 13) / 9) ** 2 + ((B - 15) / 10) ** 2)) \
        * np.clip((l0[..., 0] - 12) / 12, 0, 1)
    skin = np.clip(cv2.GaussianBlur(skin, (0, 0), 3) * 1.6, 0, 1)
    x = lin(pic)
    # white balance measured from the walls/ceiling actually in the picture
    ref = ((M["wall"] + M["ceiling"] > .8) & (g > np.percentile(g, 45)) & (g < .93)
           & (np.hypot(A, B) < 14))
    gain = 1.
    if ref.mean() > .02:
        c = np.median(x[ref], 0)
        wb = (lum(c) / c) ** P["wb"]
        x = x * wb
        x *= 1 / lum(wb)
        wr = (M["wall"] > .8) & ref
        gain = np.clip(lin(np.float32(P["wall_target"]))
                       / np.median(lum(x)[wr if wr.sum() > 5000 else ref]), .6, P["max_gain"])
    # exposure in stops, per area
    ev = np.log2(gain) * (1 - .85 * screen) + P["person_lift"] * 2 * person \
        + P["skin_lift"] * 2 * skin + P["ceiling"] * 2 * M["ceiling"] + P["floor"] * 2 * M["floor"]
    # edge-aware shadow fill, weighted to people
    Y = lum(x) * gain
    base = np.exp(guided(np.log(Y + 1e-3), np.log(Y + 1e-3), 40, .15))
    ev += np.clip(np.log2(.16 / (base + .02)), 0, 1.6) * (.12 + .28 * person) * (1 - screen)
    ev += looks.dodge_and_burn(lum(x) * 2 ** ev, M, found, scale, skin,
                               np.maximum(lettering, M["light"]), P)
    x = x * (2 ** ev)[..., None]
    # filmic shoulder on luminance keeps lamps and white shirts from clipping
    Y = lum(x)
    k = .62
    S = np.where(Y > k, k + (1 - k) * (1 - np.exp(-(Y - k) / (1 - k))), Y)
    x = x * (S / np.maximum(Y, 1e-5))[..., None]
    mx = x.max(-1, keepdims=True)
    over = np.clip((mx - 1) / np.maximum(mx - S[..., None], 1e-5), 0, 1)
    x = x * (1 - over) + S[..., None] * over
    q = lab(srgb(x.clip(0, 1)))
    L, A, B = q[..., 0], q[..., 1], q[..., 2]
    # neutralise leftover cast on surfaces that should be neutral, using only low-frequency colour
    neut = np.clip(M["wall"] + M["ceiling"] + .5 * M["table"] + .4 * M["curtain"], 0, 1) \
        * np.exp(-(np.hypot(A, B) / 14) ** 2)
    A -= .75 * neut * cv2.GaussianBlur(A * neut, (0, 0), 25) \
        / (cv2.GaussianBlur(neut, (0, 0), 25) + 1e-3)
    B -= .75 * neut * cv2.GaussianBlur(B * neut, (0, 0), 25) \
        / (cv2.GaussianBlur(neut, (0, 0), 25) + 1e-3)
    # lamps, whiteboards and other bright near-white things: remove tint
    wh = np.clip((L - 66) / 12, 0, 1) * np.exp(-(np.hypot(A, B) / 14) ** 2) \
        * (1 - person) * (1 - lettering) * .85
    A *= 1 - wh
    B *= 1 - wh
    # colour per area
    C = np.hypot(A, B)
    s = 1 + P["vibrance"] * np.exp(-(C / 40) ** 2) * (1 - .6 * skin)
    blue = np.clip((-B - 12) / 20, 0, 1) * (1 - person) * (1 - M["screen"])
    floor = np.clip(M["floor"], 0, 1)
    calm = blue * ((1 - floor) * (1 - P["chair_sat"]) + floor * (1 - P["floor_sat"]))
    s *= 1 - calm + .12 * (M["plant"] + M["food"])
    A *= s
    B *= s
    # loud violet-blue plastic also turns towards navy and gets darker, so it stops competing
    turn = np.radians(-38) * calm * (A > 0)
    A, B = A * np.cos(turn) - B * np.sin(turn), A * np.sin(turn) + B * np.cos(turn)
    L = L * (1 - .2 * calm)
    looks.even_skin(A, B, skin, P["skin_even"])
    # contrast curve, then clarity: fabrics/books yes, skin and plain walls no
    t = L / 100
    L = 100 * (t + P["contrast"] * t * (1 - t) * (2 * t - 1) * 2 * (1 - .5 * skin))
    b1 = guided(L / 100, L / 100, 24, .01) * 100
    flat = np.clip(M["wall"] + M["ceiling"], 0, 1)
    cl = P["clarity"] * (1 - .55 * skin) * (1 - .8 * flat) * (1 - lettering)
    L = L + (L - b1) * cl
    L = looks.colour_grade(L, A, B, skin, person, np.maximum(lettering, .5 * M["light"]), look,
                           P["grade"])
    f = L - cv2.GaussianBlur(L, (0, 0), 1.4)
    f = np.sign(f) * np.maximum(np.abs(f) - .4, 0)
    L = L + np.clip(f * P["sharpen"] * (1 - .1 * skin) * (1 - .8 * flat) * (.6 + .4 * person)
                    * (1 - .6 * lettering), -6, 6)
    # gentle vignette that skips people, then warm highlights
    yy, xx = np.mgrid[-1:1:H * 1j, -1:1:W * 1j]
    L = L * (1 - P["vignette"] * np.clip((xx ** 2 + yy ** 2) / 2, 0, 1) ** 1.5
             * (1 - .8 * person)).astype("f4")
    B += P["warmth"] * 100 * np.clip(L / 100, 0, 1) * (1 - screen)
    r = unlab(np.dstack([L.clip(0, 100), A, B])).clip(0, 1)
    r = r * (1 - le) + orig * le  # screens stay ungraded
    return r.astype("f4")


def output_scale(found, scale: int, wanted: float) -> float:
    """Size of the result relative to the source. Enlarging a photo whose faces have few pixels
    only makes them look blurred, so small faces get a modest enlargement."""
    if wanted:
        return min(max(wanted, .25), scale)
    heights = [f.h for f in found if f.h >= 16] or [f.h for f in found]
    if not heights:
        return float(scale)
    return min(float(scale), 1.4 + .6 * float(np.clip((np.median(heights) - 40) / 50, 0, 1)))


def deliver(picture: np.ndarray, le: np.ndarray, scale: int, out: float, grain: float):
    """Resize to the final size, sharpen for that size (small radius, last step), add grain."""
    H, W = picture.shape[:2]
    keep = le[..., 0]
    if out != scale:
        size = (round(W * out / scale), round(H * out / scale))
        picture = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
        keep = cv2.resize(keep, size, interpolation=cv2.INTER_AREA)
    q = lab(picture.clip(0, 1))
    L = q[..., 0]
    d = L - cv2.GaussianBlur(L, (0, 0), .7)
    d = np.sign(d) * np.maximum(np.abs(d) - .25, 0)
    rng = np.random.default_rng(0)
    noise = cv2.GaussianBlur(rng.normal(0, 1, L.shape).astype("f4"), (0, 0), .6) * 2
    mid = np.clip(4 * (L / 100) * (1 - L / 100), 0, 1)
    q[..., 0] = (L + (np.clip(.8 * d, -5, 5) + grain * noise * mid) * (1 - keep)).clip(0, 100)
    r = unlab(q).clip(0, 1)
    return (r * 255 + rng.uniform(-.5, .5, r.shape)).round().clip(0, 255).astype("u1")
