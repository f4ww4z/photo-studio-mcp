"""Area-aware grading (CPU). The constants were tuned by eye; change them with care."""
from dataclasses import dataclass

import cv2
import numpy as np

from .areas import AREAS

DEFAULTS = dict(wall_target=.77, max_gain=1.9, person_lift=.16, skin_lift=.10, ceiling=-.06,
                floor=-.08, wb=.9, chair_sat=.80, floor_sat=.82, vibrance=.14, clarity=.28,
                sharpen=.55, contrast=.38, vignette=.10, warmth=.010)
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
    "warmth": (-.05, .05, "warm (+) or cool (-) highlights"),
}


def validate_settings(settings: dict | None) -> dict:
    """Defaults updated with the given settings; ValueError explains anything unusable."""
    merged = dict(DEFAULTS)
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
    people: np.ndarray    # picture used for people (mostly original pixels)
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


def prepare(source: np.ndarray, up: np.ndarray, lz: np.ndarray, masks: dict) -> Layers:
    """source: uint8 RGB at source size; up, lz: uint8 RGB at output size."""
    up, lz = up.astype("f4") / 255, lz.astype("f4") / 255
    H, W = up.shape[:2]
    g = lum(lz)
    orig = cv2.resize(source.astype("f4") / 255, (W, H), interpolation=cv2.INTER_LANCZOS4).clip(0, 1)
    M = {k: guided(g, cv2.resize(masks[k].astype("f4"), (W, H)), 8, 1e-4).clip(0, 1) for k in AREAS}
    # tighten the people mask so their exposure lift does not glow onto the wall behind
    t = ((M["person"] - .35) / .5).clip(0, 1)
    M["person"] = t * t * (3 - 2 * t)
    lettering = cv2.dilate((cv2.resize(masks["screen"].astype("f4"), (W, H)) > .3).astype("u1"),
                           np.ones((13, 13))).astype("f4")
    # blank boards carry no lettering: drop low-detail regions so they are graded like the wall
    n, lbl = cv2.connectedComponents((lettering > 0).astype("u1"))
    for i in range(1, n):
        inner = g[cv2.erode((lbl == i).astype("u1"), np.ones((41, 41))) > 0]
        if (inner.size and inner.std() < .06) or (lbl == i).mean() < 5e-4:
            lettering[lbl == i] = 0
            M["screen"][lbl == i] = 0
    lettering = cv2.GaussianBlur(lettering, (0, 0), 3)
    person = M["person"]
    # Faithfulness: people keep mostly original pixels, screens/lettering keep ONLY original
    # pixels, objects get AI detail
    ppl = np.maximum(cv2.GaussianBlur(person, (0, 0), 4), person)[..., None]
    return Layers(orig=orig, lz=lz, obj=lz * .2 + up * .8, people=orig * .6 + lz * .4,
                  ppl=ppl, le=lettering[..., None], M=M)


def finish(layers: Layers, pic: np.ndarray, settings: dict) -> np.ndarray:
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
                       / np.median(lum(x)[wr if wr.sum() > 5000 else ref]), 1, P["max_gain"])
    # exposure in stops, per area
    ev = np.log2(gain) * (1 - .85 * screen) + P["person_lift"] * 2 * person \
        + P["skin_lift"] * 2 * skin + P["ceiling"] * 2 * M["ceiling"] + P["floor"] * 2 * M["floor"]
    # edge-aware shadow fill, weighted to people
    Y = lum(x) * gain
    base = np.exp(guided(np.log(Y + 1e-3), np.log(Y + 1e-3), 40, .15))
    ev += np.clip(np.log2(.16 / (base + .02)), 0, 1.6) * (.12 + .28 * person) * (1 - screen)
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
    s *= 1 + blue * (np.maximum(M["chair"], .5 * M["table"]) * (P["chair_sat"] - 1)
                     + M["floor"] * (P["floor_sat"] - 1)) + .12 * (M["plant"] + M["food"])
    A *= s
    B *= s
    B += skin * 1.5
    # contrast curve, then clarity: fabrics/books yes, skin and plain walls no
    t = L / 100
    L = 100 * (t + P["contrast"] * t * (1 - t) * (2 * t - 1) * 2 * (1 - .5 * skin))
    b1 = guided(L / 100, L / 100, 24, .01) * 100
    flat = np.clip(M["wall"] + M["ceiling"], 0, 1)
    cl = P["clarity"] * (1 - .8 * skin) * (1 - .8 * flat) * (1 - lettering)
    L = L + (L - b1) * cl
    f = L - cv2.GaussianBlur(L, (0, 0), 1.4)
    f = np.sign(f) * np.maximum(np.abs(f) - .4, 0)
    L = L + np.clip(f * P["sharpen"] * (1 - .55 * skin) * (1 - .7 * flat)
                    * (1 - .6 * lettering), -6, 6)
    # gentle vignette that skips people, then warm highlights
    yy, xx = np.mgrid[-1:1:H * 1j, -1:1:W * 1j]
    L = L * (1 - P["vignette"] * np.clip((xx ** 2 + yy ** 2) / 2, 0, 1) ** 1.5
             * (1 - .8 * person)).astype("f4")
    B += P["warmth"] * 100 * np.clip(L / 100, 0, 1) * (1 - screen)
    r = unlab(np.dstack([L.clip(0, 100), A, B])).clip(0, 1)
    r = r * (1 - le) + orig * le  # screens stay ungraded
    return (r * 255 + np.random.default_rng(0).uniform(-.5, .5, r.shape)) \
        .round().clip(0, 255).astype("u1")
