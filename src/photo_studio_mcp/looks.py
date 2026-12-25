"""Automatic dodge & burn and three-way colour grading (CPU).

Order follows the usual professional workflow: correct first (white balance, exposure), then shape
the light locally, then grade colour, then sharpen. Grading never replaces correction.
"""
import cv2
import numpy as np

# Wheels are (Lab hue angle in degrees, strength in Lab units) for shadows, midtones, highlights.
# "settings" are defaults a look changes; anything the user passes wins.
LOOKS = {
    "natural": dict(
        about="true-to-life colour with gentle light shaping",
        wheels=((250, 1.5), (60, .5), (80, 1.5)), fade=0, settings={}),
    "clean": dict(
        about="bright and airy, for announcements and reports",
        wheels=((250, 1), (60, .5), (85, .5)), fade=0,
        settings=dict(wall_target=.82, burn=.2, contrast=.3, vignette=.04)),
    "editorial": dict(
        about="magazine style: calm background, cool shadows, warm highlights",
        wheels=((235, 6), (62, 1.5), (76, 6)), fade=1.5,
        settings=dict(wall_target=.77, burn=.6, dodge=.4, contrast=.45, vignette=.12,
                      chair_sat=.55, floor_sat=.5)),
    "warm": dict(
        about="friendly golden film look",
        wheels=((200, 2), (68, 4), (78, 10)), fade=3,
        settings=dict(wall_target=.79, burn=.45, dodge=.4, contrast=.42, chair_sat=.55,
                      floor_sat=.6)),
    "cinematic": dict(
        about="teal shadows, amber highlights, deep background",
        wheels=((218, 11), (62, 2), (72, 10)), fade=2.5,
        settings=dict(wall_target=.69, burn=.9, dodge=.5, contrast=.55, vignette=.22,
                      chair_sat=.45, floor_sat=.5)),
}
SKIN_HUE = 54.0       # Lab hue skin is nudged towards; lightness differences are left alone
FACE_FLOOR = .115     # linear luminance under which a face counts as lost in shadow


def smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def attention(faces, scale: int, person: np.ndarray) -> np.ndarray:
    """Soft 0..1 map of where the viewer should look: faces with their upper body, then people."""
    H, W = person.shape
    f = 8  # it is very smooth, so an eighth of the size is plenty
    small = cv2.resize(person, (max(1, W // f), max(1, H // f)), interpolation=cv2.INTER_AREA)
    h, w = small.shape
    yy, xx = np.mgrid[0:h, 0:w].astype("f4") * f / scale
    rest = np.ones((h, w), "f4")
    for face in faces:
        cx, cy = face.centre
        rx, ry = 2.0 * face.h, 2.6 * face.h
        rest *= 1 - .85 * np.exp(-.5 * (((xx - cx) / rx) ** 2
                                        + ((yy - cy - .8 * face.h) / ry) ** 2))
    near = cv2.GaussianBlur(small, (0, 0), max(1.0, .025 * max(h, w)))
    return cv2.resize(np.maximum(1 - rest, .75 * near), (W, H), interpolation=cv2.INTER_CUBIC) \
        .clip(0, 1)


def dodge_and_burn(Y, M, faces, scale: int, skin, screen, P) -> np.ndarray:
    """Exposure change in stops. Y is the linear luminance after global correction."""
    person = M["person"]
    look_here = attention(faces, scale, person)
    lights = smooth(Y, .08, .6)  # luminosity mask: burn bright surfaces, leave shadows open
    surface = np.clip(M["wall"] + 1.15 * M["ceiling"] + .8 * M["floor"] + .8 * M["curtain"]
                      + .95 * M["table"] + .5 * (M["chair"] + M["sofa"]), 0, 1.15)
    # small things on a wall (clock, socket, lamp stand) inherit the burn around them; otherwise
    # they would keep a bright halo
    f = 8
    H, W = Y.shape
    size = (max(1, W // f), max(1, H // f))
    free = cv2.resize((1 - person) * (1 - screen), size, interpolation=cv2.INTER_AREA)
    surf = cv2.resize(surface * (1 - person) * (1 - screen), size, interpolation=cv2.INTER_AREA)
    sigma = .02 * max(size)
    surface = cv2.resize(cv2.GaussianBlur(surf, (0, 0), sigma)
                         / (cv2.GaussianBlur(free, (0, 0), sigma) + 1e-2), (W, H),
                         interpolation=cv2.INTER_CUBIC).clip(0, 1.15)
    ev = -P["burn"] * (1 - look_here) * surface * (.35 + .65 * lights) * (1 - person)
    # dodge the people the eye should find, mostly in their midtones
    mids = smooth(Y, .01, .08) * (1 - smooth(Y, .35, .8))
    ev += P["dodge"] * look_here * person * mids
    # rescue faces lost in shadow. Only the shadow is lifted: complexions are not evened out
    for face in faces:
        x0, y0 = int(max(0, face.x * scale)), int(max(0, face.y * scale))
        x1, y1 = int((face.x + face.w) * scale), int((face.y + face.h) * scale)
        s = skin[y0:y1, x0:x1] > .4
        if s.sum() < 30:
            continue
        lift = np.clip(np.log2(FACE_FLOOR / np.median(Y[y0:y1, x0:x1][s])), 0, 1) * P["face_rescue"]
        if lift < .02:
            continue
        r = int(2.4 * face.h * scale)
        cx, cy = (int(v * scale) for v in face.centre)
        a, b = max(0, cx - r), max(0, cy - r)
        c, d = min(Y.shape[1], cx + r), min(Y.shape[0], cy + r)
        yy, xx = np.mgrid[b:d, a:c].astype("f4")
        g = np.exp(-.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (.75 * face.h * scale) ** 2)
        ev[b:d, a:c] += lift * g * person[b:d, a:c]
    return ev * (1 - screen)


def colour_grade(L, A, B, skin, person, screen, look: str, strength: float):
    """Shadow / midtone / highlight wheels with skin protected. Changes A, B in place, returns L."""
    spec = LOOKS[look]
    shadows, highlights = 1 - smooth(L, 12, 58), smooth(L, 48, 92)
    mids = np.clip(1 - shadows - highlights, 0, 1)
    keep = strength * (1 - screen)
    for (hue, amount), zone, guard in zip(spec["wheels"], (shadows, mids, highlights), (.8, .5, .7)):
        w = amount * zone * keep * (1 - guard * skin) * (1 - .6 * person)  # hair stays black
        A += w * np.cos(np.radians(hue))
        B += w * np.sin(np.radians(hue))
    return L + spec["fade"] * strength * (1 - smooth(L, 0, 35)) * (1 - screen)


def even_skin(A, B, skin, amount: float):
    """Pull skin hue part of the way to a natural line and calm oversaturated patches."""
    if not amount:
        return
    hue, C = np.arctan2(B, A), np.hypot(A, B)
    turn = np.clip(np.radians(SKIN_HUE) - hue, -np.radians(14), np.radians(14)) * amount * skin
    C = C - np.clip(C - 34, 0, None) * .5 * skin * amount
    A[:], B[:] = C * np.cos(hue + turn), C * np.sin(hue + turn)
