"""Semantic areas of a picture (Mask2Former, ADE20k classes) as soft masks."""
import numpy as np

from . import models

AREAS = dict(
    wall=["wall", "door", "column"], ceiling=["ceiling"], floor=["floor", "rug"],
    person=["person", "apparel"],
    screen=["television receiver", "screen", "crt screen", "monitor", "computer", "poster",
            "signboard", "bulletin board", "painting", "trade name"],
    chair=["chair", "swivel chair", "seat", "armchair", "stool"],
    table=["table", "desk", "coffee table", "counter"], curtain=["curtain", "blind"],
    light=["light", "lamp", "chandelier", "sconce"], plant=["plant", "flower", "tree", "palm"],
    sky=["sky"], sofa=["sofa", "cushion", "pillow"], books=["bookcase", "shelf", "book"],
    food=["food", "plate", "tray"])

MAX_MASK_SIDE = 1600  # masks of larger pictures are computed at this size to bound VRAM


def segment(rgb) -> dict:
    """Soft class probability per area (float16, 0..1), flip-averaged."""
    import torch
    from PIL import Image
    h, w = rgb.shape[:2]
    f = min(1.0, MAX_MASK_SIDE / max(h, w))
    mh, mw = round(h * f), round(w * f)
    im = Image.fromarray(rgb)

    def attempt():
        processor, model = models.segmenter()
        ids = {v.strip(): k for k, v in model.config.id2label.items()}
        prob = 0
        for flip in (0, 1):
            # a larger size than the default so small people are found
            t = processor(
                images=im.transpose(Image.FLIP_LEFT_RIGHT) if flip else im, return_tensors="pt",
                size={"height": 768, "width": 1024} if w > h else {"height": 1024, "width": 768},
            ).to(models.device())
            o = model(**t)
            q = torch.einsum("bqc,bqhw->bchw", o.class_queries_logits.softmax(-1)[..., :-1],
                             o.masks_queries_logits.sigmoid())
            # sum the 150 classes into areas (last one: everything) before enlarging. Both steps
            # are linear, so the order does not matter, but this needs a tenth of the memory
            q = torch.stack([q[:, [ids[k] for k in ks]].sum(1) for ks in AREAS.values()]
                            + [q.sum(1)], 1)
            q = torch.nn.functional.interpolate(q, (mh, mw), mode="bilinear")
            prob = prob + (q.flip(-1) if flip else q)
        prob = prob[0, :-1] / prob[0, -1].clamp_min(1e-6)
        return {a: prob[i].cpu().numpy().astype("f2") for i, a in enumerate(AREAS)}

    with models.LOCK, torch.inference_mode():
        return models.cpu_fallback(attempt)


CELLS = 256              # the network answers on a grid about this many cells across
TILE = (1500, 1126)      # width, height of a close-up, in source pixels
FINE_SIDE = 3000         # refined masks are kept at this size at most, to bound memory
REFINE_FROM = 2000       # smaller photos gain nothing from close-ups


def tile_starts(length: int, tile: int) -> list[int]:
    """Evenly spaced starts of tiles that cover `length` and overlap by at least a quarter."""
    if length <= tile:
        return [0]
    n = int(np.ceil((length - tile) / (.75 * tile))) + 1
    return [round(i * (length - tile) / (n - 1)) for i in range(n)]


def refine(rgb, masks: dict) -> dict | None:
    """Finer masks around the outlines of people, or None if the photo is small or shows nobody.

    The network sees a big photo at about 1024 px, so one mask cell covers some 20 source pixels:
    light meant for people then spills onto the wall and misses noses, ears and hands. Here the
    outlines are segmented again in close-ups. Everything away from them keeps the full-frame
    answer, because a close-up has too little context to name large surfaces."""
    import cv2
    H, W = rgb.shape[:2]
    if max(H, W) < REFINE_FROM:
        return None
    f = min(1.0, FINE_SIDE / max(H, W))
    h, w = round(H * f), round(W * f)
    fine = {a: cv2.resize(m.astype("f4"), (w, h)) for a, m in masks.items()}
    person = fine["person"]
    if not (person > .5).any():
        return None
    reach = max(3, round(.02 * max(h, w))) | 1
    near = cv2.dilate(((person > .02) & (person < .98)).astype("u1"), np.ones((reach, reach)))
    tw, th = min(TILE[0], W), min(TILE[1], H)
    total = {a: np.zeros((h, w), "f4") for a in masks}
    weight = np.zeros((h, w), "f4")
    for y in tile_starts(H, th):
        for x in tile_starts(W, tw):
            x0, y0, x1, y1 = (round(v * f) for v in (x, y, x + tw, y + th))
            s = np.s_[y0:y1, x0:x1]
            if not near[s].any():
                continue
            part = segment(rgb[y:y + th, x:x + tw])
            # tiles fade out towards their edges, where the network lacks context
            ramp = [np.minimum(np.arange(n) + 1, np.arange(n)[::-1] + 1) / (n / 4)
                    for n in (y1 - y0, x1 - x0)]
            soft = np.outer(*(r.clip(0, 1) for r in ramp)).astype("f4")
            for a in total:
                total[a][s] += soft * cv2.resize(part[a].astype("f4"), (x1 - x0, y1 - y0),
                                                 interpolation=cv2.INTER_AREA)
            weight[s] += soft
    band = cv2.GaussianBlur(near.astype("f4"), (0, 0), reach / 5) * (weight > 0)
    return {a: (fine[a] * (1 - band) + total[a] / np.maximum(weight, 1e-6) * band).astype("f2")
            for a in masks}


def coverage(masks: dict, minimum: float = 0.002) -> dict[str, float]:
    """Fraction of the picture per area, leaving out negligible ones."""
    c = {a: float((masks[a] > 0.5).mean()) for a in AREAS}
    return {a: round(v, 3) for a, v in sorted(c.items(), key=lambda i: -i[1]) if v > minimum}
