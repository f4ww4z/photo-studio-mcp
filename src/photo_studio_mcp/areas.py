"""Semantic areas of a picture (Mask2Former, ADE20k classes) as soft masks."""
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
            q = torch.nn.functional.interpolate(q, (mh, mw), mode="bilinear")
            prob = prob + (q.flip(-1) if flip else q)
        prob = prob / prob.sum(1, keepdim=True).clamp_min(1e-6)
        return {a: prob[0, [ids[k] for k in ks]].sum(0).cpu().numpy().astype("f2")
                for a, ks in AREAS.items()}

    with models.LOCK, torch.inference_mode():
        return models.cpu_fallback(attempt)


def coverage(masks: dict, minimum: float = 0.002) -> dict[str, float]:
    """Fraction of the picture per area, leaving out negligible ones."""
    c = {a: float((masks[a] > 0.5).mean()) for a in AREAS}
    return {a: round(v, 3) for a, v in sorted(c.items(), key=lambda i: -i[1]) if v > minimum}
