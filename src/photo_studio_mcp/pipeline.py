"""The photo flows: analyse, enhance, crop, edit. Files are only ever created, never replaced."""
import hashlib
import io
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import areas, crop, faces, grade, looks, models
from .progress import report as progress

SKIP_UPSCALE_FROM = 2400   # long side (px) from which no x2 upscale is done
MAX_PIXELS = 24_000_000    # bigger sources are reduced to this first
CACHE_SIZE = 4             # photos whose model results are kept for retuning


@dataclass
class Photo:
    path: Path
    rgb: np.ndarray
    icc: bytes | None
    masks: dict | None = None
    fine: dict | None = None    # masks refined around people; None if not needed
    refined: bool = False
    faces: list | None = None
    clean: np.ndarray | None = None
    up: np.ndarray | None = None
    lz: np.ndarray | None = None
    scale: int = 1
    ai: bool = False      # which kind of clean/up/lz is stored
    patches: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


_cache: "OrderedDict[str, Photo]" = OrderedDict()


def load(path: str) -> Photo:
    """Open a photo upright (EXIF orientation applied) as RGB."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise ValueError(f"no such file: {p}")
    data = p.read_bytes()
    key = hashlib.sha256(data).hexdigest() + str(p)
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    im = Image.open(io.BytesIO(data))
    icc = im.info.get("icc_profile") if im.mode == "RGB" else None
    im = ImageOps.exif_transpose(im).convert("RGB")
    notes = []
    if im.width * im.height > MAX_PIXELS:
        f = (MAX_PIXELS / (im.width * im.height)) ** .5
        notes.append(f"source reduced from {im.width}x{im.height} to fit memory")
        im = im.resize((int(im.width * f), int(im.height * f)), Image.LANCZOS)
    photo = Photo(p, np.array(im), icc, notes=notes)
    _cache[key] = photo
    while len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)
    return photo


def understand(photo: Photo) -> Photo:
    """Areas and faces, from the original pixels."""
    if photo.masks is None:
        progress(f"{photo.path.name}: finding areas")
        photo.masks = areas.segment(photo.rgb)
    if photo.faces is None:
        progress(f"{photo.path.name}: finding faces")
        photo.faces = faces.detect(photo.rgb)
    return photo


def restore(photo: Photo, ai: bool = False) -> Photo:
    """Clean the picture up: with AI models (de-JPEG, denoise, upscale), or with classic noise
    reduction only, so that no network touches a pixel."""
    understand(photo)
    if not photo.refined:
        progress(f"{photo.path.name}: tracing people")
        photo.fine, photo.refined = areas.refine(photo.rgb, photo.masks), True
    if photo.up is not None and photo.ai == ai:
        return photo
    photo.up, photo.ai = None, ai
    photo.patches.clear()
    if not ai:
        progress(f"{photo.path.name}: reducing noise")
        h, w = photo.rgb.shape[:2]
        # little on brightness, more on colour speckle
        photo.clean = cv2.fastNlMeansDenoisingColored(photo.rgb, None, 3, 8, 5, 15)
        photo.scale = 1 if max(h, w) >= SKIP_UPSCALE_FROM else 2  # working size, not output size
        photo.lz = photo.clean if photo.scale == 1 else cv2.resize(
            photo.clean, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
        photo.up = photo.lz
        return photo
    x = photo.rgb.astype("f4") / 255
    progress(f"{photo.path.name}: removing JPEG artefacts and noise")
    clean = models.run("fbcnn_color.pth", x).clip(0, 1)
    denoised = models.run("scunet_color_real_psnr.pth", clean).clip(0, 1)
    base = .5 * clean + .5 * denoised
    h, w = x.shape[:2]

    def u8(a):
        return (a.clip(0, 1) * 255).round().astype("u1")

    if max(h, w) >= SKIP_UPSCALE_FROM:
        photo.scale = 1
        photo.lz = u8(base)
        up = photo.lz
    else:
        photo.scale = 2
        progress(f"{photo.path.name}: upscaling")
        up = u8(models.run("RealESRGAN_x2plus.pth", base, scale=2))
        photo.lz = u8(cv2.resize(base, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4))
    photo.clean = u8(clean)
    photo.up = up  # last, so a failure leaves the stage to be redone
    return photo


def output_dir(source: Path, out: str | None) -> Path:
    d = Path(out).expanduser().resolve() if out else source.parent / "enhanced"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_new(data: bytes, directory: Path, stem: str) -> Path:
    """Write a JPEG to a name that does not exist yet (stem.jpg, stem-2.jpg, ...)."""
    n = 1
    while True:
        path = directory / (f"{stem}.jpg" if n == 1 else f"{stem}-{n}.jpg")
        try:
            handle = open(path, "xb")  # exclusive: can never replace an existing file
        except FileExistsError:
            n += 1
            continue
        try:
            with handle:
                handle.write(data)
        except BaseException:
            path.unlink(missing_ok=True)  # our own half-written file
            raise
        return path


def save_new(rgb: np.ndarray, directory: Path, stem: str, icc: bytes | None = None) -> Path:
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, "JPEG", quality=95, icc_profile=icc)
    return write_new(out.getvalue(), directory, stem)


def preview(before: np.ndarray, after: np.ndarray, limit: int = 1400) -> bytes:
    """JPEG with before and after next to each other, at most `limit` px on either side."""
    stack = before.shape[1] / before.shape[0] > 1.15 and after.shape[1] / after.shape[0] > 1.15
    size = after.shape[1] if stack else after.shape[0]

    def fit(a):
        f = size / (a.shape[1] if stack else a.shape[0])
        return cv2.resize(a, None, fx=f, fy=f,
                          interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)

    a, b = fit(before), fit(after)
    gap = max(4, size // 150)
    bar = np.full((gap, size, 3) if stack else (size, gap, 3), 255, "u1")
    both = np.concatenate([a, bar, b], axis=0 if stack else 1)
    f = min(1.0, limit / max(both.shape[:2]))
    both = cv2.resize(both, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    out = io.BytesIO()
    Image.fromarray(both).save(out, "JPEG", quality=85)
    return out.getvalue()


def measure(rgb: np.ndarray, masks: dict) -> dict:
    """Cast and exposure numbers from the original."""
    f = min(1.0, 1000 / max(rgb.shape[:2]))
    small = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype("f4") / 255
    size = (small.shape[1], small.shape[0])
    q = grade.lab(small)
    L, A, B = q[..., 0], q[..., 1], q[..., 2]
    neutral = cv2.resize((masks["wall"] + masks["ceiling"]).astype("f4"), size) > .8
    ref = neutral & (L > np.percentile(L, 45)) & (np.hypot(A, B) < 20)
    out = {
        "median_lightness": round(float(np.median(L))),
        "shadow_fraction": round(float((L < 15).mean()), 3),
        "clipped_fraction": round(float((small.min(-1) > 252 / 255).mean()), 3),
        "neutral_surface_fraction": round(float(neutral.mean()), 3),
        "cast_a": None, "cast_b": None, "wall_brightness": None,
        "detail": round(float(cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) * 255,
                                            cv2.CV_32F).var())),
    }
    if ref.mean() > .02:
        out["cast_a"] = round(float(np.median(A[ref])), 1)
        out["cast_b"] = round(float(np.median(B[ref])), 1)
        out["wall_brightness"] = round(float(np.median(small[ref] @ (.2126, .7152, .0722))), 2)
    return out


def recommend(stats: dict) -> tuple[dict, list[str]]:
    settings, warnings = {}, []
    if stats["neutral_surface_fraction"] < .02:
        warnings.append("hardly any wall or ceiling: white balance and wall-based exposure "
                        "will not be applied")
    if stats["median_lightness"] > 65:
        settings.update(person_lift=.05, skin_lift=.03, max_gain=1.2)
    elif stats["median_lightness"] < 30:
        settings.update(person_lift=.15, max_gain=2.2)
        warnings.append("very dark source: lifting it will show noise")
    if stats["clipped_fraction"] > .02:
        settings["contrast"] = .25
        warnings.append("blown highlights in the source cannot be recovered")
    if stats["cast_a"] is not None and np.hypot(stats["cast_a"], stats["cast_b"]) > 10:
        settings["wb"] = 1.0
        warnings.append("strong colour cast; check skin tones after correction")
    if stats["detail"] < 40:
        warnings.append("the source looks soft or blurred; blur cannot be undone")
    return settings, warnings


def analyze(path: str) -> dict:
    photo = understand(load(path))
    h, w = photo.rgb.shape[:2]
    stats = measure(photo.rgb, photo.masks)
    settings, warnings = recommend(stats)
    small = sum(f.h < 40 for f in photo.faces)
    if small:
        warnings.append(f"{small} face(s) are under 40 px high and hold little detail and "
                        "will not stand up to zooming in")
    if max(h, w) < 1600:
        warnings.append("low-resolution source (often re-compressed by messaging apps); "
                        "ask for the original file if there is one")
    return {
        "path": str(photo.path), "size": [w, h], "areas": areas.coverage(photo.masks),
        "faces": [{"box": [round(v) for v in (f.x, f.y, f.w, f.h)], "height_px": round(f.h),
                   "score": round(f.score, 2)} for f in photo.faces],
        "measurements": stats, "recommended_settings": settings,
        "warnings": photo.notes + warnings,
    }


def _enhance(photo: Photo, sharpen_faces: bool, settings: dict, look: str, ai: bool):
    """Returns (picture, its scale relative to the source, face report, timing)."""
    t = time.perf_counter()
    restore(photo, ai)
    timing = {"cleanup_s": round(time.perf_counter() - t, 2)}
    t = time.perf_counter()
    progress(f"{photo.path.name}: blending")
    layers = grade.prepare(photo.rgb, photo.up, photo.lz, photo.masks, photo.fine)
    people, report = layers.people, []
    if ai and sharpen_faces and photo.faces:
        progress(f"{photo.path.name}: sharpening {len(photo.faces)} face(s)")
        people, report = faces.sharpen(layers, photo.rgb, photo.clean, photo.faces, photo.scale,
                                       photo.patches)
    timing["faces_s"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    progress(f"{photo.path.name}: grading")
    out = grade.output_scale(photo.faces, photo.scale, settings["output_scale"])
    graded = grade.finish(layers, layers.compose(people), settings, look, photo.faces, photo.scale)
    result = grade.deliver(graded, layers.le, photo.scale, out, settings["grain"])
    timing["grade_s"] = round(time.perf_counter() - t, 2)
    return result, out, report, timing


def _crop_info(plan: crop.Crop) -> dict:
    return {"box": list(plan.box), "angle": plan.angle, "aspect": plan.aspect,
            "full_frame": plan.full_frame, "reasons": plan.reasons}


def enhance(path: str, out: str | None = None, sharpen_faces: bool = True,
            settings: dict | None = None, look: str = "editorial", ai: bool = False):
    """Returns (summary, preview JPEG)."""
    P = grade.validate_settings(settings, look, ai)
    start = time.perf_counter()
    photo = load(path)
    result, _, report, timing = _enhance(photo, sharpen_faces, P, look, ai)
    directory = output_dir(photo.path, out)
    saved = save_new(result, directory, photo.path.stem + "_enhanced", photo.icc)
    jpeg = preview(photo.rgb, result)
    shown = write_new(jpeg, directory, photo.path.stem + "_preview")
    timing["total_s"] = round(time.perf_counter() - start, 2)
    summary = {"source": str(photo.path), "enhanced": str(saved), "preview": str(shown),
               "size": [result.shape[1], result.shape[0]], "faces": report,
               "look": look, "ai": ai, "settings_changed": settings or {}, "timing": timing,
               "warnings": photo.notes}
    return summary, jpeg


def compare_looks(path: str, out: str | None = None, settings: dict | None = None,
                  ai: bool = False):
    """One labelled sheet with the original and every look, to choose from."""
    start = time.perf_counter()
    for look in looks.LOOKS:
        grade.validate_settings(settings, look, ai)
    photo = restore(load(path), ai)
    layers = grade.prepare(photo.rgb, photo.up, photo.lz, photo.masks, photo.fine)
    people = layers.people
    if ai:
        people, _ = faces.sharpen(layers, photo.rgb, photo.clean, photo.faces, photo.scale,
                                  photo.patches)
    picture = layers.compose(people)
    h, w = photo.rgb.shape[:2]
    size = (round(w * 640 / max(h, w)), round(h * 640 / max(h, w)))
    tiles = []
    for look in (None, *looks.LOOKS):
        if look:
            progress(f"{photo.path.name}: {look}")
            graded = grade.finish(layers, picture, grade.validate_settings(settings, look, ai),
                                  look, photo.faces, photo.scale)
            tile = (cv2.resize(graded, size, interpolation=cv2.INTER_AREA) * 255).round()
            tile = tile.clip(0, 255).astype("u1")
        else:
            tile = cv2.resize(photo.rgb, size, interpolation=cv2.INTER_AREA)
        label = np.full((34, size[0], 3), 255, "u1")
        cv2.putText(label, look or "original", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 2)
        tiles.append(np.vstack([label, tile]))
    sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    data = io.BytesIO()
    Image.fromarray(sheet).save(data, "JPEG", quality=88)
    saved = write_new(data.getvalue(), output_dir(photo.path, out), photo.path.stem + "_looks")
    return {"source": str(photo.path), "preview": str(saved),
            "looks": {k: v["about"] for k, v in looks.LOOKS.items()},
            "timing": {"total_s": round(time.perf_counter() - start, 2)}}, data.getvalue()


def crop_only(path: str, aspect: str = "auto", straighten: bool = True, out: str | None = None):
    start = time.perf_counter()
    photo = understand(load(path))
    plan = crop.plan(photo.rgb, photo.faces, photo.masks, aspect, straighten)
    result = crop.apply(photo.rgb, plan)
    directory = output_dir(photo.path, out)
    saved = save_new(result, directory, photo.path.stem + "_cropped", photo.icc)
    jpeg = preview(photo.rgb, result)
    shown = write_new(jpeg, directory, photo.path.stem + "_preview")
    summary = {"source": str(photo.path), "cropped": str(saved), "preview": str(shown),
               "size": [result.shape[1], result.shape[0]], "crop": _crop_info(plan),
               "timing": {"total_s": round(time.perf_counter() - start, 2)},
               "warnings": photo.notes}
    return summary, jpeg


def edit(path: str, out: str | None = None, aspect: str = "auto", settings: dict | None = None,
         do_crop: bool = False, straighten: bool = True, preview_limit: int = 1400,
         look: str = "editorial", ai: bool = False):
    """Analyse the original and enhance it; crop when asked, or when an aspect is named."""
    P = grade.validate_settings(settings, look, ai)
    if aspect != "auto" and aspect not in crop.ASPECTS:
        raise ValueError(f"aspect must be one of auto, {', '.join(crop.ASPECTS)}; got {aspect!r}")
    do_crop = do_crop or aspect != "auto"
    start = time.perf_counter()
    photo = understand(load(path))
    analysis_s = round(time.perf_counter() - start, 2)
    t = time.perf_counter()
    plan = crop.plan(photo.rgb, photo.faces, photo.masks, aspect, straighten) if do_crop else None
    crop_s = round(time.perf_counter() - t, 2)
    result, out_scale, report, timing = _enhance(photo, True, P, look, ai)
    directory = output_dir(photo.path, out)
    saved = save_new(result, directory, photo.path.stem + "_enhanced", photo.icc)
    summary = {"source": str(photo.path), "enhanced": str(saved), "faces": report,
               "look": look, "ai": ai, "settings_changed": settings or {},
               "warnings": photo.notes}
    final = result
    if plan:
        final = crop.apply(result, plan, out_scale)
        summary["cropped"] = str(save_new(final, directory, photo.path.stem + "_cropped",
                                          photo.icc))
        summary["crop"] = _crop_info(plan)
    jpeg = preview(photo.rgb, final, preview_limit)
    summary["preview"] = str(write_new(jpeg, directory, photo.path.stem + "_preview"))
    timing.update(analysis_s=analysis_s, crop_s=crop_s,
                  total_s=round(time.perf_counter() - start, 2))
    summary.update(size=[final.shape[1], final.shape[0]], timing=timing)
    return summary, jpeg
