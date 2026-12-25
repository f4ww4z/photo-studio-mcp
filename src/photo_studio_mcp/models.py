"""Model weights and lazy, warm, lock-guarded singletons. torch and friends load on first use."""
import functools
import hashlib
import logging
import os
import tempfile
import threading
import urllib.request
from pathlib import Path

from . import progress

log = logging.getLogger(__name__)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # before torch is imported
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# name -> (url, sha256)
WEIGHTS = {
    "fbcnn_color.pth": (
        "https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth",
        "8b0e4ef23d59cf7ac934a342cb31a17619e4fa4a0b3374a9d78c5174312387e8"),
    "scunet_color_real_psnr.pth": (
        "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth",
        "fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e"),
    "RealESRGAN_x2plus.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb"),
    "4xFaceUpDAT.safetensors": (
        "https://huggingface.co/Phips/4xFaceUpDAT/resolve/main/4xFaceUpDAT.safetensors",
        "1b2b269509ca58b99c282a4158fb05e58dfa87bb3453f00c0ad178c762c04c5a"),
    "swinir_real_psnr.pth": (
        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
        "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_PSNR.pth",
        "1fd8fed99684bd271db55563e4906d36459cf535446820053f7a1081d4781dc5"),
    "yunet.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "sface.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}
SEGMENTER = "facebook/mask2former-swin-large-ade-semantic"
SEGMENTER_REVISION = "aa25c92404a40599614215e76514c79b427c7527"  # pinned commit
SEGMENTER_FILES = ["config.json", "preprocessor_config.json", "model.safetensors"]

# One lock for loading and inference: a single GPU does one job at a time.
LOCK = threading.RLock()

TILE_ABOVE_PIXELS = 2_200_000  # larger inputs are processed in overlapping tiles


def weights_dir() -> Path:
    home = os.environ.get("PHOTO_STUDIO_HOME") or "~/.local/share/photo-editor"
    return Path(home).expanduser() / "weights"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def weight_path(name: str) -> Path:
    """Path of a weight file, downloading (and verifying) it on first use."""
    path = weights_dir() / name
    with LOCK:
        if path.exists():
            return path
        url, digest = WEIGHTS[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        # a private temporary file: another process may be downloading the same weight
        fd, part = tempfile.mkstemp(prefix=name + ".", suffix=".part", dir=path.parent)
        os.close(fd)
        part = Path(part)
        progress.report(f"downloading {name}")
        request = urllib.request.Request(url, headers={"User-Agent": "photo-studio-mcp"})
        try:
            with urllib.request.urlopen(request, timeout=60) as src, open(part, "wb") as dst:
                size = int(src.headers.get("Content-Length") or 0)
                done, step = 0, 10
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
                    done += len(chunk)
                    if size and done * 100 // size >= step:
                        progress.report(f"downloading {name}: {done * 100 // size}% of "
                                        f"{size / 1e6:.0f} MB")
                        step += 10
            got = sha256(part)
            if got != digest:
                raise RuntimeError(f"checksum mismatch for {name}: expected {digest}, got {got}")
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
    return path


def segmenter_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache
    return all(isinstance(try_to_load_from_cache(SEGMENTER, f, revision=SEGMENTER_REVISION), str)
               for f in SEGMENTER_FILES)


def fetch_all() -> None:
    """Download every model (the `setup` command)."""
    for name in WEIGHTS:
        weight_path(name)
    if not segmenter_cached():
        from huggingface_hub import snapshot_download
        progress.report(f"downloading {SEGMENTER}")
        snapshot_download(SEGMENTER, revision=SEGMENTER_REVISION, allow_patterns=SEGMENTER_FILES)


_forced_device = None


def device() -> str:
    """cuda, else mps (Apple Silicon) if it works, else cpu. PHOTO_STUDIO_DEVICE overrides."""
    import torch
    wanted = _forced_device or os.environ.get("PHOTO_STUDIO_DEVICE")
    if wanted:
        return wanted
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        try:
            torch.nn.functional.conv2d(torch.ones(1, 1, 4, 4, device="mps"),
                                       torch.ones(1, 1, 3, 3, device="mps")).cpu()
            return "mps"
        except RuntimeError:
            log.warning("MPS does not work here, using the CPU")
    return "cpu"


_caches = []


def _singleton(fn):
    cached = functools.lru_cache(maxsize=None)(fn)
    _caches.append(cached)

    @functools.wraps(fn)
    def get(*args):
        with LOCK:
            return cached(*args)
    return get


def cpu_fallback(fn):
    """Run fn(); if it fails on MPS, move everything to the CPU and try again."""
    global _forced_device
    try:
        return fn()
    except RuntimeError:
        if device() != "mps":
            raise
        log.warning("failed on MPS, continuing on the CPU", exc_info=True)
        _forced_device = "cpu"
        for cache in _caches:
            cache.cache_clear()
        return fn()


@_singleton
def network(name: str):
    """A spandrel image-to-image model."""
    from spandrel import ModelLoader
    path = weight_path(name)
    progress.report(f"loading {name}")
    return ModelLoader().load_from_file(str(path)).to(device()).eval()


@_singleton
def segmenter():
    """(processor, model) for Mask2Former; uses the local cache without touching the network."""
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    cached = segmenter_cached()
    progress.report(f"{'loading' if cached else 'downloading'} {SEGMENTER}")

    def load(cls):
        try:
            return cls.from_pretrained(SEGMENTER, revision=SEGMENTER_REVISION,
                                       local_files_only=True)
        except OSError:
            return cls.from_pretrained(SEGMENTER, revision=SEGMENTER_REVISION)

    model = load(Mask2FormerForUniversalSegmentation).to(device()).eval()
    return load(AutoImageProcessor), model


@_singleton
def face_detector():
    import cv2
    return cv2.FaceDetectorYN.create(str(weight_path("yunet.onnx")), "", (320, 320), 0.6)


@_singleton
def face_recognizer():
    import cv2
    return cv2.FaceRecognizerSF.create(str(weight_path("sface.onnx")), "")


def to_tensor(rgb):
    """HxWx3 float [0,1] or uint8 -> 1x3xHxW float tensor on the device."""
    import numpy as np
    import torch
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None]
    x = x.float() / 255 if rgb.dtype == np.uint8 else x.float()
    return x.to(device())


def to_image(t):
    return t[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def _starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    return list(range(0, length - tile, tile - overlap)) + [length - tile]


def tiled(fn, image, scale: int, tile: int, overlap: int = 48):
    """Apply fn (HxWx3 -> (sH)x(sW)x3) tile by tile, cross-fading the overlaps."""
    import numpy as np
    h, w = image.shape[:2]
    out = np.zeros((h * scale, w * scale, 3), "f4")
    total = np.zeros((h * scale, w * scale, 1), "f4")

    def ramp(n):
        edge = np.minimum(np.arange(n), np.arange(n)[::-1]) + 1
        return np.minimum(1, edge / (overlap * scale)).astype("f4")

    for y in _starts(h, tile, overlap):
        for x in _starts(w, tile, overlap):
            r = fn(image[y:y + tile, x:x + tile])
            rh, rw = r.shape[:2]
            weight = (ramp(rh)[:, None] * ramp(rw)[None])[..., None]
            out[y * scale:y * scale + rh, x * scale:x * scale + rw] += r * weight
            total[y * scale:y * scale + rh, x * scale:x * scale + rw] += weight
    return out / total


def run(name: str, image, scale: int = 1, tile: int = 768, tile_above: int = TILE_ABOVE_PIXELS):
    """Run a network on an HxWx3 image; tiles large inputs and retries tiled on CUDA OOM."""
    import torch

    def attempt():
        model = network(name)

        def one(a):
            return to_image(model(to_tensor(a)))

        if image.shape[0] * image.shape[1] <= tile_above:
            try:
                return one(image)
            except torch.cuda.OutOfMemoryError:
                log.warning("%s ran out of VRAM, retrying in tiles", name)
                torch.cuda.empty_cache()
                return tiled(one, image, scale, min(tile, 512))
        return tiled(one, image, scale, tile)

    with LOCK, torch.inference_mode():
        return cpu_fallback(attempt)
