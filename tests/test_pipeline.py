import io
import subprocess
import sys

import anyio
import numpy as np
import pytest
from PIL import Image

from photo_studio_mcp import grade, models, pipeline, server


def test_never_overwrites(tmp_path):
    existing = tmp_path / "a_enhanced.jpg"
    existing.write_bytes(b"keep me")
    image = np.zeros((8, 8, 3), "u1")
    second = pipeline.save_new(image, tmp_path, "a_enhanced")
    third = pipeline.save_new(image, tmp_path, "a_enhanced")
    assert [second.name, third.name] == ["a_enhanced-2.jpg", "a_enhanced-3.jpg"]
    assert existing.read_bytes() == b"keep me"


def test_default_output_dir(tmp_path):
    assert pipeline.output_dir(tmp_path / "a.jpg", None) == tmp_path / "enhanced"


def test_exif_orientation(tmp_path):
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (40, 20)).save(tmp_path / "r.jpg", exif=exif)
    assert pipeline.load(str(tmp_path / "r.jpg")).rgb.shape == (40, 20, 3)


def test_settings_defaults_and_override():
    assert grade.validate_settings(None) == grade.DEFAULTS
    assert grade.validate_settings({"burn": .1}, "editorial")["burn"] == .1  # the user wins
    with pytest.raises(ValueError, match="look must be"):
        grade.validate_settings(None, "nope")
    assert grade.validate_settings({"contrast": 0})["contrast"] == 0.0
    assert set(grade.SETTINGS) == set(grade.DEFAULTS)


@pytest.mark.parametrize("bad,message", [
    ({"brightness": 1}, "unknown setting 'brightness'"),
    ({"contrast": 9}, "outside"),
    ({"contrast": "high"}, "must be a number"),
    ({"contrast": float("nan")}, "outside"),
    ({"wb": True}, "must be a number"),
])
def test_settings_validation(bad, message):
    with pytest.raises(ValueError, match=message) as error:
        grade.validate_settings(bad)
    assert "Known settings" in str(error.value)


def test_preview_is_small_jpeg():
    for shape in [(1800, 2400, 3), (2400, 1800, 3)]:
        a = np.zeros(shape, "u1")
        im = Image.open(io.BytesIO(pipeline.preview(a, a)))
        assert im.format == "JPEG" and max(im.size) <= 1400


def test_grade_runs_on_synthetic_picture():
    rng = np.random.default_rng(1)
    source = rng.integers(60, 200, (60, 80, 3)).astype("u1")
    big = np.repeat(np.repeat(source, 2, 0), 2, 1)
    masks = {k: np.zeros((60, 80), "f2") for k in grade.AREAS}
    masks["wall"][:30] = 1
    masks["person"][30:] = 1
    layers = grade.prepare(source, big, big, masks)
    out = grade.finish(layers, layers.compose(layers.people), grade.DEFAULTS)
    assert out.shape == big.shape and np.isfinite(out).all()
    final = grade.deliver(out, layers.le, 2, 1.5, .5)
    assert final.shape == (90, 120, 3) and final.dtype == np.uint8


def test_tiled_processing_matches_whole():
    image = np.random.default_rng(0).random((300, 420, 3)).astype("f4")
    double = lambda a: np.repeat(np.repeat(a, 2, 0), 2, 1)
    assert np.allclose(models.tiled(double, image, 2, 128, 16), double(image), atol=1e-5)


def test_download_is_verified(tmp_path, monkeypatch):
    source = tmp_path / "w.bin"
    source.write_bytes(b"weights")
    monkeypatch.setenv("PHOTO_STUDIO_HOME", str(tmp_path / "home"))
    good = models.sha256(source)
    monkeypatch.setitem(models.WEIGHTS, "w.bin", (source.as_uri(), "0" * 64))
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        models.weight_path("w.bin")
    assert not list((tmp_path / "home" / "weights").iterdir())
    monkeypatch.setitem(models.WEIGHTS, "w.bin", (source.as_uri(), good))
    assert models.weight_path("w.bin").read_bytes() == b"weights"


def test_server_surface():
    async def names():
        return (await server.mcp.list_tools(),
                {str(r.uri) for r in await server.mcp.list_resources()},
                {p.name for p in await server.mcp.list_prompts()})

    tools, resources, prompts = anyio.run(names)
    assert {t.name for t in tools} == {"photo_guide", "analyze_photo", "enhance_photo",
                                       "crop_photo", "edit_photo", "edit_photos",
                                       "compare_looks"}
    assert all("ctx" not in t.inputSchema.get("properties", {}) for t in tools)
    assert resources == {"photo-studio://guide"}
    assert prompts == {"edit_photos_professionally"}
    assert "Crop rules" in server.guide_text()


def test_server_import_stays_light():
    code = ("import sys, photo_studio_mcp.cli, photo_studio_mcp.server; "
            "print([m for m in ('torch', 'transformers', 'cv2', 'numpy') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_batch_continues_after_failure(monkeypatch):
    def fake(path, *args, **kwargs):
        if path == "bad":
            raise ValueError("boom")
        return {"source": path}, b"jpeg"

    monkeypatch.setattr(pipeline, "edit", fake)
    result = anyio.run(server.edit_photos, ["ok", "bad", "ok2"])
    assert result[0]["done"] == 2 and result[0]["failed"] == 1 and len(result) == 3


def test_progress_reaches_the_client(monkeypatch):
    from photo_studio_mcp import progress

    class Context:
        seen = []

        async def report_progress(self, n, total, message):
            self.seen.append((n, message))

    def fake(path):
        progress.report("halfway")
        return {"path": path}

    monkeypatch.setattr(pipeline, "analyze", fake)
    assert anyio.run(server.analyze_photo, "x", Context()) == {"path": "x"}
    assert [m for _, m in Context.seen][-1] == "halfway"
    assert [n for n, _ in Context.seen] == sorted(n for n, _ in Context.seen)
