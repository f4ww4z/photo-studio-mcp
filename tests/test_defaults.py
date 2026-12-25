"""By default no AI model changes the picture and nothing is cropped."""
import inspect

import numpy as np
import pytest
from PIL import Image

from photo_studio_mcp import areas, cli, grade, models, pipeline, server


@pytest.fixture
def photo(tmp_path, monkeypatch, face):
    def blocked(name, *args, **kwargs):
        raise AssertionError(f"AI image model used: {name}")

    masks = {k: np.zeros((120, 160), "f2") for k in areas.AREAS}
    masks["wall"][:60] = 1
    masks["person"][60:] = 1
    monkeypatch.setattr(models, "run", blocked)
    monkeypatch.setattr(pipeline.areas, "segment", lambda rgb: masks)
    monkeypatch.setattr(pipeline.faces, "detect", lambda rgb: [face(60, 40, 30)])
    pipeline._cache.clear()
    path = tmp_path / "a.png"
    Image.fromarray(np.random.default_rng(0).integers(60, 200, (120, 160, 3)).astype("u1")).save(path)
    yield path
    pipeline._cache.clear()


def test_edit_default(photo, tmp_path):
    summary, _ = pipeline.edit(str(photo), str(tmp_path / "out"))
    assert "cropped" not in summary and "crop" not in summary and summary["ai"] is False
    assert summary["size"] == [160, 120]
    assert Image.open(summary["enhanced"]).size == (160, 120)


def test_other_tools_default(photo, tmp_path):
    assert pipeline.enhance(str(photo), str(tmp_path / "out"))[0]["size"] == [160, 120]
    pipeline.compare_looks(str(photo), str(tmp_path / "out"))


def test_named_aspect_crops(photo, tmp_path):
    summary, _ = pipeline.edit(str(photo), str(tmp_path / "out"), aspect="1:1")
    assert summary["size"][0] == summary["size"][1] and "cropped" in summary


def test_ai_is_used_when_asked_even_after_a_default_run(photo, tmp_path):
    pipeline.edit(str(photo), str(tmp_path / "out"))
    with pytest.raises(AssertionError, match="AI image model used"):
        pipeline.edit(str(photo), str(tmp_path / "out"), ai=True)
    pipeline.edit(str(photo), str(tmp_path / "out"))  # and back


def test_defaults_agree_everywhere():
    for tool in (server.edit_photo, server.edit_photos):
        assert inspect.signature(tool).parameters["crop"].default is False
    for tool in (server.edit_photo, server.edit_photos, server.enhance_photo, server.compare_looks):
        assert inspect.signature(tool).parameters["ai"].default is False
    args = cli.parser().parse_args(["edit", "a.jpg"])
    assert args.ai is False and args.crop is False


def test_settings_win_over_the_no_ai_values():
    assert grade.validate_settings(None, "editorial", ai=False)["output_scale"] == 1
    assert grade.validate_settings({"sharpen": .4}, "editorial", ai=False)["sharpen"] == .4
