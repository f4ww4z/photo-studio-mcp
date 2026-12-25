"""Opt-in: PHOTO_STUDIO_TEST_PHOTOS=/some/dir pytest -m gpu"""
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("ai", [False, True])
def test_edit_real_photos(tmp_path, ai):
    from PIL import Image

    from photo_studio_mcp import pipeline

    folder = os.environ.get("PHOTO_STUDIO_TEST_PHOTOS")
    if not folder:
        pytest.skip("set PHOTO_STUDIO_TEST_PHOTOS to a folder of photos")
    photos = sorted(p for p in Path(folder).iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    assert photos
    for photo in photos:
        before = photo.stat().st_mtime_ns
        summary, jpeg = pipeline.edit(str(photo), str(tmp_path), do_crop=True, ai=ai)
        assert jpeg[:2] == b"\xff\xd8"
        assert Image.open(summary["enhanced"]).size >= (1, 1)
        x0, y0, x1, y1 = summary["crop"]["box"]
        assert x1 > x0 and y1 > y0
        for face in summary["faces"]:
            assert face["weight"] is None or face["similarity"] >= 0.6
        assert photo.stat().st_mtime_ns == before
