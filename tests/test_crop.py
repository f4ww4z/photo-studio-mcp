import time

import cv2
import numpy as np
import pytest

from photo_studio_mcp import crop

W, H = 1200, 900


def scene(face_boxes, face, screen=None, lettering=True):
    rgb = np.full((H, W, 3), 120, "u1")
    masks = {k: np.zeros((H, W), "f4") for k in ("person", "ceiling", "floor", "screen")}
    masks["ceiling"][:250] = 1
    found = []
    for x, y, h in face_boxes:
        found.append(face(x, y, h))
        masks["person"][y:min(H, y + 4 * h), max(0, x - h // 4): x + h] = 1
        masks["ceiling"][masks["person"] > 0] = 0
    if screen:
        x0, y0, x1, y1 = screen
        masks["screen"][y0:y1, x0:x1] = 1
        rgb[y0:y1, x0:x1] = 230
        if lettering:
            for y in range(y0 + 20, y1 - 20, 40):  # lines of "text"
                rgb[y:y + 16, x0 + 20:x1 - 20] = 40
    return rgb, found, masks


def assert_hard_constraints(result, found, screen=None):
    x0, y0, x1, y1 = result.box
    assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
    assert (x1 - x0) * (y1 - y0) >= 0.45 * W * H * 0.98
    for f in found:
        m = 0.5 * f.h
        assert x0 <= max(0, f.x - m) + 4 and y0 <= max(0, f.y - m) + 4
        assert x1 >= min(W, f.x + f.w + m) - 4 and y1 >= min(H, f.y + f.h + m) - 4
    if screen:
        a, b, c, d = screen
        assert x0 <= a + 12 and y0 <= b + 12 and x1 >= c - 12 and y1 >= d - 12


LAYOUTS = [
    [(150, 500, 90)],
    [(900, 420, 120), (300, 600, 50)],
    [(200, 450, 70), (500, 450, 70), (800, 450, 70)],
    [(10, 300, 80), (1100, 700, 80)],
]


@pytest.mark.parametrize("boxes", LAYOUTS)
@pytest.mark.parametrize("aspect", ["auto", "original", "1:1", "4:5", "3:2", "16:9", "9:16"])
def test_constraints(face, boxes, aspect):
    rgb, found, masks = scene(boxes, face)
    result = crop.plan(rgb, found, masks, aspect, straighten=False)
    assert_hard_constraints(result, found)
    assert result.reasons
    x0, y0, x1, y1 = result.box
    if result.aspect != "original":
        a, b = map(int, result.aspect.split(":"))
        assert (x1 - x0) / (y1 - y0) == pytest.approx(a / b, rel=0.02)


def test_screen_is_kept_and_cut_screen_not_cut_further(face):
    screen = (0, 150, 420, 420)  # already cut by the left frame edge
    rgb, found, masks = scene([(800, 450, 100)], face, screen)
    for aspect in ("auto", "4:5", "1:1"):
        assert_hard_constraints(crop.plan(rgb, found, masks, aspect, False), found, screen)


def test_impossible_aspect_returns_full_frame(face):
    rgb, found, masks = scene([(30, 400, 80), (1100, 400, 80)], face)
    result = crop.plan(rgb, found, masks, "1:1", False)
    assert result.full_frame and result.box == (0, 0, W, H)
    assert "full frame" in " ".join(result.reasons)


def test_crops_empty_ceiling_and_is_deterministic(face):
    rgb, found, masks = scene([(500, 650, 100)], face)
    a = crop.plan(rgb, found, masks, "auto", False)
    assert a == crop.plan(rgb, found, masks, "auto", False)
    assert not a.full_frame and a.box[1] > 100


def test_nothing_to_improve_keeps_full_frame():
    rgb = np.full((H, W, 3), 120, "u1")
    result = crop.plan(rgb, [], {}, "auto", False)
    assert result.full_frame
    assert "no crop is clearly better than the full frame" in result.reasons


def test_search_is_fast(face):
    rgb, found, masks = scene(LAYOUTS[2], face)
    start = time.perf_counter()
    crop.plan(rgb, found, masks, "auto", True)
    assert time.perf_counter() - start < 2


def test_unknown_aspect():
    with pytest.raises(ValueError, match="aspect must be"):
        crop.plan(np.zeros((90, 90, 3), "u1"), [], {}, "7:3")


def test_tiny_detection_off_any_person_is_ignored(face):
    rgb, found, masks = scene([(500, 650, 100)], face)
    with_fan = crop.plan(rgb, found + [face(700, 20, 9)], masks, "auto", False)
    assert with_fan.box == crop.plan(rgb, found, masks, "auto", False).box
    assert "ignored 1 tiny" in with_fan.reasons[0]


def test_equal_sized_faces_are_a_group_whatever_their_pose(face):
    a, b = face(100, 400, 90), face(900, 400, 90)
    b.landmarks[2, 0] += 40  # turned head
    rgb = np.full((H, W, 3), 120, "u1")
    assert crop._Scene(rgb, [a, b], {}, 0).group
    assert not crop._Scene(rgb, [face(100, 400, 120), b], {}, 0).group


def test_auto_is_reluctant_to_flip_orientation(face, monkeypatch):
    rgb = np.full((1200, 900, 3), 120, "u1")
    masks = {"ceiling": np.zeros((1200, 900), "f4")}
    masks["ceiling"][:500] = 1
    found = [face(400, 700, 90)]
    assert crop.plan(rgb, found, masks, "auto", False).aspect in ("original", "4:5", "1:1")
    monkeypatch.setattr(crop, "FLIP_COST", -1.0)
    assert crop.plan(rgb, found, masks, "auto", False).aspect in ("3:2", "16:9")


def grid(angle):
    """Door-frame like lines, rotated counter-clockwise by `angle`."""
    g = np.full((1400, 1800), 200, "u1")
    for x in range(100, 1800, 220):
        cv2.line(g, (x, 0), (x, 1399), 40, 5)
    for y in range(120, 1400, 260):
        cv2.line(g, (0, y), (1799, y), 40, 5)
    return crop.rotate(g, angle, cv2.INTER_LINEAR)[200:1100, 300:1500]


@pytest.mark.parametrize("angle", [-3.0, -1.0, 1.5, 3.0])
def test_straighten_estimates_roll(angle):
    assert crop.estimate_roll(grid(angle)) == pytest.approx(-angle, abs=0.25)


@pytest.mark.parametrize("angle", [0.0, 0.1, 7.0])
def test_straighten_ignores_level_and_implausible(angle):
    assert crop.estimate_roll(grid(angle)) == 0


def test_straighten_removes_blank_corners(face):
    rgb = cv2.cvtColor(cv2.resize(grid(2.0), (W, H)), cv2.COLOR_GRAY2RGB)
    result = crop.plan(rgb, [face(560, 400, 90)], {}, "original", True)
    assert result.angle == pytest.approx(-2.0, abs=0.3)
    cut = crop.apply(np.full((H, W, 3), 255, "u1"), result)
    assert cut.min() > 200  # no black wedge left


def test_blank_whiteboard_is_not_protected_as_a_screen(face):
    board = (0, 150, 420, 420)
    for lettering, notes in ((True, 1), (False, 0)):
        rgb, found, masks = scene([(800, 450, 100)], face, board, lettering)
        reasons = crop.plan(rgb, found, masks, "auto", False).reasons
        assert sum("lit screen" in r for r in reasons) == notes
