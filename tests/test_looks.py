import numpy as np
import pytest

from photo_studio_mcp import areas, crop, grade, looks


def scene(face):
    H, W = 240, 320
    M = {k: np.zeros((H, W), "f4") for k in areas.AREAS}
    M["person"][80:230, 130:190] = 1
    M["wall"] = 1 - M["person"]
    return np.full((H, W), .5, "f4"), M, [face(140, 90, 40)]


def test_background_is_burned_and_people_are_not(face):
    Y, M, found = scene(face)
    zero = np.zeros_like(Y)
    P = grade.validate_settings(None, "editorial")
    ev = looks.dodge_and_burn(Y, M, found, 1, zero, zero, P)
    assert ev[20, 10] < -.3 < ev[100, 160]       # far wall goes down, the face does not
    assert ev[20, 10] < ev[100, 115] <= 0        # less near the person
    assert np.abs(np.diff(ev[20])).max() < .05   # soft, no visible mask edge


def test_screens_are_left_alone(face):
    Y, M, found = scene(face)
    screen = np.zeros_like(Y)
    screen[10:60, 10:90] = 1
    P = grade.validate_settings(None, "cinematic")
    ev = looks.dodge_and_burn(Y, M, found, 1, np.zeros_like(Y), screen, P)
    assert np.all(ev[10:60, 10:90] == 0)


@pytest.mark.parametrize("look", looks.LOOKS)
def test_skin_is_protected_from_the_grade(look):
    L = np.tile(np.linspace(5, 95, 50, dtype="f4"), (2, 1))
    A, B = np.zeros_like(L), np.zeros_like(L)
    skin = np.stack([np.zeros(50), np.ones(50)]).astype("f4")
    zero = np.zeros_like(L)
    looks.colour_grade(L, A, B, skin, zero, zero, look, 1.0)
    shift = np.hypot(A, B)
    assert shift[1].sum() < .6 * shift[0].sum()
    grade.validate_settings(looks.LOOKS[look]["settings"], look)  # every look is within range


def test_small_faces_limit_the_enlargement(face):
    assert grade.output_scale([face(0, 0, 25)], 2, 0) == pytest.approx(1.4)
    assert grade.output_scale([face(0, 0, 120)], 2, 0) == 2
    assert grade.output_scale([face(0, 0, 10)], 2, 0) == pytest.approx(1.4)
    assert grade.output_scale([], 2, 0) == 2
    assert grade.output_scale([face(0, 0, 25)], 1, 0) == 1      # big sources
    assert grade.output_scale([], 1, 2) == 1
    assert grade.output_scale([], 2, 1e-4) == .25
    assert grade.output_scale([face(0, 0, 25)], 2, 1.8) == 1.8


@pytest.mark.parametrize("framed", [True, False])
def test_wall_mislabelled_as_screen(framed):
    source = np.full((240, 320, 3), 170, "u1")
    if framed:
        source[60:180, 100:220] = 20       # bezel
        source[66:174, 106:214] = 170      # a blank white slide, same tone as the wall
    masks = {k: np.zeros((240, 320), "f4") for k in areas.AREAS}
    masks["screen"][60:180, 100:220] = 1
    masks["wall"] = 1 - masks["screen"]
    leaked = grade.leaked_wall(source, masks)
    assert leaked.any() != framed
    if not framed:
        assert leaked[60:180, 100:220].all()


@pytest.mark.parametrize("scale,out", [(1, 1.0), (2, 1.5)])
def test_big_photo_with_smaller_masks_keeps_screen_pixels(scale, out):
    source = np.random.default_rng(0).integers(60, 200, (240, 320, 3)).astype("u1")
    big = np.repeat(np.repeat(source, scale, 0), scale, 1)
    masks = {k: np.zeros((120, 160), "f2") for k in areas.AREAS}
    masks["screen"][30:90, 40:120] = 1
    masks["wall"] = 1 - masks["screen"]
    layers = grade.prepare(source, big, big, masks)
    P = grade.validate_settings(None, "cinematic")
    graded = grade.finish(layers, layers.compose(layers.people), P, "cinematic")
    s = (slice(80 * scale, 160 * scale), slice(100 * scale, 220 * scale))
    assert np.allclose(graded[s], layers.orig[s], atol=.01)
    final = grade.deliver(graded, layers.le, scale, out, .5)
    assert final.shape[:2] == (240 * out, 320 * out)
    if out == scale:
        assert np.abs(final[s].astype(int) - source[s]).max() <= 3


def test_crop_box_follows_a_fractional_scale():
    image = np.zeros((360, 480, 3), "u1")
    plan = crop.Crop(box=(20, 10, 220, 160), angle=0.0, aspect="4:3", full_frame=False)
    assert crop.apply(image, plan, 1.5).shape == (225, 300, 3)
