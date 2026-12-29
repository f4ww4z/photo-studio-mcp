"""Light meant for people must stop at their outline."""
import cv2
import numpy as np
import pytest

from photo_studio_mcp import areas, grade

H, W = 900, 1500


def scene(background=(150, 150, 150), skin=(178, 138, 118), shift=6):
    """A person whose mask is one cell of the network off (it works at about 256 cells across)."""
    truth = np.zeros((H, W), "u1")
    cv2.ellipse(truth, (750, 500), (170, 260), 0, 0, 360, 1, -1)
    picture = np.where(truth[..., None] > 0, skin, background).astype("f4")
    picture += np.random.default_rng(0).normal(0, 2, picture.shape)
    coarse = cv2.GaussianBlur(np.roll(truth, shift, 1).astype("f4"), (0, 0), 4)
    return picture.clip(0, 255).astype("u1"), truth > 0, coarse


def masks_for(person, **others):
    masks = {k: np.zeros(person.shape, "f4") for k in areas.AREAS}
    masks.update(person=person, **others)
    masks["wall"] = 1 - sum(masks[k] for k in masks if k != "wall").clip(0, 1)
    return masks


def test_mask_follows_the_real_outline():
    # skin and wall are about equally bright here, so only their colour tells them apart
    picture, truth, coarse = scene()
    mask = grade.outline(picture.astype("f4") / 255, coarse, 1 / areas.CELLS)
    wrong = lambda m: ((m > .5) != truth).mean()
    assert wrong(mask) < .25 * wrong(coarse)


def test_wall_next_to_people_is_not_brightened():
    picture, truth, coarse = scene(background=(120, 125, 130), skin=(120, 80, 62))
    layers = grade.prepare(picture, picture, picture, masks_for(coarse))
    P = grade.validate_settings({"grain": 0, "person_lift": .3}, "natural", False)
    out = grade.lum(grade.finish(layers, layers.compose(layers.people), P))
    grown = lambda r: cv2.dilate(truth.astype("u1"), np.ones((2 * r + 1,) * 2)) > 0
    rim, wall = grown(14) & ~grown(3), grown(60) & ~grown(40)
    assert abs(np.median(out[rim]) - np.median(out[wall])) < .03
    assert np.percentile(out[rim], 98) - np.median(out[wall]) < .06


def test_board_stays_original_up_to_the_person_in_front():
    _, truth, _ = scene()
    person = truth.astype("f4")
    board = np.zeros((H, W), "f4")
    board[100:700, 300:1200] = 1  # the person reaches below it
    ragged = board * (1 - cv2.dilate(person, np.ones((15, 15))))  # the detector stops short
    full = grade.behind_people(ragged, person)
    assert np.allclose(full, board * (1 - person))
    # someone in front of the lower edge: the wall below the board is not part of it
    board[450:] = 0
    ragged = board * (1 - cv2.dilate(person, np.ones((15, 15))))
    assert not grade.behind_people(ragged, person)[452:].any()
    empty = np.zeros_like(board)
    assert not grade.behind_people(empty, person).any()


@pytest.mark.parametrize("length", [900, 1500, 1501, 3376, 6000])
def test_tiles_cover_everything_and_overlap(length):
    starts = areas.tile_starts(length, 1500)
    assert starts[0] == 0 and starts[-1] == max(0, length - 1500)
    assert all(b - a <= 1125 + 1 for a, b in zip(starts, starts[1:]))


def test_refine_uses_close_ups_only_around_people(monkeypatch):
    rgb = np.zeros((2400, 4000, 3), "u1")
    truth = np.zeros((2400, 4000), "f4")
    truth[1500:2300, 400:800] = 1
    rgb[..., 0] = truth * 255
    seen = []

    def segment(tile):
        seen.append(tile.shape)
        person = (tile[..., 0] > 0).astype("f4")
        return {k: person if k == "person" else (1 - person) * (k == "wall") for k in areas.AREAS}

    monkeypatch.setattr(areas, "segment", segment)
    coarse = cv2.GaussianBlur(cv2.resize(np.roll(truth, 24, 1), (1600, 960)), (0, 0), 5)
    masks = {k: np.zeros((960, 1600), "f2") for k in areas.AREAS}
    masks["person"], masks["wall"] = coarse.astype("f2"), (1 - coarse).astype("f2")
    fine = areas.refine(rgb, masks)
    everything = len(areas.tile_starts(4000, 1500)) * len(areas.tile_starts(2400, 1126))
    assert 0 < len(seen) < everything
    want = cv2.resize(truth, fine["person"].shape[::-1])
    assert ((fine["person"] > .5) != (want > .5)).mean() < .001
    assert np.isfinite(fine["person"]).all()


def test_refine_skips_small_photos_and_empty_rooms(monkeypatch):
    monkeypatch.setattr(areas, "segment", lambda tile: pytest.fail("not needed"))
    masks = {k: np.zeros((90, 160), "f2") for k in areas.AREAS}
    assert areas.refine(np.zeros((3000, 5000, 3), "u1"), masks) is None
    masks["person"][:] = 1
    assert areas.refine(np.zeros((900, 1600, 3), "u1"), masks) is None


def test_person_pictured_on_a_screen_stays_original():
    board, shown, speaker = (np.zeros((H, W), "f4") for _ in range(3))
    board[100:700, 300:1200] = 1
    shown[250:450, 400:550] = 1         # a face on the slide
    speaker[300:, 900:1050] = 1         # someone standing in front of it
    person = shown + speaker
    kept = grade.behind_people(board * (1 - .5 * person), person)
    assert kept[260:440, 410:540].min() >= .5   # not taken out of the screen
    assert kept[310:690, 910:1040].max() == 0
    assert kept[310:690, 880:898].min() == 1


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("shape", [(901, 1503), (1503, 901)])
def test_prepare_with_refined_masks(shape, scale):
    h, w = shape
    source = np.random.default_rng(0).integers(60, 200, (h, w, 3)).astype("u1")
    big = np.repeat(np.repeat(source, scale, 0), scale, 1)
    masks = {k: np.zeros((h // 3, w // 3), "f2") for k in areas.AREAS}
    masks["person"][h // 6:, w // 9:w // 6] = 1
    masks["wall"] = 1 - masks["person"]
    fine = {k: cv2.resize(m.astype("f4"), (w // 2, h // 2)).astype("f2") for k, m in masks.items()}
    layers = grade.prepare(source, big, big, masks, fine)
    total = sum(layers.M.values())
    assert np.isfinite(total).all() and total.max() < 1.01
    P = grade.validate_settings(None, "editorial", False)
    assert np.isfinite(grade.finish(layers, layers.compose(layers.people), P, "editorial")).all()
