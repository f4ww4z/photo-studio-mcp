import numpy as np
import pytest

from photo_studio_mcp import faces


def patch(x, y, size=60, value=1.0):
    yy, xx = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    mask = np.clip((1 - np.hypot(xx, yy)) * 2, 0, 1).astype("f4")
    return faces.Patch((x, y, x + size, y + size), np.full((size, size, 3), value, "f4"), mask)


def by_strength(limit):
    """Stub identity score: drops below threshold when the centre is blended more than limit."""
    return lambda i, region: 0.9 if region[30, 30, 0] <= limit + 1e-6 else 0.2


@pytest.mark.parametrize("limit,expected", [(1.0, .95), (.7, .65), (.4, .35), (.1, None)])
def test_first_weight_that_keeps_identity(limit, expected):
    base = np.zeros((100, 100, 3), "f4")
    out, report = faces.gate(base, [patch(10, 10)], by_strength(limit))
    assert report[0][0] == expected
    assert out[40, 40, 0] == pytest.approx(expected or 0, abs=0.01)
    assert report[0][1] == (0.9 if expected else 0.2)
    assert not base.any()


def test_order_of_weights_tried():
    seen = []

    def score(i, region):
        seen.append(round(float(region.max()), 2))
        return 0.0

    faces.gate(np.zeros((100, 100, 3), "f4"), [patch(10, 10)], score)
    assert seen == [.95, .8, .65, .5, .35]


def test_threshold_is_inclusive():
    _, report = faces.gate(np.zeros((100, 100, 3), "f4"), [patch(10, 10)], lambda i, r: 0.60)
    assert report[0][0] == .95


def test_overlapping_faces_blend_without_seams():
    base = np.zeros((100, 160, 3), "f4")
    out, _ = faces.gate(base, [patch(20, 20), patch(55, 20)], lambda i, r: 1.0)
    row = out[50, :, 0]
    assert np.abs(np.diff(row)).max() < 0.1
    assert row[0] == 0 and row[-1] == 0 and row[50] > 0.9


def test_new_face_may_not_break_an_accepted_neighbour():
    base = np.zeros((100, 160, 3), "f4")
    first, second = patch(20, 20), patch(45, 20, value=0.0)
    alone = faces.merge(base, [(first, .95)], first.rect)

    def score(i, region):
        # face 0 fails as soon as anything from face 1 reaches its crop
        return 0.1 if i == 0 and not np.allclose(region, alone) else 0.9

    out, report = faces.gate(base, [first, second], score)
    assert report[0][0] == .95 and report[1][0] is None
    assert np.allclose(out[20:80, 20:80], alone)


def test_head_mask_is_zero_at_crop_edges(face):
    f = face(200, 200, 60)
    rect = faces.crop_rect(f, 600, 600)
    m = faces.head_mask(f, rect, 2)
    assert m.max() == 1
    assert m[0].max() == m[-1].max() == m[:, 0].max() == m[:, -1].max() == 0


def test_small_faces_are_sharpened_less():
    assert faces.max_weight(16) == faces.SMALL_WEIGHT
    assert faces.max_weight(16) < faces.max_weight(25) < faces.max_weight(40)
    assert faces.max_weight(40) == faces.max_weight(90) == faces.WEIGHTS[0]


def test_gate_respects_the_cap():
    base = np.zeros((40, 40, 3), "f4")
    patch = faces.Patch((0, 0, 40, 40), np.ones((40, 40, 3), "f4"), np.ones((40, 40), "f4"))
    _, report = faces.gate(base, [patch], lambda i, region: 1.0, caps=[.5])
    assert report[0][0] == .5


def test_a_neighbour_is_cut_out_of_the_mask():
    def face(x):
        return faces.Face(x, 40, 30, 36, np.zeros((5, 2)))
    near = [face(40), face(66)]
    rect = (0, 0, 140, 120)
    alone, own = faces.head_mask(near[0], rect, 1), faces.own_mask(0, near, rect, 1)
    cx, cy = (int(v) for v in near[1].centre)
    assert alone[cy, cx - 6] > 0
    assert own[cy - 8:cy + 8, cx - 8:cx + 8].max() < 1e-6
    assert own[58, 50] > .95  # the face itself is still covered
