import numpy as np
import pytest

from photo_studio_mcp.faces import Face


def make_face(x, y, h):
    w = 0.8 * h
    points = np.array([[.3, .4], [.7, .4], [.5, .6], [.35, .8], [.65, .8]]) * (w, h) + (x, y)
    return Face(x, y, w, h, points, 0.9)


@pytest.fixture
def face():
    return make_face
