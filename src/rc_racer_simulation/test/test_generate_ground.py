# SPDX-FileCopyrightText: 2025 Anthony Tracy
# SPDX-License-Identifier: MIT

"""Unit tests for scripts/generate_ground.py (feature 3.4)."""

import cv2
import numpy as np
import pytest

from generate_ground import TILE_SIZE, ground_mesh_obj, ground_texture

# The cone detector's orange band (object_detection spec §3.4 defaults)
CONE_HUE_MAX, CONE_SATURATION_MIN, CONE_VALUE_MIN = 22, 120, 80


@pytest.fixture(scope='module')
def texture():
    return ground_texture()


def _corners(grey, scale):
    small = cv2.resize(grey, (grey.shape[1] // scale, grey.shape[0] // scale),
                       interpolation=cv2.INTER_AREA)
    found = cv2.goodFeaturesToTrack(small, 5000, 0.01, 5)
    return 0 if found is None else len(found)


def test_same_texture_on_every_build(texture):
    assert np.array_equal(texture, ground_texture())


def test_texture_is_square_rgb(texture):
    assert texture.shape == (1024, 1024, 3)
    assert texture.dtype == np.uint8


@pytest.mark.parametrize('scale, minimum', [(1, 1000), (4, 300), (16, 40)])
def test_corners_to_track_near_and_far(texture, scale, minimum):
    # 2 mm per pixel as stored; 8 mm and 32 mm per pixel are roughly the
    # ground seen 1-2 m and 5-10 m away. A plain plane has none.
    grey = cv2.cvtColor(texture, cv2.COLOR_RGB2GRAY)
    assert _corners(grey, scale) >= minimum
    assert _corners(np.full_like(grey, 200), scale) == 0


def test_no_pixel_looks_like_a_cone(texture):
    hsv = cv2.cvtColor(texture, cv2.COLOR_RGB2HSV)
    orange = ((hsv[..., 0] <= CONE_HUE_MAX) & (hsv[..., 1] >= CONE_SATURATION_MIN)
              & (hsv[..., 2] >= CONE_VALUE_MIN))
    assert int(orange.sum()) == 0


def test_texture_tiles_without_a_seam(texture):
    # The jump across the wrap is like the jump between neighbouring pixels.
    t = texture.astype(float)
    inner = np.abs(np.diff(t, axis=1)).mean()
    seam = np.abs(t[:, 0] - t[:, -1]).mean()
    assert seam < 3.0 * inner


def test_mesh_repeats_the_texture_every_tile():
    obj = ground_mesh_obj(size=100.0, tile=TILE_SIZE)
    uvs = [tuple(map(float, line.split()[1:])) for line in obj.splitlines() if line.startswith('vt ')]
    assert max(u for u, _ in uvs) == pytest.approx(100.0 / TILE_SIZE)
    verts = [tuple(map(float, line.split()[1:])) for line in obj.splitlines() if line.startswith('v ')]
    assert {v[2] for v in verts} == {0.0}
    assert max(v[0] for v in verts) == pytest.approx(50.0)
