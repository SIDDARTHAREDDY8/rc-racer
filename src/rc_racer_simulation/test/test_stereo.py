# SPDX-FileCopyrightText: 2025 Anthony Tracy
# SPDX-License-Identifier: MIT

"""Unit tests for rc_racer_simulation.stereo (feature 3.4)."""

import os
import sys

import pytest
from sensor_msgs.msg import CameraInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rc_racer_simulation.stereo import stereo_camera_info  # noqa: E402

FX = 320.0  # 640 px, 90 deg


def gazebo_info(p_set=True):
    """A CameraInfo as Gazebo publishes it for one camera."""
    info = CameraInfo()
    info.width, info.height = 640, 480
    info.k = [FX, 0.0, 320.0, 0.0, FX, 240.0, 0.0, 0.0, 1.0]
    if p_set:
        info.p = [FX, 0.0, 320.0, 0.0, 0.0, FX, 240.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    return info


def test_right_camera_carries_the_baseline():
    out = stereo_camera_info(gazebo_info(), 'right', 0.12)
    assert out.p[3] == pytest.approx(-FX * 0.12)
    # stereo_image_proc reads the baseline back as -Tx / fx
    assert -out.p[3] / out.p[0] == pytest.approx(0.12)


def test_left_camera_has_no_offset():
    assert stereo_camera_info(gazebo_info(), 'left', 0.12).p[3] == 0.0


def test_unset_projection_is_built_from_the_intrinsics():
    out = stereo_camera_info(gazebo_info(p_set=False), 'right', 0.12)
    assert list(out.p) == pytest.approx(
        [FX, 0.0, 320.0, -FX * 0.12, 0.0, FX, 240.0, 0.0, 0.0, 0.0, 1.0, 0.0])


def test_ideal_rectification_and_distortion():
    out = stereo_camera_info(gazebo_info(), 'left', 0.12)
    assert list(out.r) == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    assert out.distortion_model == 'plumb_bob'
    assert list(out.d) == [0.0] * 5


def test_input_is_not_modified():
    info = gazebo_info()
    stereo_camera_info(info, 'right', 0.12)
    assert info.p[3] == 0.0


@pytest.mark.parametrize('side, baseline', [('centre', 0.12), ('right', 0.0), ('right', -0.1)])
def test_rejects_bad_arguments(side, baseline):
    with pytest.raises(ValueError):
        stereo_camera_info(gazebo_info(), side, baseline)
