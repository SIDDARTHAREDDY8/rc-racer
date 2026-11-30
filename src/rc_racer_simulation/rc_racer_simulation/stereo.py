# SPDX-FileCopyrightText: 2025 Anthony Tracy
# SPDX-License-Identifier: MIT

"""
Stereo camera calibration for the simulated pair (feature 3.4).

Gazebo publishes each camera's CameraInfo on its own, as if it were a
mono camera, so the right camera's projection matrix lacks the baseline
term that stereo matchers (stereo_image_proc) read the baseline from:
P[3] = Tx = -fx * baseline for the right camera, 0 for the left
(sensor_msgs/CameraInfo). The images are ideal (no distortion) and the
two optical frames are parallel, so the rectification is the identity.
"""

import copy

SIDES = ('left', 'right')


def stereo_camera_info(info, side, baseline):
    """Return a copy of `info` calibrated as `side` of a stereo pair."""
    if side not in SIDES:
        raise ValueError(f'side must be left or right, not {side!r}')
    if not baseline > 0.0:
        raise ValueError(f'baseline must be > 0, not {baseline!r}')
    out = copy.deepcopy(info)
    fx = out.k[0]
    p = list(out.p)
    if not any(p):
        # Gazebo left P unset: build it from K, as for an ideal camera.
        p = [out.k[0], 0.0, out.k[2], 0.0, 0.0, out.k[4], out.k[5], 0.0, 0.0, 0.0, 1.0, 0.0]
    p[3] = -fx * baseline if side == 'right' else 0.0
    out.p = p
    out.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    if not out.distortion_model:
        out.distortion_model = 'plumb_bob'
    if len(out.d) == 0:
        out.d = [0.0] * 5
    return out
