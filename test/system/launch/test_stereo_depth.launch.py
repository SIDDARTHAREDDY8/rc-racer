# SPDX-FileCopyrightText: 2025 Anthony Tracy
# SPDX-License-Identifier: MIT

"""
System Test: Stereo depth from the simulated pair (feature 3.4).

Runs stereo_image_proc's disparity node on the simulated stereo pair in the
practice course, with the car standing at the start, and checks that the
depth it measures for the ground matches the geometry: for each pixel, where
its ray meets the ground (z = 0 in base_footprint), using the camera's mount
from TF. This proves end to end what the unit and smoke tests check in
parts: the images are a real left/right pair, the calibration carries the
right baseline, and the textured ground gives a matcher something to match.

Measures, over the pixels where the ground is 0.5-6 m away:
  - the share with a valid disparity (density);
  - the median and 90th-percentile relative depth error.
The depth image is saved to the results.

Characteristics:
  - SLOW: ~1 minute (Gazebo startup)

CI/CD: Nightly
"""

import math
import os
import time
import unittest

import launch
import launch_testing
import launch_testing.actions
import launch_testing.asserts
import launch_testing.markers
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from stereo_msgs.msg import DisparityImage
from tf2_ros import Buffer, TransformListener

SIM_SHARE = get_package_share_directory('rc_racer_simulation')
STEREO = yaml.safe_load(open(os.path.join(SIM_SHARE, 'config', 'stereo_camera.yaml')))

DISPARITY_TIMEOUT_S = 120.0
FRAMES = 10                  # disparity images to average over
SETTLE_FRAMES = 20           # skipped first: the car settles onto the ground
DEPTH_RANGE_M = (0.5, 6.0)   # ground graded where it is this far away
MIN_VALID_FRACTION = 0.5     # of those pixels with a valid disparity
MAX_MEDIAN_ERROR = 0.05      # relative depth error
MAX_P90_ERROR = 0.15
RESULTS_DIR = os.path.join('test_results', 'rc_racer_system_tests')


@launch_testing.markers.keep_alive
def generate_test_description():
    """Launch the practice course headless and a disparity node on the pair."""
    simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(SIM_SHARE, 'launch', 'simulation.launch.py')),
        launch_arguments={'headless': 'true', 'world': 'practice_course.world'}.items(),
    )
    # The sim's images are ideal (no distortion, parallel cameras), so the
    # raw images are already rectified.
    disparity = Node(
        package='stereo_image_proc',
        executable='disparity_node',
        name='disparity_node',
        remappings=[
            ('left/image_rect', '/stereo/left/image_raw'),
            ('left/camera_info', '/stereo/left/camera_info'),
            ('right/image_rect', '/stereo/right/image_raw'),
            ('right/camera_info', '/stereo/right/camera_info'),
            ('disparity', '/stereo/disparity'),
        ],
        parameters=[{
            'use_sim_time': True,
            'stereo_algorithm': 1,      # semi-global matching
            'disparity_range': 128,     # px: down to ~0.3 m at f 320 px, B 0.12 m
            'approximate_sync': False,  # the pair is synced: exact stamps
        }],
        output='screen',
    )
    return launch.LaunchDescription([
        simulation,
        disparity,
        launch_testing.actions.ReadyToTest(),
    ])


def _rotation(q):
    """Rotation matrix of a geometry_msgs Quaternion."""
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def expected_ground_depth(transform, fx, fy, cx, cy, width, height):
    """Optical-frame depth of the ground for every pixel (NaN above the horizon)."""
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, dtype=float)], axis=-1)
    rot = _rotation(transform.rotation)
    t = transform.translation
    down = rays @ rot[2]           # z of each ray in base_footprint
    with np.errstate(divide='ignore', invalid='ignore'):
        scale = np.where(down < -1e-6, -t.z / down, np.nan)
    return scale  # the ray's optical z is 1, so the scale is the depth


class TestStereoDepth(unittest.TestCase):
    """The disparity from the simulated pair gives the ground's true depth."""

    def test_ground_depth_matches_geometry(self):
        """Valid disparity on most of the ground, within a few percent of its true depth."""
        rclpy.init()
        node = rclpy.create_node('test_stereo_depth')
        frames = []
        sub = node.create_subscription(
            DisparityImage, '/stereo/disparity', frames.append, qos_profile_sensor_data)
        tf_buffer = Buffer()
        TransformListener(tf_buffer, node)
        try:
            end = time.monotonic() + DISPARITY_TIMEOUT_S
            while len(frames) < SETTLE_FRAMES + FRAMES and time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.1)
            self.assertGreaterEqual(
                len(frames), SETTLE_FRAMES + FRAMES,
                f'only {len(frames)} disparity images within {DISPARITY_TIMEOUT_S:.0f}s')
            end = time.monotonic() + 10.0
            while (not tf_buffer.can_transform(
                    'base_footprint', 'stereo_left_optical_link', Time())
                   and time.monotonic() < end):
                rclpy.spin_once(node, timeout_sec=0.1)
            transform = tf_buffer.lookup_transform(
                'base_footprint', 'stereo_left_optical_link', Time()).transform
        finally:
            node.destroy_subscription(sub)
            node.destroy_node()
            rclpy.shutdown()

        first = frames[-1]
        width, height = first.image.width, first.image.height
        # The disparity image's focal length; the left camera is ideal, cx, cy central
        f = first.f
        expected = expected_ground_depth(transform, f, f, (width - 1) / 2.0,
                                         (height - 1) / 2.0, width, height)
        graded = (expected >= DEPTH_RANGE_M[0]) & (expected <= DEPTH_RANGE_M[1])
        self.assertGreater(int(graded.sum()), 10000, 'too little ground in view to grade')

        depths = []
        for msg in frames[-FRAMES:]:
            d = np.frombuffer(bytes(msg.image.data), np.float32).reshape(height, width)
            valid = np.isfinite(d) & (d > max(msg.min_disparity, 0.0) + 0.5)
            depth = np.full(d.shape, np.nan)
            depth[valid] = msg.f * msg.t / d[valid]
            depths.append(depth)
        depth = np.nanmedian(np.stack(depths), axis=0)

        measured = graded & np.isfinite(depth)
        valid_fraction = measured.sum() / graded.sum()
        error = np.abs(depth[measured] - expected[measured]) / expected[measured]
        median, p90 = float(np.median(error)), float(np.percentile(error, 90))
        print(f'  baseline from disparity image   {first.t:.4f} m, f {first.f:.1f} px')
        print(f'  ground pixels graded            {int(graded.sum())}')
        print(f'  with valid disparity            {valid_fraction:.1%}')
        print(f'  depth error, median             {median:.1%}')
        print(f'  depth error, 90th percentile    {p90:.1%}')

        try:
            import cv2
            os.makedirs(RESULTS_DIR, exist_ok=True)
            vis = np.nan_to_num(np.clip(depth / DEPTH_RANGE_M[1], 0, 1), nan=0.0)
            cv2.imwrite(os.path.join(RESULTS_DIR, 'stereo_depth.png'),
                        cv2.applyColorMap((255 * (1 - vis)).astype(np.uint8), cv2.COLORMAP_JET))
        except ImportError:
            pass

        self.assertTrue(math.isclose(first.t, STEREO['baseline'], rel_tol=1e-3),
                        f'baseline {first.t} m in the disparity image, '
                        f'configured {STEREO["baseline"]}')
        self.assertGreaterEqual(valid_fraction, MIN_VALID_FRACTION)
        self.assertLessEqual(median, MAX_MEDIAN_ERROR)
        self.assertLessEqual(p90, MAX_P90_ERROR)


@launch_testing.post_shutdown_test()
class TestCleanShutdown(unittest.TestCase):
    """Verify every process exits cleanly."""

    def test_exit_codes(self, proc_info):
        """All processes exit with code 0 on SIGINT."""
        launch_testing.asserts.assertExitCodes(proc_info)
