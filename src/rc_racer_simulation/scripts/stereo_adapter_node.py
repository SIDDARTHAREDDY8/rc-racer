#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025 Anthony Tracy
# SPDX-License-Identifier: MIT

"""
Simulated stereo camera driver (feature 3.4): the stereo pair's stand-in.

Gazebo renders both cameras at the same sim time, so the pair is
hardware-synced with a global shutter. This node publishes their
calibration as a stereo pair (rc_racer_simulation.stereo): it relays each
camera's CameraInfo from /sim/gazebo/stereo/<side>/camera_info to
/stereo/<side>/camera_info with the baseline in the right camera's
projection. The images are bridged straight to /stereo/<side>/image_raw.
"""

import rclpy
import yaml
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo

from rc_racer_simulation.stereo import SIDES, stereo_camera_info


class StereoAdapterNode(Node):
    """Publishes the simulated pair's calibration as a stereo pair."""

    def __init__(self):
        super().__init__('stereo_adapter')
        config_file = self.declare_parameter('stereo_config', '').value
        if not config_file:
            raise ValueError('stereo_config (path to stereo_camera.yaml) is required')
        with open(config_file) as f:
            self._baseline = float(yaml.safe_load(f)['baseline'])
        self._pubs = {}
        for side in SIDES:
            self._pubs[side] = self.create_publisher(
                CameraInfo, f'/stereo/{side}/camera_info', qos_profile_sensor_data)
            self.create_subscription(
                CameraInfo, f'/sim/gazebo/stereo/{side}/camera_info',
                lambda msg, side=side: self._on_info(msg, side), qos_profile_sensor_data)

    def _on_info(self, msg, side):
        self._pubs[side].publish(stereo_camera_info(msg, side, self._baseline))


def main():
    """Run the stereo adapter node."""
    rclpy.init()
    node = StereoAdapterNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # A message take that races the shutdown raises here (#17).
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
