"""Fuse PointPillars and YOLO detections.

Needs preprocessing_bringup, pointpillars_ros and yolo_ros running. Play the bag and open RViz2
separately.
  ros2 launch late_fusion late_fusion.launch.py
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('late_fusion')
    camera_share = get_package_share_directory('camera_preprocessing')

    args = [
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(share, 'config', 'late_fusion.yaml')),
        DeclareLaunchArgument('calibration_file', default_value=os.path.join(
            camera_share, 'config', 'camera_front_center_autoware_camera_calibration.yaml')),
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description="use /clock, e.g. from 'ros2 bag play --clock'"),
    ]

    node = Node(
        package='late_fusion', executable='late_fusion_node', name='late_fusion', output='screen',
        parameters=[LaunchConfiguration('params_file'),
                    {'calibration_file': LaunchConfiguration('calibration_file'),
                     'use_sim_time': LaunchConfiguration('use_sim_time')}],
    )
    return LaunchDescription(args + [node])
