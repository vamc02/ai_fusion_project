"""Camera preprocessing + YOLO11m detection.

Outputs /processed/camera and /yolo/detections. Play the bag separately.
  ros2 launch camera_perception camera_perception.launch.py
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('camera_perception')
    params = LaunchConfiguration('params_file')
    use_sim_time = LaunchConfiguration('use_sim_time')

    args = [
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(share, 'config', 'camera_perception.yaml')),
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description="use /clock, e.g. from 'ros2 bag play --clock'"),
    ]

    preprocess = Node(
        package='camera_perception', executable='preprocess', name='preprocess', output='screen',
        parameters=[params, {'use_sim_time': use_sim_time}],
    )
    detector = Node(
        package='camera_perception', executable='yolo_detector', name='yolo_detector',
        output='screen', parameters=[params, {'use_sim_time': use_sim_time}],
    )
    return LaunchDescription(args + [preprocess, detector])
