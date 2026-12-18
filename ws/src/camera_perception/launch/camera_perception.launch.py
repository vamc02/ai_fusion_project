"""YOLO11m detection on full-resolution camera frames (no preprocessing node).

Outputs /yolo/detections and /yolo/image. Play the bag separately.
  ros2 launch camera_perception camera_perception.launch.py

Without a bag, from extracted PNG frames (camera/ + camera_timestamps.csv):
  ros2 launch camera_perception camera_perception.launch.py \
      use_player:=true data_dir:=/path/to/data use_sim_time:=false
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory('camera_perception')
    params = LaunchConfiguration('params_file')
    use_sim_time = LaunchConfiguration('use_sim_time')

    args = [
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(share, 'config', 'camera_perception.yaml')),
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description="use /clock, e.g. from 'ros2 bag play --clock'"),
        DeclareLaunchArgument('use_player', default_value='false',
                              description='publish extracted PNG frames instead of playing a bag'),
        DeclareLaunchArgument('data_dir', default_value='',
                              description='PNG data folder for the player'),
    ]

    player = Node(
        package='camera_perception', executable='camera_player', name='camera_player',
        output='screen', condition=IfCondition(LaunchConfiguration('use_player')),
        parameters=[params, {'use_sim_time': use_sim_time,
                             'data_dir': ParameterValue(LaunchConfiguration('data_dir'), value_type=str)}],
    )
    detector = Node(
        package='camera_perception', executable='yolo_detector', name='yolo_detector',
        output='screen', parameters=[params, {'use_sim_time': use_sim_time}],
    )
    return LaunchDescription(args + [player, detector])
