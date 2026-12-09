"""Run YOLO11m on the preprocessed camera image.

Reads /processed/camera (from preprocessing_bringup), outputs /yolo/detections and /yolo/image.
Start this before playing the bag, so the model is loaded.
  ros2 launch yolo_ros yolo.launch.py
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
    share = get_package_share_directory('yolo_ros')
    params = LaunchConfiguration('params_file')
    use_sim_time = LaunchConfiguration('use_sim_time')

    args = [
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(share, 'config', 'yolo.yaml')),
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description="use /clock, e.g. from 'ros2 bag play --clock'"),
        DeclareLaunchArgument('use_player', default_value='false',
                              description='publish extracted PNG frames instead of playing a bag'),
        DeclareLaunchArgument('data_dir', default_value='',
                              description='PNG data folder for the player'),
    ]

    detector = Node(
        package='yolo_ros', executable='yolo_node', name='yolo', output='screen',
        parameters=[params, {'use_sim_time': use_sim_time}],
    )
    return LaunchDescription(args + [detector])
