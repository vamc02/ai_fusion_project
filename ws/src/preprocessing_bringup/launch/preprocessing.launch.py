"""Start lidar, radar and camera preprocessing together.

Outputs /processed/lidar, /processed/radar and /processed/camera. Play the bag and open RViz2 separately.

Example:
  ros2 launch preprocessing_bringup preprocessing.launch.py
  ros2 launch preprocessing_bringup preprocessing.launch.py lidar_stamp_offset:=0.0   # lidar on Unix time
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    lidar_share = get_package_share_directory('lidar_preprocessing')
    radar_share = get_package_share_directory('radar_preprocessing')
    camera_share = get_package_share_directory('camera_preprocessing')
    use_sim_time = LaunchConfiguration('use_sim_time')

    args = [
        DeclareLaunchArgument('lidar_params_file', default_value=os.path.join(
            lidar_share, 'config', 'lidar_preprocessing.yaml')),
        DeclareLaunchArgument('radar_params_file', default_value=os.path.join(
            radar_share, 'config', 'radar_preprocessing.yaml')),
        DeclareLaunchArgument('camera_params_file', default_value=os.path.join(
            camera_share, 'config', 'camera_preprocessing.yaml')),
        DeclareLaunchArgument('lidar', default_value='true', description='run lidar preprocessing'),
        DeclareLaunchArgument('radar', default_value='true', description='run radar preprocessing'),
        DeclareLaunchArgument('camera', default_value='true',
                              description='run camera preprocessing'),
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description="use /clock, e.g. from 'ros2 bag play --clock'"),
        DeclareLaunchArgument('lidar_stamp_offset', default_value='',
                              description="[s] overrides lidar_preprocessing's stamp_offset; "
                                          "'' keeps the params file value. 0.0 for bags whose "
                                          "lidar is already on Unix time (studentProject3, 4)"),
    ]

    def lidar(context):
        params = [LaunchConfiguration('lidar_params_file'), {'use_sim_time': use_sim_time}]
        offset = LaunchConfiguration('lidar_stamp_offset').perform(context)
        if offset:
            params.append({'stamp_offset': float(offset)})
        return [Node(
            package='lidar_preprocessing', executable='lidar_preprocessor',
            name='lidar_preprocessing', output='screen', parameters=params,
            condition=IfCondition(LaunchConfiguration('lidar')),
        )]

    radar = Node(
        package='radar_preprocessing', executable='radar_preprocessor',
        name='radar_preprocessing', output='screen',
        parameters=[LaunchConfiguration('radar_params_file'), {'use_sim_time': use_sim_time}],
        condition=IfCondition(LaunchConfiguration('radar')),
    )
    camera = Node(
        package='camera_preprocessing', executable='camera_preprocessor',
        name='camera_preprocessing', output='screen',
        parameters=[LaunchConfiguration('camera_params_file'), {'use_sim_time': use_sim_time}],
        condition=IfCondition(LaunchConfiguration('camera')),
    )

    return LaunchDescription(args + [OpaqueFunction(function=lidar), radar, camera])
