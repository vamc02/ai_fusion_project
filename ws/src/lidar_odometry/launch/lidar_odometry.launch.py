"""Lidar odometry (KISS-ICP) from the raw lidar cloud.

Play the bag (with /velodyne/points_raw) and open RViz2 separately.
  ros2 launch lidar_odometry lidar_odometry.launch.py
  ros2 launch lidar_odometry lidar_odometry.launch.py stamp_offset:=0.0   # lidar on Unix time
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('lidar_odometry')
    args = [
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(share, 'config', 'lidar_odometry.yaml')),
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description="use /clock, e.g. from 'ros2 bag play --clock'"),
        DeclareLaunchArgument('stamp_offset', default_value='',
                              description="[s] overrides the params file's stamp_offset; '' "
                                          "keeps it. 0.0 for bags whose lidar is already on "
                                          "Unix time (studentProject3, 4)"),
    ]

    def node(context):
        params = [LaunchConfiguration('params_file'),
                  {'use_sim_time': LaunchConfiguration('use_sim_time')}]
        offset = LaunchConfiguration('stamp_offset').perform(context)
        if offset:
            params.append({'stamp_offset': float(offset)})
        return [Node(package='lidar_odometry', executable='lidar_odometry_node',
                     name='lidar_odometry', output='screen', parameters=params)]

    return LaunchDescription(args + [OpaqueFunction(function=node)])
