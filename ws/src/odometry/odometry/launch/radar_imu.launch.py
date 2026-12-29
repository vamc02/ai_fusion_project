"""Radar + IMU odometry: the radar's own velocity and the gyroscope's yaw rate.

Needs radar_preprocessing running (/radar/ego_velocity) and the bag playing /velodyne/imu and
/tf_static.
  ros2 launch odometry radar_imu.launch.py
  ros2 launch odometry radar_imu.launch.py stamp_offset:=0.0   # studentProject3, 4
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('odometry')
    args = [
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(share, 'config', 'radar_imu.yaml')),
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description="use /clock, e.g. from 'ros2 bag play --clock'"),
        DeclareLaunchArgument('stamp_offset', default_value='',
                              description="[s] overrides the params file's imu_stamp_offset; "
                                          "'' keeps it. 0.0 for bags whose IMU is already on "
                                          "Unix time (studentProject3, 4)"),
    ]

    def node(context):
        params = [LaunchConfiguration('params_file'),
                  {'use_sim_time': LaunchConfiguration('use_sim_time')}]
        offset = LaunchConfiguration('stamp_offset').perform(context)
        if offset:
            params.append({'imu_stamp_offset': float(offset)})
        return [Node(package='odometry', executable='radar_imu_node', name='radar_imu',
                     output='screen', parameters=params)]

    return LaunchDescription(args + [OpaqueFunction(function=node)])
