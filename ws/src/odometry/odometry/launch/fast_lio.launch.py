"""FAST-LIO (lidar + IMU odometry, package fast_lio) and its adapter to /odometry/fast_lio.

Needs the bag playing /velodyne/points_raw and /velodyne/imu.
  ros2 launch odometry fast_lio.launch.py
  ros2 launch odometry fast_lio.launch.py stamp_offset:=0.0   # studentProject3, 4
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# FAST-LIO's fixed topic names, moved under /fast_lio
REMAPPINGS = [('/Odometry', '/fast_lio/odometry'), ('/path', '/fast_lio/path'),
              ('/cloud_registered', '/fast_lio/cloud_registered'),
              ('/cloud_registered_body', '/fast_lio/cloud_registered_body'),
              ('/cloud_effected', '/fast_lio/cloud_effected'),
              ('/Laser_map', '/fast_lio/laser_map')]


def generate_launch_description():
    share = get_package_share_directory('odometry')
    args = [
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(share, 'config', 'fast_lio.yaml')),
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description="use /clock, e.g. from 'ros2 bag play --clock'"),
        DeclareLaunchArgument('stamp_offset', default_value='',
                              description="[s] overrides the adapter's stamp_offset; '' keeps "
                                          "it. 0.0 for bags whose lidar is already on Unix time "
                                          "(studentProject3, 4)"),
    ]

    def nodes(context):
        common = [LaunchConfiguration('params_file'),
                  {'use_sim_time': LaunchConfiguration('use_sim_time')}]
        adapter = list(common)
        offset = LaunchConfiguration('stamp_offset').perform(context)
        if offset:
            adapter.append({'stamp_offset': float(offset)})
        # respawn: FAST-LIO stops itself when the bag restarts (stamps jump back), to start
        # again with a new map
        return [Node(package='fast_lio', executable='fastlio_mapping', name='fast_lio',
                     output='screen', parameters=common, remappings=REMAPPINGS,
                     respawn=True, respawn_delay=0.5),
                Node(package='odometry', executable='fast_lio_adapter', name='fast_lio_adapter',
                     output='screen', parameters=adapter)]

    return LaunchDescription(args + [OpaqueFunction(function=nodes)])
