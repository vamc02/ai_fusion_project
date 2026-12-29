"""The ego odometry: radar + IMU and FAST-LIO, and their average on /ego/odom.

  ros2 launch odometry odometry.launch.py                         # radar + IMU, FAST-LIO, average
  ros2 launch odometry odometry.launch.py stamp_offset:=0.0       # studentProject3, 4
  ros2 launch odometry odometry.launch.py kiss_icp:=true          # also KISS-ICP (~9 cores)

Outputs /odometry/radar_imu, /odometry/fast_lio (and /odometry/kiss_icp), and /ego/odom (the
mean of the first two, which tracking uses), all nav_msgs/Odometry.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('odometry')
    launch_dir = os.path.join(share, 'launch')
    args = [
        DeclareLaunchArgument('radar_imu', default_value='true'),
        DeclareLaunchArgument('kiss_icp', default_value='false',
                              description='not used in the pipeline; for comparison'),
        DeclareLaunchArgument('fast_lio', default_value='true'),
        DeclareLaunchArgument('ego', default_value='true',
                              description='the average of radar_imu and fast_lio on /ego/odom'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('stamp_offset', default_value='',
                              description="[s] lidar/IMU stamp offset for all three; '' keeps "
                                          "the params files' values, 0.0 for studentProject3, 4"),
    ]
    passed = {'use_sim_time': LaunchConfiguration('use_sim_time'),
              'stamp_offset': LaunchConfiguration('stamp_offset')}
    # One scope per source: each launch file declares its own params_file, which would otherwise
    # carry over into the next one.
    sources = [GroupAction(scoped=True, condition=IfCondition(LaunchConfiguration(name)),
                           actions=[IncludeLaunchDescription(
                               PythonLaunchDescriptionSource(
                                   os.path.join(launch_dir, f'{name}.launch.py')),
                               launch_arguments=passed.items())])
               for name in ('radar_imu', 'kiss_icp', 'fast_lio')]
    ego = Node(package='odometry', executable='ego_odometry_node', name='ego_odometry',
               output='screen', condition=IfCondition(LaunchConfiguration('ego')),
               parameters=[os.path.join(share, 'config', 'ego_odometry.yaml'),
                           {'use_sim_time': LaunchConfiguration('use_sim_time')}])
    return LaunchDescription(args + sources + [ego])
