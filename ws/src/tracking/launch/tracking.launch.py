"""Track the fused objects.

Needs late_fusion (and for the default ego motion radar_preprocessing) running, and the bag
playing /velodyne/imu. Play the bag and open RViz2 separately.
  ros2 launch tracking tracking.launch.py
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('tracking')
    args = [
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(share, 'config', 'tracking.yaml')),
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description="use /clock, e.g. from 'ros2 bag play --clock'"),
    ]
    node = Node(
        package='tracking', executable='tracking_node', name='tracking', output='screen',
        parameters=[LaunchConfiguration('params_file'),
                    {'use_sim_time': LaunchConfiguration('use_sim_time')}],
    )
    return LaunchDescription(args + [node])
