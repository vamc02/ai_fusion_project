"""Run PointPillars on the preprocessed lidar cloud (optionally with RViz2, using
the workspace's config/ai_fusion.rviz).

Start this before playing the bag: the model takes about 10 s to load.
  ros2 launch pointpillars_ros pointpillars.launch.py
"""

import os

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('pointpillars_ros')
    # install/<package> is two levels below the workspace
    ws = os.path.dirname(os.path.dirname(get_package_prefix('pointpillars_ros')))
    use_sim_time = LaunchConfiguration('use_sim_time')

    args = [
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(share, 'config', 'pointpillars.yaml')),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
        # The project's one RViz2 layout
        DeclareLaunchArgument('rviz_config',
                              default_value=os.path.join(ws, 'config', 'ai_fusion.rviz')),
    ]

    node = Node(
        package='pointpillars_ros',
        executable='pointpillars_node',
        name='pointpillars',
        output='screen',
        parameters=[LaunchConfiguration('params_file'), {'use_sim_time': use_sim_time}],
    )

    rviz = Node(
        package='rviz2', executable='rviz2', name='rviz2',
        arguments=['-d', LaunchConfiguration('rviz_config')],
        parameters=[{'use_sim_time': use_sim_time}],
        condition=IfCondition(LaunchConfiguration('rviz')),
    )

    return LaunchDescription(args + [node, rviz])
