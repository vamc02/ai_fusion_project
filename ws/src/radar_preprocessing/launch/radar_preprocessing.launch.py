"""Play a rosbag and run the radar preprocessing node (optionally with RViz2, using
the workspace's config/ai_fusion.rviz).

Example:
  ros2 launch radar_preprocessing radar_preprocessing.launch.py \
      bag:=/bags/studentProject rviz:=true
"""

import os

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('radar_preprocessing')
    # install/<package> is two levels below the workspace
    ws = os.path.dirname(os.path.dirname(get_package_prefix('radar_preprocessing')))
    bag = LaunchConfiguration('bag')
    use_sim_time = LaunchConfiguration('use_sim_time')

    args = [
        DeclareLaunchArgument('bag', default_value='',
                              description="rosbag2 directory to play ('' = do not play)"),
        DeclareLaunchArgument('rate', default_value='1.0', description='bag playback rate'),
        DeclareLaunchArgument('loop', default_value='false', description='loop the bag'),
        DeclareLaunchArgument('topics',
                              default_value='/PointCloudDetection /tf_static /velodyne/points_raw',
                              description='space separated topics to play from the bag'),
        DeclareLaunchArgument('play_delay', default_value='2.0',
                              description='[s] wait before launching the bag player'),
        DeclareLaunchArgument('bag_delay', default_value='1.0',
                              description='[s] ros2 bag play --delay: publishers are created, '
                                          'then playback waits so subscribers can match first'),
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(share, 'config', 'radar_preprocessing.yaml')),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
        # The project's one RViz2 layout
        DeclareLaunchArgument('rviz_config',
                              default_value=os.path.join(ws, 'config', 'ai_fusion.rviz')),
    ]

    node = Node(
        package='radar_preprocessing',
        executable='radar_preprocessor',
        name='radar_preprocessing',
        output='screen',
        parameters=[LaunchConfiguration('params_file'), {'use_sim_time': use_sim_time}],
    )

    loop_flag = PythonExpression(["'--loop' if '", LaunchConfiguration('loop'),
                                  "'.lower() == 'true' else ''"])
    play = ExecuteProcess(
        cmd=['ros2', 'bag', 'play', bag, '--clock', '--rate', LaunchConfiguration('rate'),
             '--delay', LaunchConfiguration('bag_delay'),
             loop_flag, '--topics', LaunchConfiguration('topics')],
        shell=True,   # lets the space-separated topic list expand into arguments
        output='screen',
        condition=IfCondition(PythonExpression(["'", bag, "' != ''"])),
    )

    rviz = Node(
        package='rviz2', executable='rviz2', name='rviz2',
        arguments=['-d', LaunchConfiguration('rviz_config')],
        parameters=[{'use_sim_time': use_sim_time}],
        condition=IfCondition(LaunchConfiguration('rviz')),
    )

    return LaunchDescription(args + [
        node, rviz, TimerAction(period=LaunchConfiguration('play_delay'), actions=[play])])
