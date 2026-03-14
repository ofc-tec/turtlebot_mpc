from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('turtlebot3_gazebo'),
                'launch', 'empty_world.launch.py'
            )
        )
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', '/home/gabrielprzz/turtlebot3_ws/install/turtlebot3_description/share/turtlebot3_description/rviz/mpc_path_follow.rviz']
    )

    path_drawer = Node(
        package='mpc_turtlebot',
        executable='path_drawer',
        name='path_drawer'
    )

    mpc_controller = Node(
        package='mpc_turtlebot',
        executable='path_mpc_casadi',
        name='path_mpc_casadi'
    )

    return LaunchDescription([gazebo, rviz, path_drawer, mpc_controller])