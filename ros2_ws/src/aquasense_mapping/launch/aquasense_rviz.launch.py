import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    rviz_config_dir = os.path.join(
        get_package_share_directory('aquasense_mapping'),
        'rviz',
        'aquasense_live.rviz')
    return LaunchDescription([
        Node(package='aquasense_mapping', executable='simulation_driver_node', name='simulation_driver', output='screen'),
        Node(package='aquasense_mapping', executable='central_mapper_node', name='central_mapper', output='screen'),
        Node(package='rviz2', executable='rviz2', name='rviz2', arguments=['-d', rviz_config_dir], output='screen')
    ])
