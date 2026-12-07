from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():

    return LaunchDescription([

        # =====================================
        # Magnetometer Sensor
        # =====================================

        Node(
            package='aquasense_sensors',
            executable='magnetometer',
            name='magnetometer_node',
            output='screen'
        ),

        # =====================================
        # PI-EM Metal Detection Sensor
        # =====================================

        Node(
            package='aquasense_sensors',
            executable='pi_em_sensor',
            name='pi_em_sensor_node',
            output='screen'
        ),

        # =====================================
        # Acoustic Sensor
        # =====================================

        Node(
            package='aquasense_sensors',
            executable='acoustic_sensor',
            name='acoustic_sensor_node',
            output='screen'
        ),

        # =====================================
        # Intelligent Sensor Fusion
        # =====================================

        Node(
            package='aquasense_fusion',
            executable='fusion',
            name='aquasense_fusion_node',
            output='screen'
        ),

        # =====================================
        # Dataset Logger
        # =====================================

        Node(
            package='aquasense_fusion',
            executable='dataset_logger',
            name='aquasense_dataset_logger',
            output='screen'
        ),

    ])
