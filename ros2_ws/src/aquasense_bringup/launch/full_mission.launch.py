from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():

    return LaunchDescription([

        # =========================================
        # VEHICLE SIMULATOR
        # =========================================

        Node(
            package='aquasense_vehicle',
            executable='vehicle_simulator',
            name='aquasense_vehicle_node',
            output='screen'
        ),


        # =========================================
        # PI-EM SENSOR
        # =========================================

        Node(
            package='aquasense_sensors',
            executable='pi_em_sensor',
            name='pi_em_sensor_node',
            output='screen'
        ),


        # =========================================
        # MAGNETOMETER
        # =========================================

        Node(
            package='aquasense_sensors',
            executable='magnetometer',
            name='magnetometer_node',
            output='screen'
        ),


        # =========================================
        # ACOUSTIC SENSOR
        # =========================================

        Node(
            package='aquasense_sensors',
            executable='acoustic_sensor',
            name='acoustic_sensor_node',
            output='screen'
        ),


        # =========================================
        # INTELLIGENT SENSOR FUSION
        # =========================================

        Node(
            package='aquasense_fusion',
            executable='fusion',
            name='aquasense_fusion_node',
            output='screen'
        ),


        # =========================================
        # DATASET LOGGER
        # =========================================

        Node(
            package='aquasense_fusion',
            executable='dataset_logger',
            name='aquasense_dataset_logger',
            output='screen'
        ),


        # =========================================
        # REAL-TIME AI DETECTOR
        # =========================================

        Node(
            package='aquasense_ai',
            executable='ai_detector',
            name='aquasense_ai_detector',
            output='screen'
        ),

    ])
