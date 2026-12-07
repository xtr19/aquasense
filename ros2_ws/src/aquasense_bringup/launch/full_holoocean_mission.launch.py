from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import ExecuteProcess


def generate_launch_description():

    return LaunchDescription([

        # ==========================================================
        # AQUASENSE SENSOR LAYER
        # ==========================================================

        Node(
            package='aquasense_sensors',
            executable='magnetometer',
            name='magnetometer_node',
            output='screen'
        ),

        Node(
            package='aquasense_sensors',
            executable='pi_em_sensor',
            name='pi_em_sensor',
            output='screen'
        ),

        Node(
            package='aquasense_sensors',
            executable='acoustic_sensor',
            name='acoustic_sensor',
            output='screen'
        ),

        # ==========================================================
        # MULTI-SENSOR FUSION
        # ==========================================================

        Node(
            package='aquasense_fusion',
            executable='fusion',
            name='fusion',
            output='screen'
        ),

        # ==========================================================
        # REAL-TIME AI DETECTION
        # ==========================================================

        Node(
            package='aquasense_ai',
            executable='ai_detector',
            name='ai_detector',
            output='screen'
        ),

        # ==========================================================
        # HOLOOCEAN SURVEY MISSION
        #
        # HoloOcean itself is launched separately from
        # ~/holoocean_ros_ws.
        #
        # This script controls the survey through the HoloOcean
        # ROS interface.
        # ==========================================================

        ExecuteProcess(
            cmd=[
                'python3',
                '/home/atb/aquasense_ws/src/aquasense_bringup/scripts/aquasense_holoocean_mission.py'
            ],
            output='screen'
        ),

        # ==========================================================
        # MASTER MISSION LOGGER
        #
        # 10 Hz synchronized mission CSV.
        # ==========================================================

        ExecuteProcess(
            cmd=[
                'python3',
                '/home/atb/aquasense_ws/src/aquasense_bringup/scripts/master_mission_logger.py'
            ],
            output='screen'
        ),

        # ==========================================================
        # LIVE AQUASENSE DASHBOARD
        # ==========================================================

        Node(
            package='aquasense_dashboard',
            executable='dashboard',
            name='aquasense_dashboard',
            output='screen'
        ),

    ])
