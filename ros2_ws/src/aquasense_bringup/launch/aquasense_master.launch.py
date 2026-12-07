from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import os


def generate_launch_description():

    # ==========================================================
    # HOLOOCEAN ROS WORKSPACE
    # Make holoocean_main discoverable from this single launch.
    # ==========================================================

    holoocean_install = '/home/atb/holoocean_ros_ws/install'

    holoocean_launch = os.path.join(
        holoocean_install,
        'holoocean_main',
        'share',
        'holoocean_main',
        'launch',
        'holoocean_launch.py'
    )

    holoocean_params = (
        '/home/atb/holoocean_ros_ws/config/aquasense_ros.yaml'
    )

    return LaunchDescription([

        # ==========================================================
        # 0. HOLOOCEAN ROS ENVIRONMENT
        # ==========================================================

        SetEnvironmentVariable(
            name='AMENT_PREFIX_PATH',
            value=(
                holoocean_install
                + ':'
                + os.environ.get('AMENT_PREFIX_PATH', '')
            )
        ),

        # ==========================================================
        # 1. HOLOOCEAN
        # ==========================================================

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(holoocean_launch),
            launch_arguments={
                'params_file': holoocean_params
            }.items()
        ),

        # ==========================================================
        # 2. HOLOOCEAN -> AQUASENSE POSITION BRIDGE
        # ==========================================================

        ExecuteProcess(
            cmd=[
                'python3',
                '/home/atb/aquasense_ws/src/aquasense_bringup/scripts/holoocean_position_bridge.py'
            ],
            output='screen'
        ),

        # ==========================================================
        # 3. AQUASENSE SENSOR LAYER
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
        # 4. MULTI-SENSOR FUSION
        # ==========================================================

        Node(
            package='aquasense_fusion',
            executable='fusion',
            name='fusion',
            output='screen'
        ),

        # ==========================================================
        # 5. REAL-TIME AI
        # ==========================================================

        Node(
            package='aquasense_ai',
            executable='ai_detector',
            name='ai_detector',
            output='screen'
        ),

        # ==========================================================
        # 6. AUTONOMOUS HOLOOCEAN MISSION
        # ==========================================================

        ExecuteProcess(
            cmd=[
                'python3',
                '/home/atb/aquasense_ws/src/aquasense_bringup/scripts/aquasense_holoocean_mission.py'
            ],
            output='screen'
        ),

        # ==========================================================
        # 7. MASTER MISSION LOGGER
        # ==========================================================

        ExecuteProcess(
            cmd=[
                'python3',
                '/home/atb/aquasense_ws/src/aquasense_bringup/scripts/master_mission_logger.py'
            ],
            output='screen'
        ),

        # ==========================================================
        # 8. LIVE DASHBOARD
        # ==========================================================

        Node(
            package='aquasense_dashboard',
            executable='dashboard',
            name='aquasense_dashboard',
            output='screen'
        ),

    ])
