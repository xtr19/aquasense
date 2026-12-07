#!/usr/bin/env python3

import csv
import math
import os
from datetime import datetime

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32MultiArray, String
from sensor_msgs.msg import LaserScan, MagneticField


class MasterMissionLogger(Node):

    SURFACE_Z = 0.0

    def __init__(self):
        super().__init__('master_mission_logger')

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        self.output_dir = os.path.expanduser(
            '~/AQUASENSE_DATA/mission_logs'
        )

        os.makedirs(self.output_dir, exist_ok=True)

        self.csv_path = os.path.join(
            self.output_dir,
            f'aquasense_master_mission_{timestamp}.csv'
        )

        # --------------------------------------------------
        # Latest values
        # --------------------------------------------------

        self.x = float('nan')
        self.y = float('nan')
        self.world_z = float('nan')
        self.depth = float('nan')

        self.dvl_standoff = float('nan')
        self.obstacle_range = float('nan')

        # Magnetometer
        self.mag_x_uT = float('nan')
        self.mag_y_uT = float('nan')
        self.mag_z_uT = float('nan')
        self.mag_total_uT = float('nan')
        self.magnetic_score = float('nan')
        self.magnetic_score = float('nan')
        self.mag_baseline_uT = 47.0
        self.mag_anomaly_uT = float('nan')
        self.mag_gradient = float('nan')

        # PI-EM
        self.pi_em_response = float('nan')
        self.pi_em_score = float('nan')

        # Acoustics
        self.acoustic_amplitude = float('nan')
        self.acoustic_backscatter = float('nan')
        self.acoustic_score = float('nan')
        self.echo_time_ms = float('nan')
        self.signal_energy = float('nan')
        self.signal_rms = float('nan')
        self.peak_amplitude = float('nan')
        self.dominant_frequency_hz = float('nan')
        self.bandwidth_hz = float('nan')
        self.spectral_centroid = float('nan')
        self.spectral_entropy = float('nan')
        self.snr_db = float('nan')

        # Geological / environment
        self.sensor_angle_deg = float('nan')
        self.target_orientation_deg = float('nan')
        self.target_size = float('nan')
        self.target_distance_m = float('nan')
        self.water_temperature_C = float('nan')
        self.salinity_ppt = float('nan')
        self.pressure = float('nan')

        # Material
        self.material_density = float('nan')
        self.magnetic_susceptibility = float('nan')
        self.electrical_conductivity = float('nan')
        self.acoustic_impedance = float('nan')
        self.sound_speed = float('nan')
        self.target_shape = 'UNKNOWN'

        # Noise / quality
        self.noise_level = float('nan')
        self.measurement_uncertainty = float('nan')
        self.sensor_noise = float('nan')

        self.fusion_confidence = float('nan')
        self.fusion_status = 'UNKNOWN'

        self.ai_magnetic_feature = float('nan')
        self.ai_pi_em_feature = float('nan')
        self.ai_acoustic_feature = float('nan')
        self.ai_standoff = float('nan')
        self.ai_prediction = float('nan')
        self.ai_raw_score = float('nan')
        self.ai_confidence = float('nan')
        self.ai_status = 'UNKNOWN'

        self.phase = 'UNKNOWN'

        self.phase = 'UNKNOWN'

        # Previous sample for magnetic gradient calculation
        self.prev_mag_total_uT = float('nan')
        self.prev_mag_x = float('nan')
        self.prev_mag_y = float('nan')
        self.prev_mag_s = float('nan')

        # --------------------------------------------------
        # AQUASENSE SIMULATION ENVIRONMENT / TARGET MODEL
        # --------------------------------------------------

        self.sensor_angle_deg = 0.0
        self.target_orientation_deg = 0.0
        self.target_size = 2.0
        self.target_distance_m = float('nan')

        self.water_temperature_C = 25.0
        self.salinity_ppt = 35.0
        self.pressure = float('nan')

        # Representative target/material configuration
        self.material_density = 7800.0
        self.magnetic_susceptibility = 0.002
        self.electrical_conductivity = 1.0e6
        self.acoustic_impedance = 39.0
        self.sound_speed = 1500.0
        self.target_shape = 'CYLINDER'

        # Measurement / sensor quality
        self.noise_level = float('nan')
        self.measurement_uncertainty = float('nan')
        self.sensor_noise = float('nan')

        # --------------------------------------------------
        # CSV
        # --------------------------------------------------

        self.file = open(
            self.csv_path,
            'w',
            newline=''
        )

        self.writer = csv.writer(self.file)

        self.writer.writerow([
            'timestamp',
            'elapsed_time_s',

            'x_m',
            'y_m',
            'world_z_m',
            'depth_m',
            'standoff_distance_m',

            'mag_x_uT',
            'mag_y_uT',
            'mag_z_uT',
            'mag_total_uT',
            'mag_baseline_uT',
            'mag_anomaly_uT',
            'mag_gradient',

            'acoustic_amplitude',
            'acoustic_backscatter',
            'echo_time_ms',
            'signal_energy',
            'signal_rms',
            'peak_amplitude',
            'dominant_frequency_hz',
            'bandwidth_hz',
            'spectral_centroid',
            'spectral_entropy',
            'snr_db',

            'sensor_angle_deg',
            'target_orientation_deg',
            'target_size',
            'target_distance_m',
            'water_temperature_C',
            'salinity_ppt',
            'pressure',

            'material_density',
            'magnetic_susceptibility',
            'electrical_conductivity',
            'acoustic_impedance',
            'sound_speed',
            'target_shape',

            'noise_level',
            'measurement_uncertainty',
            'sensor_noise',

            'magnetic_score',
            'pi_em_response',
            'pi_em_score',
            'acoustic_score',
            'fusion_confidence',
            'fusion_status',

            'ai_magnetic_feature',
            'ai_pi_em_feature',
            'ai_acoustic_feature',
            'ai_standoff_m',
            'ai_prediction',
            'ai_raw_score',
            'ai_confidence',
            'ai_status',

            'mission_phase'
        ])

        self.start_time = self.get_clock().now()

        self.report_generated = False

        # --------------------------------------------------
        # ROS subscriptions
        # --------------------------------------------------

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/position',
            self.position_callback,
            20
        )

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/dvl_range',
            self.dvl_callback,
            20
        )

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/fused_data',
            self.fused_callback,
            20
        )

        self.create_subscription(
            MagneticField,
            '/aquasense/magnetometer',
            self.magnetometer_callback,
            20
        )

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/acoustic',
            self.acoustic_callback,
            20
        )

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/ai_detection',
            self.ai_callback,
            20
        )

        # Fusion node currently publishes status on /aquasense/status.
        self.create_subscription(
            String,
            '/aquasense/status',
            self.fusion_status_callback,
            20
        )

        # Mission controller publishes its state separately.
        self.create_subscription(
            String,
            '/aquasense/mission_phase',
            self.status_callback,
            20
        )

        self.create_subscription(
            String,
            '/aquasense/ai_status',
            self.ai_status_callback,
            20
        )

        self.create_subscription(
            LaserScan,
            '/holoocean/auv0/ObstacleRangeFinder',
            self.obstacle_callback,
            10
        )

        # Write synchronized snapshot every 100 ms.
        self.timer = self.create_timer(
            0.1,
            self.write_row
        )

        self.get_logger().info(
            '=================================================='
        )

        self.get_logger().info(
            'AQUASENSE MASTER MISSION LOGGER'
        )

        self.get_logger().info(
            '=================================================='
        )

        self.get_logger().info(
            f'CSV: {self.csv_path}'
        )

        self.get_logger().info(
            'Logging rate: 10 Hz'
        )

        self.get_logger().info(
            'Position + DVL + obstacle + sensors + fusion + AI'
        )

    # ==================================================
    # POSITION
    # ==================================================

    def position_callback(self, msg):

        if len(msg.data) < 3:
            return

        try:
            self.x = float(msg.data[0])
            self.y = float(msg.data[1])

            # Current position bridge publishes [x, y, depth].
            self.depth = max(
                0.0,
                float(msg.data[2])
            )

            # HoloOcean world frame: surface Z=0, underwater Z<0.
            self.world_z = -self.depth

        except Exception:
            pass

    # ==================================================
    # DVL
    # ==================================================

    def dvl_callback(self, msg):

        values = []

        for value in msg.data:

            try:
                value = float(value)

                if math.isfinite(value) and value > 0.0:
                    values.append(value)

            except Exception:
                pass

        if values:
            self.dvl_standoff = min(values)

    # ==================================================
    # FUSION
    # ==================================================

    def fused_callback(self, msg):

        if len(msg.data) < 8:
            return

        try:
            # Magnetic field total from fusion pipeline
            self.mag_total_uT = float(msg.data[0])

            self.magnetic_score = float(msg.data[1])

            self.pi_em_response = float(msg.data[2])
            self.pi_em_score = float(msg.data[3])

            self.dvl_standoff = float(msg.data[4])

            self.acoustic_backscatter = float(msg.data[5])
            self.acoustic_score = float(msg.data[6])

            self.fusion_confidence = float(msg.data[7])

            # Magnetic anomaly relative to baseline
            self.mag_anomaly_uT = (
                self.mag_total_uT - self.mag_baseline_uT
            )

        except Exception:
            pass

    def magnetometer_callback(self, msg):

        try:
            # sensor_msgs/MagneticField uses Tesla.
            self.mag_x_uT = float(msg.magnetic_field.x) * 1e6
            self.mag_y_uT = float(msg.magnetic_field.y) * 1e6
            self.mag_z_uT = float(msg.magnetic_field.z) * 1e6

            self.mag_total_uT = math.sqrt(
                self.mag_x_uT ** 2 +
                self.mag_y_uT ** 2 +
                self.mag_z_uT ** 2
            )

            self.mag_anomaly_uT = (
                self.mag_total_uT -
                self.mag_baseline_uT
            )

        except Exception:
            pass

    def acoustic_callback(self, msg):

        if len(msg.data) < 12:
            return

        try:
            # Keep the original fusion-compatible values
            self.dvl_standoff = float(msg.data[0])
            self.acoustic_backscatter = float(msg.data[1])

            # Extended acoustic features
            self.acoustic_amplitude = float(msg.data[2])
            self.echo_time_ms = float(msg.data[3])
            self.signal_energy = float(msg.data[4])
            self.signal_rms = float(msg.data[5])
            self.peak_amplitude = float(msg.data[6])
            self.dominant_frequency_hz = float(msg.data[7])
            self.bandwidth_hz = float(msg.data[8])
            self.spectral_centroid = float(msg.data[9])
            self.spectral_entropy = float(msg.data[10])
            self.snr_db = float(msg.data[11])

        except Exception:
            pass

    # ==================================================
    # FUSION STATUS
    # ==================================================

    def fusion_status_callback(self, msg):

        self.fusion_status = msg.data

    # ==================================================
    # AI
    # ==================================================

    def ai_callback(self, msg):

        if len(msg.data) < 7:
            return

        try:

            self.ai_magnetic_feature = float(msg.data[0])
            self.ai_pi_em_feature = float(msg.data[1])
            self.ai_acoustic_feature = float(msg.data[2])

            self.ai_standoff = float(msg.data[3])

            self.ai_prediction = float(msg.data[4])
            self.ai_raw_score = float(msg.data[5])
            self.ai_confidence = float(msg.data[6])

        except Exception:
            pass

    # ==================================================
    # GENERAL STATUS / PHASE
    # ==================================================

    def status_callback(self, msg):

        text = str(msg.data)

        if text:
            self.phase = text

            if (
                text == 'COMPLETE'
                and not self.report_generated
            ):
                self.generate_report(
                    'MISSION COMPLETE'
                )

    def ai_status_callback(self, msg):

        self.ai_status = str(msg.data)

    # ==================================================
    # OBSTACLE
    # ==================================================

    def obstacle_callback(self, msg):

        valid_ranges = []

        for value in msg.ranges:

            try:
                value = float(value)

                if (
                    math.isfinite(value)
                    and value > 0.0
                    and value <= msg.range_max
                ):
                    valid_ranges.append(value)

            except Exception:
                pass

        if valid_ranges:
            self.obstacle_range = min(valid_ranges)

        else:
            self.obstacle_range = float('nan')

    # ==================================================
    # CSV ROW
    # ==================================================

    def write_row(self):

        now = self.get_clock().now()

        elapsed = (
            now - self.start_time
        ).nanoseconds / 1e9

        timestamp = datetime.now().isoformat(
            timespec='milliseconds'
        )

        # Derived hydrostatic pressure from mission depth.
        if math.isfinite(self.depth) and self.depth >= 0.0:
            self.pressure = (
                0.101325 +
                0.0100 * self.depth
            )

        # Target distance from the simulated target location.
        if math.isfinite(self.x) and math.isfinite(self.y):
            target_x = 24.0
            target_y = 0.0

            self.target_distance_m = math.sqrt(
                (self.x - target_x) ** 2 +
                (self.y - target_y) ** 2
            )

        # Magnetic spatial gradient in uT/m.
        if (
            math.isfinite(self.mag_total_uT)
            and math.isfinite(self.x)
            and math.isfinite(self.y)
            and math.isfinite(self.prev_mag_total_uT)
            and math.isfinite(self.prev_mag_x)
            and math.isfinite(self.prev_mag_y)
        ):
            distance_m = math.sqrt(
                (self.x - self.prev_mag_x) ** 2 +
                (self.y - self.prev_mag_y) ** 2
            )

            if distance_m > 0.01:
                self.mag_gradient = abs(
                    self.mag_total_uT -
                    self.prev_mag_total_uT
                ) / distance_m

        # Sensor noise / measurement quality estimates.
        if math.isfinite(self.mag_total_uT):
            self.sensor_noise = abs(
                self.mag_total_uT -
                self.mag_baseline_uT
            ) * 0.02

            self.noise_level = self.sensor_noise

        if (
            math.isfinite(self.dvl_standoff)
            and self.dvl_standoff > 0.0
        ):
            dvl_uncertainty = 0.10
        else:
            dvl_uncertainty = 0.50

        if math.isfinite(self.mag_total_uT):
            magnetic_uncertainty = max(
                0.05,
                abs(self.mag_total_uT) * 0.01
            )
        else:
            magnetic_uncertainty = 0.50

        self.measurement_uncertainty = max(
            dvl_uncertainty,
            magnetic_uncertainty
        )

        # Save current sample for the next gradient calculation.
        if (
            math.isfinite(self.mag_total_uT)
            and math.isfinite(self.x)
            and math.isfinite(self.y)
        ):
            self.prev_mag_total_uT = self.mag_total_uT
            self.prev_mag_x = self.x
            self.prev_mag_y = self.y

        self.writer.writerow([

            timestamp,
            f'{elapsed:.3f}',

            # Position / geology
            self.clean(self.x),
            self.clean(self.y),
            self.clean(self.world_z),
            self.clean(self.depth),
            self.clean(self.dvl_standoff),

            # Magnetometer
            self.clean(self.mag_x_uT),
            self.clean(self.mag_y_uT),
            self.clean(self.mag_z_uT),
            self.clean(self.mag_total_uT),
            self.clean(self.mag_baseline_uT),
            self.clean(self.mag_anomaly_uT),
            self.clean(self.mag_gradient),

            # Acoustics
            self.clean(self.acoustic_amplitude),
            self.clean(self.acoustic_backscatter),
            self.clean(self.echo_time_ms),
            self.clean(self.signal_energy),
            self.clean(self.signal_rms),
            self.clean(self.peak_amplitude),
            self.clean(self.dominant_frequency_hz),
            self.clean(self.bandwidth_hz),
            self.clean(self.spectral_centroid),
            self.clean(self.spectral_entropy),
            self.clean(self.snr_db),

            # Geological / environment
            self.clean(self.sensor_angle_deg),
            self.clean(self.target_orientation_deg),
            self.clean(self.target_size),
            self.clean(self.target_distance_m),
            self.clean(self.water_temperature_C),
            self.clean(self.salinity_ppt),
            self.clean(self.pressure),

            # Material
            self.clean(self.material_density),
            self.clean(self.magnetic_susceptibility),
            self.clean(self.electrical_conductivity),
            self.clean(self.acoustic_impedance),
            self.clean(self.sound_speed),
            self.target_shape,

            # Noise
            self.clean(self.noise_level),
            self.clean(self.measurement_uncertainty),
            self.clean(self.sensor_noise),

            # Fusion
            self.clean(self.magnetic_score),
            self.clean(self.pi_em_response),
            self.clean(self.pi_em_score),
            self.clean(self.acoustic_score),
            self.clean(self.fusion_confidence),
            self.fusion_status,

            # AI
            self.clean(self.ai_magnetic_feature),
            self.clean(self.ai_pi_em_feature),
            self.clean(self.ai_acoustic_feature),
            self.clean(self.ai_standoff),
            self.clean(self.ai_prediction),
            self.clean(self.ai_raw_score),
            self.clean(self.ai_confidence),
            self.ai_status,

            self.phase
        ])

        self.file.flush()

    def generate_report(self, reason):

        if self.report_generated:
            return

        try:

            self.file.flush()

            report_script = os.path.join(
                os.path.dirname(
                    os.path.abspath(__file__)
                ),
                'generate_mission_report.py'
            )

            import subprocess

            result = subprocess.run(
                [
                    'python3',
                    report_script,
                    self.csv_path,
                    self.output_dir
                ],
                check=False,
                capture_output=True,
                text=True
            )

            if result.returncode == 0:

                self.report_generated = True

                self.get_logger().info(
                    f'FINAL REPORT GENERATED: {reason}'
                )

                for line in (
                    result.stdout
                    .strip()
                    .splitlines()
                ):

                    self.get_logger().info(
                        line
                    )

            else:

                self.get_logger().error(
                    'Mission report generation failed: '
                    +
                    result.stderr.strip()
                )

        except Exception as exc:

            self.get_logger().error(
                f'Mission report generation exception: {exc}'
            )


    # ==================================================
    # CLEAN VALUES
    # ==================================================

    @staticmethod
    def clean(value):

        try:

            value = float(value)

            if math.isfinite(value):
                return value

        except Exception:
            pass

        return ''

    # ==================================================
    # SHUTDOWN
    # ==================================================

    def destroy_node(self):

        try:

            if not self.report_generated:
                self.generate_report(
                    'LOGGER SHUTDOWN'
                )

            self.file.flush()
            self.file.close()

        except Exception:
            pass

        self.get_logger().info(
            f'Mission CSV saved: {self.csv_path}'
        )

        super().destroy_node()


def main(args=None):

    rclpy.init(args=args)

    node = MasterMissionLogger()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
