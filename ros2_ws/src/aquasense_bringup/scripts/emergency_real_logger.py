#!/usr/bin/env python3

import csv
import math
import os
import time
from datetime import datetime

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import MagneticField
from std_msgs.msg import Float32MultiArray
from holoocean_interfaces.msg import DVLSensorRange


OUTDIR = os.path.expanduser("~/AQUASENSE_DATA/mission_logs")
os.makedirs(OUTDIR, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
outfile = os.path.join(
    OUTDIR,
    f"aquasense_REAL_mission_{timestamp}.csv"
)

FIELDS = [
    "timestamp","elapsed_time_s","x_m","y_m","world_z_m","depth_m",
    "standoff_distance_m",
    "mag_x_uT","mag_y_uT","mag_z_uT","mag_total_uT",
    "mag_baseline_uT","mag_anomaly_uT","mag_gradient",
    "acoustic_amplitude","acoustic_backscatter","echo_time_ms",
    "signal_energy","signal_rms","peak_amplitude",
    "dominant_frequency_hz","bandwidth_hz","spectral_centroid",
    "spectral_entropy","snr_db",
    "sensor_angle_deg","target_orientation_deg","target_size",
    "target_distance_m","water_temperature_C","salinity_ppt","pressure",
    "material_density","magnetic_susceptibility",
    "electrical_conductivity","acoustic_impedance","sound_speed",
    "target_shape",
    "noise_level","measurement_uncertainty","sensor_noise",
    "magnetic_score","pi_em_response","pi_em_score",
    "acoustic_score","fusion_confidence","fusion_status",
    "ai_magnetic_feature","ai_pi_em_feature","ai_acoustic_feature",
    "ai_standoff_m","ai_prediction","ai_raw_score","ai_confidence",
    "mission_phase"
]


class RealLogger(Node):

    def __init__(self):
        super().__init__("aquasense_real_logger")

        self.start_time = time.time()

        self.x = float("nan")
        self.y = float("nan")
        self.world_z = float("nan")
        self.depth = float("nan")

        self.dvl = float("nan")
        self.mag_x = float("nan")
        self.mag_y = float("nan")
        self.mag_z = float("nan")
        self.mag_total = float("nan")

        self.acoustic = [float("nan")] * 12
        self.fusion = [float("nan")] * 8
        self.ai = [float("nan")] * 7

        self.prev_mag = float("nan")
        self.prev_x = float("nan")
        self.prev_y = float("nan")
        self.mag_gradient = float("nan")

        self.last_fusion = 0.0
        self.last_ai = 0.0

        self.csv = open(outfile, "w", newline="")
        self.writer = csv.DictWriter(
            self.csv,
            fieldnames=FIELDS
        )
        self.writer.writeheader()
        self.csv.flush()

        self.create_subscription(
            PoseWithCovarianceStamped,
            "/holoocean/auv0/LocationSensor",
            self.location_cb,
            20
        )

        self.create_subscription(
            Odometry,
            "/holoocean/auv0/DepthSensor",
            self.depth_cb,
            20
        )

        self.create_subscription(
            DVLSensorRange,
            "/holoocean/auv0/DVLSensorRange",
            self.dvl_cb,
            20
        )

        self.create_subscription(
            MagneticField,
            "/aquasense/magnetometer",
            self.mag_cb,
            20
        )

        self.create_subscription(
            Float32MultiArray,
            "/aquasense/acoustic",
            self.acoustic_cb,
            20
        )

        self.create_subscription(
            Float32MultiArray,
            "/aquasense/fused_data",
            self.fusion_cb,
            20
        )

        self.create_subscription(
            Float32MultiArray,
            "/aquasense/ai_detection",
            self.ai_cb,
            20
        )

        self.timer = self.create_timer(
            0.1,
            self.write_row
        )

        self.get_logger().info(
            "=================================================="
        )
        self.get_logger().info(
            "AQUASENSE REAL CSV LOGGER"
        )
        self.get_logger().info(
            f"FILE: {outfile}"
        )
        self.get_logger().info(
            "REAL POSITION: HoloOcean LocationSensor"
        )
        self.get_logger().info(
            "REAL DEPTH: HoloOcean DepthSensor"
        )
        self.get_logger().info(
            "REAL STANDOFF: HoloOcean DVL"
        )
        self.get_logger().info(
            "LOGGING AT 10 Hz"
        )
        self.get_logger().info(
            "=================================================="
        )

    def location_cb(self, msg):
        p = msg.pose.pose.position
        self.x = float(p.x)
        self.y = float(p.y)
        self.world_z = float(p.z)

        if math.isfinite(self.world_z):
            self.depth = max(0.0, -self.world_z)

    def depth_cb(self, msg):
        z = float(msg.pose.pose.position.z)
        if math.isfinite(z):
            self.depth = max(0.0, -z)

    def dvl_cb(self, msg):
        try:
            values = [
                float(v)
                for v in msg.range[:4]
                if math.isfinite(float(v)) and float(v) > 0.05
            ]

            if values:
                self.dvl = min(values) * math.cos(
                    math.radians(22.5)
                )
        except Exception:
            pass

    def mag_cb(self, msg):
        self.mag_x = float(msg.magnetic_field.x) * 1e6
        self.mag_y = float(msg.magnetic_field.y) * 1e6
        self.mag_z = float(msg.magnetic_field.z) * 1e6

        self.mag_total = math.sqrt(
            self.mag_x**2 +
            self.mag_y**2 +
            self.mag_z**2
        )

        if (
            math.isfinite(self.mag_total)
            and math.isfinite(self.prev_mag)
            and math.isfinite(self.x)
            and math.isfinite(self.y)
            and math.isfinite(self.prev_x)
            and math.isfinite(self.prev_y)
        ):
            d = math.hypot(
                self.x - self.prev_x,
                self.y - self.prev_y
            )

            if d > 0.01:
                self.mag_gradient = (
                    abs(self.mag_total - self.prev_mag) / d
                )

        self.prev_mag = self.mag_total
        self.prev_x = self.x
        self.prev_y = self.y

    def acoustic_cb(self, msg):
        if len(msg.data) >= 12:
            self.acoustic = [
                float(v) for v in msg.data[:12]
            ]

    def fusion_cb(self, msg):
        if len(msg.data) >= 8:
            self.fusion = [
                float(v) for v in msg.data[:8]
            ]
            self.last_fusion = time.time()

    def ai_cb(self, msg):
        if len(msg.data) >= 7:
            self.ai = [
                float(v) for v in msg.data[:7]
            ]
            self.last_ai = time.time()

    def write_row(self):

        now = time.time()
        elapsed = now - self.start_time

        mag_baseline = 47.0
        mag_anomaly = (
            self.mag_total - mag_baseline
            if math.isfinite(self.mag_total)
            else float("nan")
        )

        if math.isfinite(self.mag_total):
            sensor_noise = abs(mag_anomaly) * 0.02
            noise_level = sensor_noise
            magnetic_uncertainty = max(
                0.05,
                abs(self.mag_total) * 0.01
            )
        else:
            sensor_noise = float("nan")
            noise_level = float("nan")
            magnetic_uncertainty = 0.50

        dvl_uncertainty = (
            0.10
            if math.isfinite(self.dvl)
            else 0.50
        )

        measurement_uncertainty = max(
            dvl_uncertainty,
            magnetic_uncertainty
        )

        a = self.acoustic
        f = self.fusion
        ai = self.ai

        if math.isfinite(self.depth):
            pressure = 0.101325 + 0.0100 * self.depth
        else:
            pressure = float("nan")

        row = {
            "timestamp": datetime.now().isoformat(),
            "elapsed_time_s": elapsed,
            "x_m": self.x,
            "y_m": self.y,
            "world_z_m": self.world_z,
            "depth_m": self.depth,
            "standoff_distance_m": self.dvl,

            "mag_x_uT": self.mag_x,
            "mag_y_uT": self.mag_y,
            "mag_z_uT": self.mag_z,
            "mag_total_uT": self.mag_total,
            "mag_baseline_uT": mag_baseline,
            "mag_anomaly_uT": mag_anomaly,
            "mag_gradient": self.mag_gradient,

            "acoustic_amplitude": a[2],
            "acoustic_backscatter": a[1],
            "echo_time_ms": a[3],
            "signal_energy": a[4],
            "signal_rms": a[5],
            "peak_amplitude": a[6],
            "dominant_frequency_hz": a[7],
            "bandwidth_hz": a[8],
            "spectral_centroid": a[9],
            "spectral_entropy": a[10],
            "snr_db": a[11],

            "sensor_angle_deg": 0.0,
            "target_orientation_deg": 0.0,
            "target_size": 2.0,
            "target_distance_m": float("nan"),
            "water_temperature_C": 25.0,
            "salinity_ppt": 35.0,
            "pressure": pressure,

            "material_density": 7800.0,
            "magnetic_susceptibility": 0.002,
            "electrical_conductivity": 1.0e6,
            "acoustic_impedance": 39.0,
            "sound_speed": 1500.0,
            "target_shape": "CYLINDER",

            "noise_level": noise_level,
            "measurement_uncertainty": measurement_uncertainty,
            "sensor_noise": sensor_noise,

            "magnetic_score": f[1],
            "pi_em_response": f[2],
            "pi_em_score": f[3],
            "acoustic_score": f[6],
            "fusion_confidence": f[7],
            "fusion_status": (
                "NORMAL"
                if not math.isfinite(f[7])
                else (
                    "NORMAL"
                    if f[7] < 0.25
                    else (
                        "POSSIBLE ANOMALY"
                        if f[7] < 0.60
                        else "HIGH-CONFIDENCE TARGET"
                    )
                )
            ),

            "ai_magnetic_feature": ai[0],
            "ai_pi_em_feature": ai[1],
            "ai_acoustic_feature": ai[2],
            "ai_standoff_m": ai[3],
            "ai_prediction": ai[4],
            "ai_raw_score": ai[5],
            "ai_confidence": ai[6],

            "mission_phase": "REAL_LOGGING"
        }

        self.writer.writerow(row)
        self.csv.flush()

        if int(elapsed * 10) % 50 == 0:
            self.get_logger().info(
                f"ROWS LOGGED | "
                f"X={self.x:.2f} "
                f"Y={self.y:.2f} "
                f"DEPTH={self.depth:.2f} "
                f"DVL={self.dvl:.2f}"
            )

    def destroy_node(self):
        try:
            self.csv.flush()
            self.csv.close()
            self.get_logger().info(
                f"CSV SAVED: {outfile}"
            )
        except Exception:
            pass
        super().destroy_node()


def main():
    rclpy.init()
    node = RealLogger()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
