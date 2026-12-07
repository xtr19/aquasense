#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32MultiArray, String

import matplotlib.pyplot as plt
from collections import deque


class AquaSenseDashboard(Node):

    def __init__(self):
        super().__init__('aquasense_dashboard')

        self.max_points = 600

        # ============================================================
        # TIME-SERIES DATA
        # ============================================================

        self.time_data = deque(maxlen=self.max_points)

        self.magnetic_score = deque(maxlen=self.max_points)
        self.em_score = deque(maxlen=self.max_points)
        self.acoustic_score = deque(maxlen=self.max_points)

        self.fusion_confidence = deque(maxlen=self.max_points)
        self.ai_confidence = deque(maxlen=self.max_points)

        self.x_data = deque(maxlen=self.max_points)
        self.y_data = deque(maxlen=self.max_points)

        # ============================================================
        # LIVE VALUES
        # ============================================================

        self.start_time = None

        self.magnetic_field = 0.0
        self.magnetic_score_value = 0.0

        self.pi_em_response = 0.0
        self.pi_em_score_value = 0.0

        self.acoustic_backscatter = 0.0
        self.acoustic_score_value = 0.0

        self.standoff_distance = 0.0

        self.fusion_confidence_value = 0.0
        self.ai_confidence_value = 0.0

        self.fusion_status = "WAITING"
        self.ai_status = "WAITING"

        self.ai_prediction = 1
        self.ai_raw_score = 0.0

        self.vehicle_x = 0.0
        self.vehicle_y = 0.0
        self.vehicle_depth = 0.0

        # ============================================================
        # ROS SUBSCRIBERS
        # ============================================================

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/fused_data',
            self.fused_callback,
            10
        )

        self.create_subscription(
            String,
            '/aquasense/status',
            self.fusion_status_callback,
            10
        )

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/ai_detection',
            self.ai_callback,
            10
        )

        self.create_subscription(
            String,
            '/aquasense/ai_status',
            self.ai_status_callback,
            10
        )

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/position',
            self.position_callback,
            10
        )

        # ============================================================
        # FIGURE
        # ============================================================

        plt.ion()

        self.fig = plt.figure(
            figsize=(15, 9),
            num="AQUASENSE Live Mission Dashboard"
        )

        try:
            self.fig.canvas.manager.set_window_title(
                "AQUASENSE - Live Mission Dashboard"
            )
        except Exception:
            pass

        self.fig.suptitle(
            "AQUASENSE — AUTONOMOUS UNDERWATER TARGET DETECTION",
            fontsize=18,
            fontweight="bold"
        )

        # ============================================================
        # FOUR PANELS
        # ============================================================

        self.ax_sensor = self.fig.add_subplot(2, 2, 1)
        self.ax_conf = self.fig.add_subplot(2, 2, 2)
        self.ax_map = self.fig.add_subplot(2, 2, 3)
        self.ax_status = self.fig.add_subplot(2, 2, 4)

        # ============================================================
        # SENSOR PANEL
        # ============================================================

        self.ax_sensor.set_title(
            "Live Sensor Anomaly Scores",
            fontsize=13,
            fontweight="bold"
        )

        self.ax_sensor.set_xlabel("Mission Time (s)")
        self.ax_sensor.set_ylabel("Normalized Sensor Score")
        self.ax_sensor.set_ylim(-0.05, 1.05)
        self.ax_sensor.grid(True, alpha=0.3)

        self.sensor_magnetic_line, = self.ax_sensor.plot(
            [], [],
            linewidth=2,
            label="Magnetometer"
        )

        self.sensor_em_line, = self.ax_sensor.plot(
            [], [],
            linewidth=2,
            label="PI-EM"
        )

        self.sensor_acoustic_line, = self.ax_sensor.plot(
            [], [],
            linewidth=2,
            label="Acoustic"
        )

        self.ax_sensor.legend(
            loc="upper left",
            fontsize=9
        )

        # ============================================================
        # CONFIDENCE PANEL
        # ============================================================

        self.ax_conf.set_title(
            "Fusion + AI Confidence",
            fontsize=13,
            fontweight="bold"
        )

        self.ax_conf.set_xlabel("Mission Time (s)")
        self.ax_conf.set_ylabel("Confidence")
        self.ax_conf.set_ylim(-0.05, 1.05)
        self.ax_conf.grid(True, alpha=0.3)

        self.fusion_line, = self.ax_conf.plot(
            [], [],
            linewidth=2.5,
            label="Fusion Confidence"
        )

        self.ai_line, = self.ax_conf.plot(
            [], [],
            linewidth=2.5,
            label="AI Confidence"
        )

        self.ax_conf.legend(
            loc="upper left",
            fontsize=9
        )

        # ============================================================
        # TRAJECTORY PANEL
        # ============================================================

        self.ax_map.set_title(
            "AUV Survey Trajectory",
            fontsize=13,
            fontweight="bold"
        )

        self.ax_map.set_xlabel("X Position (m)")
        self.ax_map.set_ylabel("Y Position (m)")
        self.ax_map.grid(True, alpha=0.3)
        self.ax_map.set_aspect("equal", adjustable="datalim")

        self.trajectory_line, = self.ax_map.plot(
            [],
            [],
            linewidth=2,
            label="AUV Trajectory"
        )

        self.vehicle_point, = self.ax_map.plot(
            [],
            [],
            marker="o",
            markersize=9,
            label="AUV"
        )

        self.ax_map.legend(
            loc="upper left",
            fontsize=9
        )

        # ============================================================
        # STATUS PANEL
        # ============================================================

        self.ax_status.axis("off")

        self.ax_status.text(
            0.5,
            0.96,
            "SYSTEM STATUS",
            transform=self.ax_status.transAxes,
            ha="center",
            va="center",
            fontsize=16,
            fontweight="bold"
        )

        self.fusion_status_text = self.ax_status.text(
            0.05,
            0.85,
            "FUSION: WAITING",
            transform=self.ax_status.transAxes,
            fontsize=13,
            fontweight="bold"
        )

        self.ai_status_text = self.ax_status.text(
            0.05,
            0.77,
            "AI: WAITING",
            transform=self.ax_status.transAxes,
            fontsize=13,
            fontweight="bold"
        )

        # Sensor block
        self.sensor_text = self.ax_status.text(
            0.05,
            0.64,
            "",
            transform=self.ax_status.transAxes,
            fontsize=9.5,
            family="monospace",
            verticalalignment="top"
        )

        # Vehicle block
        self.vehicle_text = self.ax_status.text(
            0.55,
            0.64,
            "",
            transform=self.ax_status.transAxes,
            fontsize=9.5,
            family="monospace",
            verticalalignment="top"
        )

        # Alert
        self.alert_text = self.ax_status.text(
            0.5,
            0.08,
            "SYSTEM INITIALIZING",
            transform=self.ax_status.transAxes,
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold"
        )

        self.fig.subplots_adjust(
            left=0.06,
            right=0.97,
            top=0.91,
            bottom=0.08,
            wspace=0.12,
            hspace=0.24
        )

        self.get_logger().info(
            "AQUASENSE LIVE MISSION DASHBOARD STARTED"
        )

    # ================================================================
    # FUSED DATA
    # ================================================================

    def fused_callback(self, msg):

        if len(msg.data) < 8:
            return

        self.magnetic_field = float(msg.data[0])
        self.magnetic_score_value = float(msg.data[1])

        self.pi_em_response = float(msg.data[2])
        self.pi_em_score_value = float(msg.data[3])

        self.standoff_distance = float(msg.data[4])

        self.acoustic_backscatter = float(msg.data[5])
        self.acoustic_score_value = float(msg.data[6])

        self.fusion_confidence_value = float(msg.data[7])

        now = self.get_clock().now().nanoseconds / 1e9

        if self.start_time is None:
            self.start_time = now

        mission_time = now - self.start_time

        self.time_data.append(mission_time)

        self.magnetic_score.append(
            self.magnetic_score_value
        )

        self.em_score.append(
            self.pi_em_score_value
        )

        self.acoustic_score.append(
            self.acoustic_score_value
        )

        self.fusion_confidence.append(
            self.fusion_confidence_value
        )

    # ================================================================
    # AI DATA
    # ================================================================

    def ai_callback(self, msg):

        if len(msg.data) < 7:
            return

        self.ai_prediction = int(msg.data[4])
        self.ai_raw_score = float(msg.data[5])
        self.ai_confidence_value = float(msg.data[6])

        self.ai_confidence.append(
            self.ai_confidence_value
        )

    # ================================================================
    # STATUS
    # ================================================================

    def fusion_status_callback(self, msg):

        self.fusion_status = msg.data

    def ai_status_callback(self, msg):

        self.ai_status = msg.data

    # ================================================================
    # POSITION
    # ================================================================

    def position_callback(self, msg):

        if len(msg.data) < 3:
            return

        self.vehicle_x = float(msg.data[0])
        self.vehicle_y = float(msg.data[1])
        self.vehicle_depth = float(msg.data[2])

        self.x_data.append(self.vehicle_x)
        self.y_data.append(self.vehicle_y)

    # ================================================================
    # STATUS LEVEL
    # ================================================================

    def status_level(self, status):

        s = status.upper()

        if "HIGH" in s:
            return 3

        if "MEDIUM" in s or "POSSIBLE" in s:
            return 2

        if "LOW" in s:
            return 1

        return 0

    # ================================================================
    # UPDATE GUI
    # ================================================================

    def update_plot(self):

        # ------------------------------------------------------------
        # SENSOR GRAPHS
        # ------------------------------------------------------------

        if len(self.time_data) > 0:

            t = list(self.time_data)

            self.sensor_magnetic_line.set_data(
                t,
                list(self.magnetic_score)
            )

            self.sensor_em_line.set_data(
                t,
                list(self.em_score)
            )

            self.sensor_acoustic_line.set_data(
                t,
                list(self.acoustic_score)
            )

            self.fusion_line.set_data(
                t[:len(self.fusion_confidence)],
                list(self.fusion_confidence)
            )

            self.ai_line.set_data(
                t[:len(self.ai_confidence)],
                list(self.ai_confidence)
            )

            right = max(120, t[-1] + 2)

            self.ax_sensor.set_xlim(
                max(0, t[-1] - 120),
                right
            )

            self.ax_conf.set_xlim(
                max(0, t[-1] - 120),
                right
            )

        # ------------------------------------------------------------
        # TRAJECTORY
        # ------------------------------------------------------------

        if len(self.x_data) > 0:

            x = list(self.x_data)
            y = list(self.y_data)

            self.trajectory_line.set_data(x, y)

            self.vehicle_point.set_data(
                [self.vehicle_x],
                [self.vehicle_y]
            )

            xmin = min(x)
            xmax = max(x)
            ymin = min(y)
            ymax = max(y)

            if xmax - xmin < 5:
                xmax = xmin + 5

            if ymax - ymin < 5:
                ymax = ymin + 5

            self.ax_map.set_xlim(
                xmin - 2,
                xmax + 2
            )

            self.ax_map.set_ylim(
                ymin - 2,
                ymax + 2
            )

        # ------------------------------------------------------------
        # STATUS
        # ------------------------------------------------------------

        self.fusion_status_text.set_text(
            f"FUSION: {self.fusion_status}"
        )

        self.ai_status_text.set_text(
            f"AI: {self.ai_status}"
        )

        # ------------------------------------------------------------
        # SENSOR INFORMATION
        # ------------------------------------------------------------

        self.sensor_text.set_text(
            "LIVE SENSOR DATA\n"
            "────────────────────────\n"
            f"Magnetic Field : {self.magnetic_field:7.2f} µT\n"
            f"Magnetic Score : {self.magnetic_score_value:7.3f}\n"
            f"PI-EM Response : {self.pi_em_response:7.4f}\n"
            f"PI-EM Score    : {self.pi_em_score_value:7.3f}\n"
            f"Acoustic       : {self.acoustic_backscatter:7.4f}\n"
            f"Acoustic Score : {self.acoustic_score_value:7.3f}\n"
            f"Standoff       : {self.standoff_distance:7.3f} m"
        )

        # ------------------------------------------------------------
        # VEHICLE INFORMATION
        # ------------------------------------------------------------

        self.vehicle_text.set_text(
            "AUV STATE\n"
            "────────────────────────\n"
            f"X Position     : {self.vehicle_x:7.2f} m\n"
            f"Y Position     : {self.vehicle_y:7.2f} m\n"
            f"Depth          : {self.vehicle_depth:7.2f} m\n"
            f"Fusion Conf.   : {self.fusion_confidence_value * 100:6.1f}%\n"
            f"AI Confidence  : {self.ai_confidence_value * 100:6.1f}%\n"
            f"AI Prediction  : {self.ai_prediction}\n"
            f"AI Raw Score   : {self.ai_raw_score:7.3f}"
        )

        # ------------------------------------------------------------
        # ALERT
        # ------------------------------------------------------------

        fusion_level = self.status_level(
            self.fusion_status
        )

        ai_level = self.status_level(
            self.ai_status
        )

        if fusion_level >= 3 or ai_level >= 3:

            self.alert_text.set_text(
                "⚠  HIGH-CONFIDENCE TARGET DETECTED"
            )

        elif fusion_level >= 2 or ai_level >= 2:

            self.alert_text.set_text(
                "⚠  POSSIBLE ANOMALY DETECTED"
            )

        elif fusion_level >= 1 or ai_level >= 1:

            self.alert_text.set_text(
                "LOW-LEVEL ANOMALY"
            )

        else:

            self.alert_text.set_text(
                "✓  SEAFLOOR NORMAL"
            )

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


def main(args=None):

    rclpy.init(args=args)

    node = AquaSenseDashboard()

    try:

        while (
            rclpy.ok()
            and plt.fignum_exists(node.fig.number)
        ):

            rclpy.spin_once(
                node,
                timeout_sec=0.01
            )

            node.update_plot()

            plt.pause(0.05)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

        plt.close("all")


if __name__ == "__main__":
    main()
