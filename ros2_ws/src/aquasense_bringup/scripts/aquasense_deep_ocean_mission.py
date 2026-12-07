#!/usr/bin/env python3

import math
import time
import csv
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


AREA_X = 3000.0
AREA_Y = 3000.0
MISSION_DEPTH = 1000.0
STANDOFF = 3.0

START_X = -1500.0
START_Y = -1500.0

LINE_SPACING = 30.0
SURVEY_SPEED = 4.0

CSV_DIR = Path.home() / "aquasense_ws" / "data"


class DeepOceanMission(Node):

    def __init__(self):
        super().__init__("aquasense_deep_ocean_mission")

        self.pub = self.create_publisher(
            Float32MultiArray,
            "/aquasense/mission_command",
            10
        )

        self.start_time = time.time()
        self.last_time = self.start_time

        self.x = START_X
        self.y = START_Y
        self.z = -1.0

        self.depth = 1.0
        self.heading = 0.0

        self.state = "DESCENT"

        self.line = 0
        self.direction = 1

        self.csv_path = CSV_DIR / (
            "aquasense_deep_ocean_mission_"
            + time.strftime("%Y%m%d_%H%M%S")
            + ".csv"
        )

        self.csv = open(self.csv_path, "w", newline="")
        self.writer = csv.writer(self.csv)

        self.writer.writerow([
            "timestamp",
            "mission_time_s",
            "state",
            "x_m",
            "y_m",
            "z_m",
            "depth_m",
            "terrain_depth_m",
            "seafloor_range_m",
            "standoff_m",
            "heading_deg",
            "vx_mps",
            "vy_mps",
            "vz_mps",
            "survey_line",
            "area_x_m",
            "area_y_m",
            "area_percent"
        ])

        self.timer = self.create_timer(0.1, self.update)

        self.get_logger().info(
            "AQUASENSE DEEP OCEAN MISSION STARTED"
        )
        self.get_logger().info(
            f"AREA = {AREA_X}m x {AREA_Y}m"
        )
        self.get_logger().info(
            f"MISSION DEPTH = {MISSION_DEPTH}m"
        )
        self.get_logger().info(
            f"STANDOFF = {STANDOFF}m"
        )
        self.get_logger().info(
            f"CSV = {self.csv_path}"
        )

    # ------------------------------------------------------------
    # PROCEDURAL BATHYMETRY
    # This is TERRAIN ONLY.
    # Sensor anomalies never modify terrain Z.
    # ------------------------------------------------------------
    def terrain_depth(self, x, y):

        base = 1000.0

        large_hill = 180.0 * math.exp(
            -(
                ((x + 500.0) / 500.0) ** 2
                + ((y - 300.0) / 650.0) ** 2
            )
        )

        ridge = 90.0 * math.exp(
            -((y + 650.0) / 220.0) ** 2
        ) * (
            0.5 + 0.5 * math.cos(x / 180.0)
        )

        trench = -140.0 * math.exp(
            -(
                ((x - 650.0) / 600.0) ** 2
                + ((y + 500.0) / 350.0) ** 2
            )
        )

        small_hills = (
            35.0 * math.sin(x / 130.0)
            * math.cos(y / 170.0)
            + 20.0 * math.sin((x + y) / 240.0)
        )

        return base + large_hill + ridge + trench + small_hills

    def publish_command(self):

        msg = Float32MultiArray()

        msg.data = [
            float(self.x),
            float(self.y),
            float(self.depth),
            float(self.heading),
            float(STANDOFF),
            float(AREA_X),
            float(AREA_Y),
            float(MISSION_DEPTH),
        ]

        self.pub.publish(msg)

    def update(self):

        now = time.time()
        dt = min(now - self.last_time, 0.2)
        self.last_time = now

        mission_time = now - self.start_time

        # --------------------------------------------------------
        # DESCENT
        # --------------------------------------------------------
        if self.state == "DESCENT":

            descent_rate = 25.0

            self.depth += descent_rate * dt

            if self.depth >= MISSION_DEPTH - 3.0:
                self.depth = MISSION_DEPTH - 3.0
                self.state = "TRANSIT"

                self.get_logger().info(
                    "Reached deep-water survey altitude."
                )

        # --------------------------------------------------------
        # MOVE TO SURVEY START
        # --------------------------------------------------------
        elif self.state == "TRANSIT":

            tx = START_X
            ty = START_Y

            dx = tx - self.x
            dy = ty - self.y

            d = math.hypot(dx, dy)

            if d < 2.0:
                self.state = "SURVEY"
                self.line = 0
                self.direction = 1

                self.get_logger().info(
                    "STARTING 3000m x 3000m LAWNMOWER SURVEY"
                )

            else:

                step = min(SURVEY_SPEED * dt, d)

                self.x += dx / d * step
                self.y += dy / d * step

                self.heading = math.atan2(dy, dx)

        # --------------------------------------------------------
        # LAWN-MOWER SURVEY
        # --------------------------------------------------------
        elif self.state == "SURVEY":

            left = -AREA_X / 2.0
            right = AREA_X / 2.0
            bottom = -AREA_Y / 2.0
            top = AREA_Y / 2.0

            self.x += (
                self.direction
                * SURVEY_SPEED
                * dt
            )

            self.heading = (
                0.0 if self.direction > 0 else math.pi
            )

            reached_edge = (
                self.x >= right
                if self.direction > 0
                else self.x <= left
            )

            if reached_edge:

                self.x = right if self.direction > 0 else left

                self.line += 1

                self.y += LINE_SPACING

                self.direction *= -1

                if self.y > top:

                    self.state = "COMPLETE"

                    self.get_logger().info(
                        "================================================"
                    )
                    self.get_logger().info(
                        "3000m x 3000m SURVEY COMPLETE"
                    )
                    self.get_logger().info(
                        f"CSV SAVED: {self.csv_path}"
                    )
                    self.get_logger().info(
                        "================================================"
                    )

        # --------------------------------------------------------
        # COMPLETE
        # --------------------------------------------------------
        elif self.state == "COMPLETE":

            self.publish_command()
            return

        self.z = -self.depth

        terrain = self.terrain_depth(
            self.x,
            self.y
        )

        # Sensor position is 3m above terrain
        sensor_depth = terrain - STANDOFF

        # For the virtual mission, keep sensor altitude exact.
        self.depth = sensor_depth

        terrain_range = STANDOFF

        vx = (
            self.direction * SURVEY_SPEED
            if self.state == "SURVEY"
            else 0.0
        )

        vy = 0.0
        vz = 0.0

        area_percent = (
            max(0.0, min(100.0,
                ((self.x + AREA_X / 2.0) / AREA_X)
                * 100.0
            ))
        )

        self.writer.writerow([
            time.time(),
            f"{mission_time:.3f}",
            self.state,
            f"{self.x:.3f}",
            f"{self.y:.3f}",
            f"{self.z:.3f}",
            f"{self.depth:.3f}",
            f"{terrain:.3f}",
            f"{terrain_range:.3f}",
            f"{STANDOFF:.3f}",
            f"{math.degrees(self.heading):.3f}",
            f"{vx:.3f}",
            f"{vy:.3f}",
            f"{vz:.3f}",
            self.line,
            AREA_X,
            AREA_Y,
            f"{area_percent:.3f}"
        ])

        self.csv.flush()

        self.publish_command()


def main():

    rclpy.init()

    node = DeepOceanMission()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.csv.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
