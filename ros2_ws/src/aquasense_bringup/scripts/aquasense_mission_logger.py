#!/usr/bin/env python3

import csv
import os
from datetime import datetime

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import MagneticField
from std_msgs.msg import Float32MultiArray, String


class MissionLogger(Node):

    def __init__(self):

        super().__init__(
            'aquasense_mission_logger'
        )

        out = os.path.expanduser(
            '~/AQUASENSE_DATA'
        )

        os.makedirs(
            out,
            exist_ok=True
        )

        stamp = datetime.now().strftime(
            '%Y%m%d_%H%M%S'
        )

        self.path = os.path.join(
            out,
            f'aquasense_mission_{stamp}.csv'
        )

        self.file = open(
            self.path,
            'w',
            newline=''
        )

        self.writer = csv.writer(
            self.file
        )

        self.writer.writerow([
            'timestamp',
            'x_m',
            'y_m',
            'depth_m',
            'heading_rad',
            'world_z_m',
            'magnetic_uT',
            'pi_em',
            'standoff_m',
            'acoustic',
            'fusion_confidence',
            'ai_prediction',
            'ai_raw_score',
            'ai_confidence',
            'status'
        ])

        self.position = [0.0] * 5
        self.mag = 0.0
        self.em = 0.0
        self.standoff = 0.0
        self.acoustic = 0.0
        self.fusion = 0.0
        self.ai_prediction = 0.0
        self.ai_raw = 0.0
        self.ai_conf = 0.0
        self.status = 'WAITING'

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/position',
            self.position_cb,
            20
        )

        self.create_subscription(
            MagneticField,
            '/aquasense/magnetometer',
            self.mag_cb,
            20
        )

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/pi_em',
            self.em_cb,
            20
        )

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/acoustic',
            self.acoustic_cb,
            20
        )

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/fused_data',
            self.fused_cb,
            20
        )

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/ai_detection',
            self.ai_cb,
            20
        )

        self.create_subscription(
            String,
            '/aquasense/status',
            self.status_cb,
            20
        )

        self.create_timer(
            0.2,
            self.write_row
        )

        self.get_logger().info(
            f'FULL TELEMETRY CSV: {self.path}'
        )

    def position_cb(self, msg):
        if len(msg.data) >= 5:
            self.position = [
                float(v)
                for v in msg.data[:5]
            ]

    def mag_cb(self, msg):

        m = msg.magnetic_field

        self.mag = (
            (
                m.x*m.x +
                m.y*m.y +
                m.z*m.z
            ) ** 0.5
        ) * 1e6

    def em_cb(self, msg):

        if msg.data:
            self.em = float(
                msg.data[-1]
            )

    def acoustic_cb(self, msg):

        if len(msg.data) >= 2:
            self.standoff = float(
                msg.data[0]
            )

            self.acoustic = float(
                msg.data[1]
            )

    def fused_cb(self, msg):

        if len(msg.data) >= 8:
            self.fusion = float(
                msg.data[7]
            )

    def ai_cb(self, msg):

        if len(msg.data) >= 7:

            self.ai_prediction = float(
                msg.data[4]
            )

            self.ai_raw = float(
                msg.data[5]
            )

            self.ai_conf = float(
                msg.data[6]
            )

    def status_cb(self, msg):
        self.status = msg.data

    def write_row(self):

        self.writer.writerow([
            datetime.now().isoformat(),
            *self.position,
            self.mag,
            self.em,
            self.standoff,
            self.acoustic,
            self.fusion,
            self.ai_prediction,
            self.ai_raw,
            self.ai_conf,
            self.status
        ])

        self.file.flush()

    def destroy_node(self):

        try:
            self.file.close()
        except Exception:
            pass

        super().destroy_node()


def main():

    rclpy.init()

    node = MissionLogger()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()

    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
