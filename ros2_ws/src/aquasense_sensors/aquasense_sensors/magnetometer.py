#!/usr/bin/env python3

import math
import random

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import MagneticField
from std_msgs.msg import Float32MultiArray


class MagnetometerNode(Node):

    def __init__(self):

        super().__init__('magnetometer_node')

        self.publisher_ = self.create_publisher(
            MagneticField,
            '/aquasense/magnetometer',
            10
        )

        self.position_subscription = self.create_subscription(
            Float32MultiArray,
            '/aquasense/position',
            self.position_callback,
            10
        )

        self.x = 0.0
        self.y = 0.0
        self.depth = 0.0

        self.timer = self.create_timer(
            0.1,
            self.publish_magnetic_field
        )

        self.get_logger().info(
            'AQUASENSE Magnetometer Node Started'
        )


    def position_callback(self, msg):

        if len(msg.data) >= 3:

            self.x = msg.data[0]
            self.y = msg.data[1]
            self.depth = msg.data[2]


    def publish_magnetic_field(self):

        msg = MagneticField()

        msg.header.stamp = (
            self.get_clock().now().to_msg()
        )

        msg.header.frame_id = (
            'magnetometer_link'
        )

        # =====================================
        # NORMAL EARTH MAGNETIC FIELD
        # =====================================

        bx = 25e-6
        by = -5e-6
        bz = 40e-6


        # =====================================
        # COMMON AQUASENSE TARGET LOCATION
        # =====================================

        target_x = 24.0
        target_y = 0.0


        distance = math.sqrt(

            (self.x - target_x) ** 2
            +
            (self.y - target_y) ** 2
        )


        # =====================================
        # MAGNETIC TARGET ANOMALY
        # =====================================

        anomaly = 0.0

        if distance < 8.0:

            anomaly_strength = (

                35e-6
                *
                math.exp(
                    -(distance ** 2)
                    /
                    12.0
                )
            )

            anomaly = anomaly_strength


        # =====================================
        # SENSOR NOISE
        # =====================================

        noise = 0.5e-6


        # =====================================
        # MAGNETIC FIELD OUTPUT
        # =====================================

        msg.magnetic_field.x = (

            bx
            +
            anomaly
            +
            random.uniform(
                -noise,
                noise
            )
        )

        msg.magnetic_field.y = (

            by
            +
            anomaly * 0.30
            +
            random.uniform(
                -noise,
                noise
            )
        )

        msg.magnetic_field.z = (

            bz
            +
            anomaly * 0.50
            +
            random.uniform(
                -noise,
                noise
            )
        )


        self.publisher_.publish(
            msg
        )


def main(args=None):

    rclpy.init(args=args)

    node = MagnetometerNode()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == '__main__':

    main()
