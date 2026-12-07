#!/usr/bin/env python3

import math

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32MultiArray


class AquaSenseVehicleSimulator(Node):

    def __init__(self):

        super().__init__('aquasense_vehicle_node')

        # Mission time
        self.start_time = self.get_clock().now()

        # Vehicle state
        self.x = 0.0
        self.y = 0.0
        self.depth = 0.0

        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0

        self.heading = 0.0

        # Publisher
        self.position_publisher = self.create_publisher(
            Float32MultiArray,
            '/aquasense/position',
            10
        )

        self.velocity_publisher = self.create_publisher(
            Float32MultiArray,
            '/aquasense/velocity',
            10
        )

        # Update at 10 Hz
        self.timer = self.create_timer(
            0.1,
            self.update_vehicle
        )

        self.get_logger().info(
            'AQUASENSE Vehicle Simulator Started'
        )

        self.get_logger().info(
            'Mission: DESCEND -> SCAN SEAFLOOR'
        )


    def update_vehicle(self):

        now = self.get_clock().now()

        elapsed = (
            now - self.start_time
        ).nanoseconds / 1e9

        # =====================================
        # MISSION PHASE 1: DESCENT
        # =====================================

        if elapsed < 20.0:

            self.x = 0.0
            self.y = 0.0

            self.depth = elapsed * 0.5

            self.vx = 0.0
            self.vy = 0.0
            self.vz = 0.5

            self.heading = 0.0

            phase = 'DESCENDING'

        # =====================================
        # MISSION PHASE 2: FORWARD SCAN
        # =====================================

        else:

            scan_time = elapsed - 20.0

            self.depth = 10.0

            self.x = scan_time * 0.4

            self.y = (
                2.0 *
                math.sin(
                    scan_time * 0.15
                )
            )

            self.vx = 0.4

            self.vy = (
                0.3 *
                math.cos(
                    scan_time * 0.15
                )
            )

            self.vz = 0.0

            self.heading = math.atan2(
                self.vy,
                self.vx
            )

            phase = 'SEAFLOOR SCANNING'

        # =====================================
        # Publish Position
        # =====================================

        position_msg = Float32MultiArray()

        position_msg.data = [
            float(self.x),
            float(self.y),
            float(self.depth),
            float(self.heading)
        ]

        self.position_publisher.publish(
            position_msg
        )

        # =====================================
        # Publish Velocity
        # =====================================

        velocity_msg = Float32MultiArray()

        velocity_msg.data = [
            float(self.vx),
            float(self.vy),
            float(self.vz)
        ]

        self.velocity_publisher.publish(
            velocity_msg
        )

        # Display every update
        self.get_logger().info(
            f'[{phase}] '
            f'X={self.x:.2f} m | '
            f'Y={self.y:.2f} m | '
            f'Depth={self.depth:.2f} m'
        )


def main(args=None):

    rclpy.init(args=args)

    node = AquaSenseVehicleSimulator()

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
