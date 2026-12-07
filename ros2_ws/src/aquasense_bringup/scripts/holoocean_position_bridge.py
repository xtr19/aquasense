#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped
from std_msgs.msg import Float32MultiArray


class HoloOceanPositionBridge(Node):

    def __init__(self):
        super().__init__('holoocean_position_bridge')

        self.publisher = self.create_publisher(
            Float32MultiArray,
            '/aquasense/position',
            10
        )

        self.subscription = self.create_subscription(
            PoseWithCovarianceStamped,
            '/holoocean/auv0/LocationSensor',
            self.location_callback,
            10
        )

        self.last_position = None

        self.get_logger().info(
            'HoloOcean -> AQUASENSE position bridge started'
        )

    def location_callback(self, msg):
        x = float(msg.pose.pose.position.x)
        y = float(msg.pose.pose.position.y)
        z = float(msg.pose.pose.position.z)

        # AQUASENSE convention:
        # [x, y, depth]
        # HoloOcean ROS world Z is positive upward,
        # therefore depth is positive downward.
        depth = max(0.0, -z)

        out = Float32MultiArray()
        out.data = [x, y, depth]

        self.publisher.publish(out)

        if self.last_position is None:
            self.get_logger().info(
                f'FIRST REAL POSITION: x={x:.3f} m, '
                f'y={y:.3f} m, depth={depth:.3f} m'
            )

        self.last_position = (x, y, depth)


def main(args=None):
    rclpy.init(args=args)

    node = HoloOceanPositionBridge()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
