#!/usr/bin/env python3

import math
import random

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


class PIEMSensorNode(Node):

    def __init__(self):

        super().__init__(
            'pi_em_sensor_node'
        )

        self.publisher_ = self.create_publisher(
            Float32MultiArray,
            '/aquasense/pi_em',
            10
        )

        self.position_subscription = self.create_subscription(
            Float32MultiArray,
            '/aquasense/position',
            self.position_callback,
            10
        )

        # ====================================================
        # REAL AUV POSITION
        # ====================================================

        self.x = 0.0
        self.y = 0.0
        self.depth = 0.0

        self.have_position = False

        # Deployment origin captured from real HoloOcean pose.
        self.origin_x = None
        self.origin_y = None

        # ====================================================
        # SIMULATED PI-EM TARGET
        #
        # Mission survey:
        #
        #   survey_min_x = origin_x - 1000 m
        #   survey_max_x = origin_x + 1000 m
        #   survey_min_y = origin_y - 1000 m
        #
        # Target is placed exactly on the FIRST survey lane,
        # at the centre X coordinate.
        # ====================================================

        self.target_x = None
        self.target_y = None

        self.target_offset_x = 0.0
        self.target_offset_y = -1000.0

        self.detection_radius = 8.0

        # ====================================================
        # SENSOR TIMER
        # ====================================================

        self.timer = self.create_timer(
            0.2,
            self.publish_pi_em_response
        )

        self.get_logger().info(
            'AQUASENSE PI-EM Sensor Node Started'
        )

        self.get_logger().info(
            'Waiting for real HoloOcean position...'
        )

    # ========================================================
    # POSITION CALLBACK
    # ========================================================

    def position_callback(self, msg):

        if len(msg.data) < 3:
            return

        self.x = float(msg.data[0])
        self.y = float(msg.data[1])
        self.depth = float(msg.data[2])

        # Capture deployment origin exactly once.
        if not self.have_position:

            self.origin_x = self.x
            self.origin_y = self.y

            self.target_x = (
                self.origin_x +
                self.target_offset_x
            )

            self.target_y = (
                self.origin_y +
                self.target_offset_y
            )

            self.have_position = True

            self.get_logger().info(
                'REAL AUV POSITION RECEIVED'
            )

            self.get_logger().info(
                f'ORIGIN X={self.origin_x:.2f} '
                f'Y={self.origin_y:.2f} '
                f'DEPTH={self.depth:.2f} m'
            )

            self.get_logger().info(
                'PI-EM TARGET PLACED ON FIRST SURVEY LANE'
            )

            self.get_logger().info(
                f'TARGET X={self.target_x:.2f} '
                f'Y={self.target_y:.2f} '
                f'RADIUS={self.detection_radius:.1f} m'
            )

    # ========================================================
    # PI-EM SENSOR MODEL
    # ========================================================

    def publish_pi_em_response(self):

        # Do not generate a target response until the real
        # HoloOcean position has been received.
        if not self.have_position:
            return

        # ====================================================
        # PI-EM TIME GATES
        # ====================================================

        gates = [
            0.001,
            0.003,
            0.005,
            0.010
        ]

        # ====================================================
        # BACKGROUND RESPONSE
        # ====================================================

        baseline = 0.02

        # ====================================================
        # DISTANCE TO SIMULATED TARGET
        # ====================================================

        distance = math.sqrt(
            (self.x - self.target_x) ** 2
            +
            (self.y - self.target_y) ** 2
        )

        # ====================================================
        # CONDUCTIVE TARGET RESPONSE
        # ====================================================

        if distance < self.detection_radius:

            amplitude = (
                2.0
                *
                math.exp(
                    -(distance ** 2)
                    /
                    12.0
                )
            )

        else:

            amplitude = 0.0

        # ====================================================
        # TARGET DECAY CONSTANT
        # ====================================================

        tau = 0.006

        responses = []

        # ====================================================
        # MULTI-GATE RESPONSE
        # ====================================================

        for gate in gates:

            response = (
                amplitude
                *
                math.exp(
                    -gate / tau
                )
            )

            response += baseline

            response += random.uniform(
                -0.005,
                0.005
            )

            responses.append(
                response
            )

        # ====================================================
        # TARGET RESPONSE INDEX
        # ====================================================

        em_index = (
            max(responses)
            -
            baseline
        )

        # ====================================================
        # PUBLISH
        # ====================================================

        msg = Float32MultiArray()

        msg.data = (
            responses
            +
            [em_index]
        )

        self.publisher_.publish(msg)

    # ========================================================
    # MAIN
    # ========================================================


def main(args=None):

    rclpy.init(args=args)

    node = PIEMSensorNode()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        rclpy.shutdown()


if __name__ == '__main__':
    main()
