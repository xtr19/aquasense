#!/usr/bin/env python3

import math
import random

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


class AcousticSensorNode(Node):

    def __init__(self):

        super().__init__(
            'acoustic_sensor_node'
        )

        self.publisher_ = self.create_publisher(
            Float32MultiArray,
            '/aquasense/acoustic',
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
            0.2,
            self.publish_acoustic_data
        )

        self.get_logger().info(
            'AQUASENSE Acoustic Sensor Node Started'
        )


    def position_callback(self, msg):

        if len(msg.data) >= 3:

            self.x = msg.data[0]
            self.y = msg.data[1]
            self.depth = msg.data[2]


    def publish_acoustic_data(self):

        # =====================================
        # STAND-OFF DISTANCE
        # =====================================

        stand_off = (

            2.0
            +
            0.10
            *
            math.sin(
                self.x * 0.2
            )
            +
            random.uniform(
                -0.03,
                0.03
            )
        )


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
        # NORMAL SEAFLOOR BACKSCATTER
        # =====================================

        backscatter = (

            0.30
            +
            random.uniform(
                -0.02,
                0.02
            )
        )


        # =====================================
        # TARGET ACOUSTIC RESPONSE
        # =====================================

        if distance < 8.0:

            target_response = (

                0.55
                *
                math.exp(
                    -(distance ** 2)
                    /
                    12.0
                )
            )

            backscatter += (
                target_response
            )


        msg = Float32MultiArray()

        # =====================================
        # DERIVED ACOUSTIC FEATURES
        # =====================================

        acoustic_amplitude = max(
            0.0,
            min(1.0, backscatter)
        )

        echo_time_ms = (
            max(distance, stand_off) / 1500.0
        ) * 1000.0

        signal_energy = (
            acoustic_amplitude ** 2
        )

        signal_rms = (
            acoustic_amplitude / math.sqrt(2.0)
        )

        peak_amplitude = acoustic_amplitude

        dominant_frequency_hz = (
            20000.0
            + 5000.0 * acoustic_amplitude
        )

        bandwidth_hz = (
            5000.0
            + 10000.0 * acoustic_amplitude
        )

        spectral_centroid = (
            dominant_frequency_hz
            + bandwidth_hz * 0.25
        )

        spectral_entropy = max(
            0.0,
            min(
                1.0,
                0.8 - 0.5 * acoustic_amplitude
            )
        )

        noise = 0.03

        snr_db = (
            20.0 *
            math.log10(
                max(
                    acoustic_amplitude,
                    1e-6
                ) /
                noise
            )
        )

        msg = Float32MultiArray()

        msg.data = [

            float(stand_off),
            float(backscatter),

            float(acoustic_amplitude),
            float(echo_time_ms),
            float(signal_energy),
            float(signal_rms),
            float(peak_amplitude),
            float(dominant_frequency_hz),
            float(bandwidth_hz),
            float(spectral_centroid),
            float(spectral_entropy),
            float(snr_db)

        ]


        self.publisher_.publish(
            msg
        )


def main(args=None):

    rclpy.init(args=args)

    node = AcousticSensorNode()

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
