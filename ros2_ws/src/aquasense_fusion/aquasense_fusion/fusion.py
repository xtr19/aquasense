#!/usr/bin/env python3

import math

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import MagneticField
from std_msgs.msg import Float32MultiArray, String


class AquaSenseFusionNode(Node):

    def __init__(self):
        super().__init__('aquasense_fusion_node')

        self.mag_x = None
        self.mag_y = None
        self.mag_z = None

        self.pi_em_data = None

        self.stand_off = None
        self.backscatter = None

        self.normal_magnetic_field = 47.0
        self.magnetic_anomaly_range = 20.0

        self.normal_backscatter = 0.30
        self.backscatter_anomaly_range = 0.50

        # Subscribers

        self.create_subscription(
            MagneticField,
            '/aquasense/magnetometer',
            self.magnetometer_callback,
            10
        )

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/pi_em',
            self.pi_em_callback,
            10
        )

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/acoustic',
            self.acoustic_callback,
            10
        )

        # Publishers

        self.fused_data_publisher = self.create_publisher(
            Float32MultiArray,
            '/aquasense/fused_data',
            10
        )

        self.status_publisher = self.create_publisher(
            String,
            '/aquasense/status',
            10
        )

        # Processing timer

        self.timer = self.create_timer(
            1.0,
            self.process_fusion
        )

        self.get_logger().info(
            'AQUASENSE Intelligent Fusion Node Started'
        )


    def magnetometer_callback(self, msg):

        self.mag_x = msg.magnetic_field.x
        self.mag_y = msg.magnetic_field.y
        self.mag_z = msg.magnetic_field.z


    def pi_em_callback(self, msg):

        self.pi_em_data = list(msg.data)


    def acoustic_callback(self, msg):

        if len(msg.data) >= 2:

            self.stand_off = msg.data[0]
            self.backscatter = msg.data[1]


    def clamp(self, value):

        return max(0.0, min(1.0, value))


    def process_fusion(self):

        # Wait for all sensor data

        if (
            self.mag_x is None
            or self.pi_em_data is None
            or self.stand_off is None
            or self.backscatter is None
        ):

            self.get_logger().info(
                'Waiting for all AQUASENSE sensors...'
            )

            return

        # Magnetic field magnitude

        magnetic_field = math.sqrt(
            self.mag_x ** 2
            + self.mag_y ** 2
            + self.mag_z ** 2
        ) * 1e6


        # Magnetic anomaly score

        magnetic_score = self.clamp(
            abs(
                magnetic_field
                - self.normal_magnetic_field
            )
            / self.magnetic_anomaly_range
        )


        # PI-EM score

        em_response = self.pi_em_data[-1]

        em_score = self.clamp(
            abs(em_response)
        )


        # Acoustic score

        acoustic_score = self.clamp(
            (
                self.backscatter
                - self.normal_backscatter
            )
            / self.backscatter_anomaly_range
        )


        # Multi-sensor fusion

        anomaly_score = (
            0.35 * magnetic_score
            + 0.40 * em_score
            + 0.25 * acoustic_score
        )

        anomaly_score = self.clamp(
            anomaly_score
        )

        confidence_percent = (
            anomaly_score * 100.0
        )


        # Classification

        if anomaly_score < 0.25:

            status = 'NORMAL'

        elif anomaly_score < 0.60:

            status = 'POSSIBLE ANOMALY'

        else:

            status = 'HIGH-CONFIDENCE TARGET'


        # Publish fused numerical data

        fused_msg = Float32MultiArray()

        fused_msg.data = [
            float(magnetic_field),
            float(magnetic_score),
            float(em_response),
            float(em_score),
            float(self.stand_off),
            float(self.backscatter),
            float(acoustic_score),
            float(anomaly_score)
        ]

        self.fused_data_publisher.publish(
            fused_msg
        )


        # Publish status

        status_msg = String()

        status_msg.data = status

        self.status_publisher.publish(
            status_msg
        )


        # Display results

        self.get_logger().info(

            '\n'
            '======= AQUASENSE INTELLIGENT FUSION =======\n'
            f'Magnetic Field       : {magnetic_field:.2f} uT\n'
            f'Magnetic Score       : {magnetic_score:.3f}\n'
            f'PI-EM Response       : {em_response:.3f}\n'
            f'PI-EM Score          : {em_score:.3f}\n'
            f'Stand-off Distance   : {self.stand_off:.2f} m\n'
            f'Acoustic Backscatter : {self.backscatter:.3f}\n'
            f'Acoustic Score       : {acoustic_score:.3f}\n'
            '---------------------------------------------\n'
            f'ANOMALY CONFIDENCE   : {confidence_percent:.1f}%\n'
            f'STATUS               : {status}\n'
            '============================================='
        )


def main(args=None):

    rclpy.init(args=args)

    node = AquaSenseFusionNode()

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
