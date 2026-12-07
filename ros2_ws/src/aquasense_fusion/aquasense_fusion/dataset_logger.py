#!/usr/bin/env python3

import os
import csv
from datetime import datetime

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32MultiArray, String


class DatasetLogger(Node):

    def __init__(self):

        super().__init__('aquasense_dataset_logger')

        # Latest fusion status
        self.fusion_status = 'INITIALIZING'

        # Latest AI values
        self.ai_status = 'INITIALIZING'
        self.ai_prediction = 0.0
        self.ai_raw_score = 0.0
        self.ai_confidence = 0.0

        # Dataset directory
        self.dataset_dir = os.path.expanduser(
            '~/AQUASENSE_DATA'
        )

        os.makedirs(
            self.dataset_dir,
            exist_ok=True
        )

        # Create timestamped CSV file
        timestamp = datetime.now().strftime(
            '%Y%m%d_%H%M%S'
        )

        self.file_path = os.path.join(
            self.dataset_dir,
            f'aquasense_dataset_{timestamp}.csv'
        )

        self.file = open(
            self.file_path,
            'w',
            newline=''
        )

        self.writer = csv.writer(
            self.file
        )

        # Complete CSV header
        self.writer.writerow([
            'timestamp',

            'magnetic_field_uT',
            'magnetic_score',

            'pi_em_response',
            'pi_em_score',

            'standoff_distance_m',

            'acoustic_backscatter',
            'acoustic_score',

            'fusion_anomaly_confidence',
            'fusion_status',

            'ai_prediction',
            'ai_raw_score',
            'ai_confidence',
            'ai_status'
        ])

        self.file.flush()

        # =====================================
        # SUBSCRIBERS
        # =====================================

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
            self.ai_data_callback,
            10
        )

        self.create_subscription(
            String,
            '/aquasense/ai_status',
            self.ai_status_callback,
            10
        )

        self.get_logger().info(
            'AQUASENSE Advanced Dataset Logger Started'
        )

        self.get_logger().info(
            f'Saving dataset to: {self.file_path}'
        )


    # =====================================
    # AI DETECTION CALLBACK
    #
    # ai_detection:
    #
    # 0 magnetic_feature
    # 1 pi_em_feature
    # 2 acoustic_feature
    # 3 standoff_distance
    # 4 prediction
    # 5 raw_score
    # 6 confidence
    # =====================================

    def ai_data_callback(self, msg):

        if len(msg.data) < 7:

            return

        self.ai_prediction = float(
            msg.data[4]
        )

        self.ai_raw_score = float(
            msg.data[5]
        )

        self.ai_confidence = float(
            msg.data[6]
        )


    # =====================================
    # AI STATUS CALLBACK
    # =====================================

    def ai_status_callback(self, msg):

        self.ai_status = msg.data


    # =====================================
    # FUSION STATUS CALLBACK
    # =====================================

    def fusion_status_callback(self, msg):

        self.fusion_status = msg.data


    # =====================================
    # FUSED DATA CALLBACK
    # =====================================

    def fused_callback(self, msg):

        if len(msg.data) < 8:

            self.get_logger().warning(
                'Invalid fused data received'
            )

            return

        magnetic_field = float(msg.data[0])
        magnetic_score = float(msg.data[1])

        pi_em_response = float(msg.data[2])
        pi_em_score = float(msg.data[3])

        standoff_distance = float(msg.data[4])

        acoustic_backscatter = float(msg.data[5])
        acoustic_score = float(msg.data[6])

        fusion_confidence = float(msg.data[7])

        timestamp = datetime.now().isoformat()

        # Write complete sensor + fusion + AI dataset
        self.writer.writerow([

            timestamp,

            magnetic_field,
            magnetic_score,

            pi_em_response,
            pi_em_score,

            standoff_distance,

            acoustic_backscatter,
            acoustic_score,

            fusion_confidence,
            self.fusion_status,

            self.ai_prediction,
            self.ai_raw_score,
            self.ai_confidence,
            self.ai_status
        ])

        self.file.flush()


    # =====================================
    # CLEAN SHUTDOWN
    # =====================================

    def destroy_node(self):

        if hasattr(self, 'file'):

            if self.file:

                self.file.close()

        super().destroy_node()


def main(args=None):

    rclpy.init(args=args)

    node = DatasetLogger()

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
