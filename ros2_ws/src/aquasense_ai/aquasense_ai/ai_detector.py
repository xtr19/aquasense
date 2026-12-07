#!/usr/bin/env python3

import os
from collections import deque

import numpy as np
import pandas as pd
import joblib

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32MultiArray, String


class AquaSenseAIDetector(Node):

    def __init__(self):

        super().__init__('aquasense_ai_detector')

        # =========================================
        # TRAINED MODEL
        # =========================================

        package_dir = os.path.dirname(
            os.path.dirname(
                os.path.abspath(__file__)
            )
        )

        model_path = os.path.join(
            package_dir,
            'models',
            'aquasense_isolation_forest.joblib'
        )

        self.model = joblib.load(
            model_path
        )

        self.get_logger().info(
            f'AI model loaded: {model_path}'
        )

        # =========================================
        # PARAMETERS
        # EXACT VALUES FROM TRAINING DATASET
        # =========================================

        self.magnetic_baseline = 47.6701469421

        self.pi_em_baseline = 0.0086080381

        self.acoustic_baseline = 0.2960267067

        self.reference_standoff = 2.0194506645

        self.magnetic_anomaly_max = 22.9452624464

        self.pi_em_anomaly_max = 0.4226952222

        self.acoustic_anomaly_max = 0.4806443413

        # =========================================
        # REAL-TIME FILTERING
        #
        # Match offline preprocessing:
        # rolling median window = 5
        # =========================================

        self.filter_window = 5

        self.magnetic_history = deque(
            maxlen=self.filter_window
        )

        self.pi_em_history = deque(
            maxlen=self.filter_window
        )

        self.acoustic_history = deque(
            maxlen=self.filter_window
        )

        # =========================================
        # FEATURE COLUMN NAMES
        #
        # Must match training exactly
        # =========================================

        self.feature_columns = [
            'magnetic_feature',
            'pi_em_feature',
            'acoustic_feature',
            'standoff_distance_m'
        ]

        # =========================================
        # PUBLISHERS
        # =========================================

        self.ai_data_publisher = self.create_publisher(
            Float32MultiArray,
            '/aquasense/ai_detection',
            10
        )

        self.ai_status_publisher = self.create_publisher(
            String,
            '/aquasense/ai_status',
            10
        )

        # =========================================
        # SUBSCRIBER
        #
        # fused_data:
        #
        # 0 magnetic_field
        # 1 magnetic_score
        # 2 pi_em_response
        # 3 pi_em_score
        # 4 standoff_distance
        # 5 acoustic_backscatter
        # 6 acoustic_score
        # 7 anomaly_confidence
        # =========================================

        self.subscription = self.create_subscription(
            Float32MultiArray,
            '/aquasense/fused_data',
            self.fused_data_callback,
            10
        )

        self.get_logger().info(
            'AQUASENSE Real-Time AI Detector Started'
        )

    # =========================================
    # UTILITY FUNCTIONS
    # =========================================

    def clamp(self, value):

        return max(
            0.0,
            min(1.0, value)
        )

    def normalize(self, value, maximum):

        if maximum <= 0:

            return 0.0

        return self.clamp(
            value / maximum
        )

    def rolling_median(self, history):

        if len(history) == 0:

            return 0.0

        return float(
            np.median(
                list(history)
            )
        )

    # =========================================
    # AI CALLBACK
    # =========================================

    def fused_data_callback(self, msg):

        if len(msg.data) < 8:

            self.get_logger().warning(
                'Invalid fused data received'
            )

            return

        # =========================================
        # EXTRACT RAW FUSED SENSOR DATA
        # =========================================

        magnetic_field = float(
            msg.data[0]
        )

        pi_em_response = float(
            msg.data[2]
        )

        standoff_distance = float(
            msg.data[4]
        )

        acoustic_backscatter = float(
            msg.data[5]
        )

        # =========================================
        # VALIDATE STAND-OFF
        # =========================================

        if standoff_distance <= 0:

            self.get_logger().warning(
                'Invalid stand-off distance'
            )

            return

        # =========================================
        # BASELINE CORRECTION
        #
        # Match offline preprocessing
        # =========================================

        magnetic_corrected = (
            magnetic_field
            - self.magnetic_baseline
        )

        pi_em_corrected = (
            pi_em_response
            - self.pi_em_baseline
        )

        acoustic_corrected = (
            acoustic_backscatter
            - self.acoustic_baseline
        )

        # =========================================
        # REAL-TIME ROLLING MEDIAN FILTER
        #
        # Equivalent to offline rolling median
        # =========================================

        self.magnetic_history.append(
            magnetic_corrected
        )

        self.pi_em_history.append(
            pi_em_corrected
        )

        self.acoustic_history.append(
            acoustic_corrected
        )

        magnetic_filtered = (
            self.rolling_median(
                self.magnetic_history
            )
        )

        pi_em_filtered = (
            self.rolling_median(
                self.pi_em_history
            )
        )

        acoustic_filtered = (
            self.rolling_median(
                self.acoustic_history
            )
        )

        # =========================================
        # STAND-OFF COMPENSATION
        #
        # Match offline preprocessing
        # =========================================

        compensation = (
            self.reference_standoff
            / standoff_distance
        )

        compensation = max(
            0.8,
            min(
                1.2,
                compensation
            )
        )

        magnetic_compensated = (
            magnetic_filtered
            * compensation
        )

        pi_em_compensated = (
            pi_em_filtered
            * compensation
        )

        acoustic_compensated = (
            acoustic_filtered
            * compensation
        )

        # =========================================
        # POSITIVE ANOMALY MAGNITUDE
        #
        # Match offline preprocessing:
        # .clip(lower=0)
        # =========================================

        magnetic_anomaly = max(
            0.0,
            magnetic_compensated
        )

        pi_em_anomaly = max(
            0.0,
            pi_em_compensated
        )

        acoustic_anomaly = max(
            0.0,
            acoustic_compensated
        )

        # =========================================
        # NORMALIZED MODEL FEATURES
        # =========================================

        magnetic_feature = self.normalize(
            magnetic_anomaly,
            self.magnetic_anomaly_max
        )

        pi_em_feature = self.normalize(
            pi_em_anomaly,
            self.pi_em_anomaly_max
        )

        acoustic_feature = self.normalize(
            acoustic_anomaly,
            self.acoustic_anomaly_max
        )

        # =========================================
        # MODEL INPUT
        #
        # Pandas DataFrame preserves feature names
        # and removes StandardScaler warning
        # =========================================

        X = pd.DataFrame(
            [[
                magnetic_feature,
                pi_em_feature,
                acoustic_feature,
                standoff_distance
            ]],
            columns=self.feature_columns
        )

        # =========================================
        # ISOLATION FOREST INFERENCE
        # =========================================

        prediction = int(
            self.model.predict(X)[0]
        )

        raw_score = float(
            self.model.decision_function(X)[0]
        )

        # =========================================
        # AI CONFIDENCE
        #
        # More negative score means stronger anomaly
        # =========================================

        ai_confidence = self.clamp(
            0.5
            - raw_score
        )

        # =========================================
        # CLASSIFICATION
        # =========================================

        if prediction == 1:

            if ai_confidence < 0.25:

                status = 'NORMAL'

            elif ai_confidence < 0.50:

                status = 'LOW_ANOMALY'

            else:

                status = 'MEDIUM_ANOMALY'

        else:

            if ai_confidence < 0.50:

                status = 'MEDIUM_ANOMALY'

            else:

                status = 'HIGH_ANOMALY'

        # =========================================
        # PUBLISH AI DATA
        # =========================================

        ai_msg = Float32MultiArray()

        ai_msg.data = [

            float(magnetic_feature),

            float(pi_em_feature),

            float(acoustic_feature),

            float(standoff_distance),

            float(prediction),

            float(raw_score),

            float(ai_confidence)
        ]

        self.ai_data_publisher.publish(
            ai_msg
        )

        # =========================================
        # PUBLISH AI STATUS
        # =========================================

        status_msg = String()

        status_msg.data = status

        self.ai_status_publisher.publish(
            status_msg
        )

        # =========================================
        # TERMINAL OUTPUT
        # =========================================

        self.get_logger().info(

            '\n'
            '========== AQUASENSE REAL-TIME AI ==========\n'
            f'Magnetic Feature : {magnetic_feature:.3f}\n'
            f'PI-EM Feature    : {pi_em_feature:.3f}\n'
            f'Acoustic Feature : {acoustic_feature:.3f}\n'
            f'Stand-off        : {standoff_distance:.3f} m\n'
            '--------------------------------------------\n'
            f'AI Prediction    : {prediction}\n'
            f'AI Raw Score     : {raw_score:.4f}\n'
            f'AI Confidence    : {ai_confidence * 100:.1f}%\n'
            f'AI STATUS        : {status}\n'
            '============================================'
        )


def main(args=None):

    rclpy.init(args=args)

    node = AquaSenseAIDetector()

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
