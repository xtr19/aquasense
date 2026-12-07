#!/usr/bin/env python3

import math
import time
from collections import deque

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import MagneticField
from std_msgs.msg import Float32MultiArray, String

import matplotlib.pyplot as plt


class Dashboard(Node):

    def __init__(self):

        super().__init__(
            'aquasense_live_dashboard'
        )

        self.t0 = time.time()

        self.t = deque(maxlen=500)

        self.mag = deque(maxlen=500)
        self.mag_score = deque(maxlen=500)

        self.em = deque(maxlen=500)
        self.em_score = deque(maxlen=500)

        self.acoustic = deque(maxlen=500)
        self.acoustic_score = deque(maxlen=500)

        self.fusion = deque(maxlen=500)
        self.ai = deque(maxlen=500)

        self.x = deque(maxlen=500)
        self.y = deque(maxlen=500)

        self.depth = 0.0
        self.standoff = 0.0

        self.status = 'WAITING'
        self.ai_status = 'WAITING'

        self.ai_prediction = 0

        self.create_subscription(
            MagneticField,
            '/aquasense/magnetometer',
            self.mag_cb, 20)

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/pi_em',
            self.em_cb, 20)

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/acoustic',
            self.acoustic_cb, 20)

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/fused_data',
            self.fused_cb, 20)

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/ai_detection',
            self.ai_cb, 20)

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/position',
            self.position_cb, 20)

        self.create_subscription(
            String,
            '/aquasense/status',
            self.status_cb, 20)

        self.fig = plt.figure(
            figsize=(13, 8)
        )

        self.ax1 = self.fig.add_subplot(221)
        self.ax2 = self.fig.add_subplot(222)
        self.ax3 = self.fig.add_subplot(223)
        self.ax4 = self.fig.add_subplot(224)

        plt.ion()
        plt.show(block=False)

    def now(self):
        return time.time() - self.t0

    def add_time(self):
        self.t.append(self.now())

    def mag_cb(self, msg):

        m = msg.magnetic_field

        value = math.sqrt(
            m.x*m.x +
            m.y*m.y +
            m.z*m.z
        ) * 1e6

        self.add_time()

        self.mag.append(value)

        score = min(
            1.0,
            abs(value - 47.0) / 20.0
        )

        self.mag_score.append(score)

    def em_cb(self, msg):

        if len(msg.data) < 5:
            return

        self.em.append(
            float(msg.data[-1])
        )

        self.em_score.append(
            min(1.0, abs(msg.data[-1]))
        )

    def acoustic_cb(self, msg):

        if len(msg.data) < 2:
            return

        self.standoff = float(
            msg.data[0]
        )

        value = float(
            msg.data[1]
        )

        self.acoustic.append(value)

        self.acoustic_score.append(
            min(
                1.0,
                max(
                    0.0,
                    (value - 0.30) / 0.50
                )
            )
        )

    def fused_cb(self, msg):

        if len(msg.data) < 8:
            return

        self.fusion.append(
            float(msg.data[7])
        )

    def ai_cb(self, msg):

        if len(msg.data) < 7:
            return

        self.ai_prediction = int(
            msg.data[4]
        )

        self.ai.append(
            float(msg.data[6])
        )

    def position_cb(self, msg):

        if len(msg.data) < 3:
            return

        self.x.append(
            float(msg.data[0])
        )

        self.y.append(
            float(msg.data[1])
        )

        self.depth = float(
            msg.data[2]
        )

    def status_cb(self, msg):
        self.status = msg.data

    def redraw(self):

        self.ax1.clear()
        self.ax2.clear()
        self.ax3.clear()
        self.ax4.clear()

        if self.t and self.mag:

            n = min(
                len(self.t),
                len(self.mag)
            )

            tt = list(self.t)[-n:]
            mm = list(self.mag)[-n:]

            self.ax1.plot(
                tt,
                mm,
                label='Magnetic field'
            )

        if self.t and self.em:

            n = min(
                len(self.t),
                len(self.em)
            )

            self.ax1.plot(
                list(self.t)[-n:],
                list(self.em)[-n:],
                label='PI-EM'
            )

        if self.t and self.acoustic:

            n = min(
                len(self.t),
                len(self.acoustic)
            )

            self.ax1.plot(
                list(self.t)[-n:],
                list(self.acoustic)[-n:],
                label='Acoustic'
            )

        self.ax1.set_title(
            'Live Sensor Data'
        )

        self.ax1.set_xlabel(
            'Mission Time (s)'
        )

        self.ax1.legend(
            loc='upper left'
        )

        if self.fusion:

            self.ax2.plot(
                list(self.fusion),
                label='Fusion confidence'
            )

        if self.ai:

            self.ax2.plot(
                list(self.ai),
                label='AI confidence'
            )

        self.ax2.set_ylim(
            0,
            1.05
        )

        self.ax2.set_title(
            'Fusion + AI Confidence'
        )

        self.ax2.legend(
            loc='upper left'
        )

        if self.x and self.y:

            self.ax3.plot(
                list(self.x),
                list(self.y),
                label='AUV trajectory'
            )

            self.ax3.scatter(
                [self.x[-1]],
                [self.y[-1]],
                s=45
            )

        self.ax3.set_title(
            'AUV Survey Trajectory'
        )

        self.ax3.set_xlabel(
            'X Position (m)'
        )

        self.ax3.set_ylabel(
            'Y Position (m)'
        )

        self.ax3.legend(
            loc='upper left'
        )

        self.ax4.axis('off')

        self.ax4.text(
            0.02,
            0.90,
            'AQUASENSE SYSTEM STATUS',
            fontsize=15,
            weight='bold'
        )

        self.ax4.text(
            0.02,
            0.78,
            f'FUSION: {self.status}',
            fontsize=12
        )

        self.ax4.text(
            0.02,
            0.70,
            f'AI PREDICTION: {self.ai_prediction}',
            fontsize=12
        )

        ai_conf = (
            self.ai[-1]
            if self.ai
            else 0.0
        )

        fusion_conf = (
            self.fusion[-1]
            if self.fusion
            else 0.0
        )

        self.ax4.text(
            0.02,
            0.57,
            f'Fusion confidence: '
            f'{fusion_conf*100:.1f}%',
            fontsize=11
        )

        self.ax4.text(
            0.02,
            0.49,
            f'AI confidence: '
            f'{ai_conf*100:.1f}%',
            fontsize=11
        )

        self.ax4.text(
            0.02,
            0.41,
            f'AUV depth: '
            f'{self.depth:.2f} m',
            fontsize=11
        )

        self.ax4.text(
            0.02,
            0.33,
            f'Seafloor standoff: '
            f'{self.standoff:.2f} m',
            fontsize=11
        )

        self.ax4.text(
            0.02,
            0.25,
            f'Position: '
            f'({self.x[-1]:.1f}, '
            f'{self.y[-1]:.1f})'
            if self.x
            else 'Position: waiting',
            fontsize=11
        )

        self.fig.suptitle(
            'AQUASENSE — AUTONOMOUS UNDERWATER TARGET DETECTION',
            fontsize=17,
            weight='bold'
        )

        self.fig.tight_layout()

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def run(self):

        last_draw = 0.0

        while rclpy.ok():

            rclpy.spin_once(
                self,
                timeout_sec=0.05
            )

            if (
                time.time() -
                last_draw
            ) > 0.25:

                self.redraw()

                last_draw = time.time()

            plt.pause(0.001)


def main():

    rclpy.init()

    node = Dashboard()

    try:
        node.run()
    except KeyboardInterrupt:
        pass

    node.destroy_node()

    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
