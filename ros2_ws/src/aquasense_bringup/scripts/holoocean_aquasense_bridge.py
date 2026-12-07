#!/usr/bin/env python3

import math
import numpy as np

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseWithCovarianceStamped
from geometry_msgs.msg import TwistWithCovarianceStamped
from sensor_msgs.msg import MagneticField
from std_msgs.msg import Float32MultiArray

from holoocean_interfaces.msg import DVLSensorRange


SURFACE_Z = -292.5
DVL_ELEVATION_DEG = 22.5


class AquaSenseBridge(Node):

    def __init__(self):
        super().__init__('holoocean_aquasense_bridge')

        self.x = 35.0
        self.y = -40.5
        self.world_z = SURFACE_Z
        self.depth = 0.0
        self.heading = 0.0

        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0

        self.dvl = np.zeros(4, dtype=float)
        self.have_dvl = False

        self.mag_uT = 47.0

        self.create_subscription(
            PoseWithCovarianceStamped,
            '/holoocean/auv0/LocationSensor',
            self.pose_cb, 20)

        self.create_subscription(
            TwistWithCovarianceStamped,
            '/holoocean/auv0/VelocitySensor',
            self.vel_cb, 20)

        self.create_subscription(
            DVLSensorRange,
            '/holoocean/auv0/DVLSensorRange',
            self.dvl_cb, 20)

        self.create_subscription(
            MagneticField,
            '/holoocean/auv0/MagnetometerSensor',
            self.mag_cb, 20)

        # IMPORTANT: Fusion expects MagneticField here.
        self.pub_mag = self.create_publisher(
            MagneticField,
            '/aquasense/magnetometer', 20)

        self.pub_em = self.create_publisher(
            Float32MultiArray,
            '/aquasense/pi_em', 20)

        self.pub_acoustic = self.create_publisher(
            Float32MultiArray,
            '/aquasense/acoustic', 20)

        self.pub_position = self.create_publisher(
            Float32MultiArray,
            '/aquasense/position', 20)

        self.pub_velocity = self.create_publisher(
            Float32MultiArray,
            '/aquasense/velocity', 20)

        self.pub_dvl = self.create_publisher(
            Float32MultiArray,
            '/aquasense/dvl_range', 20)

        self.pub_floor = self.create_publisher(
            Float32MultiArray,
            '/aquasense/seafloor_point', 20)

        self.timer = self.create_timer(
            0.05,
            self.publish_data)

        self.get_logger().info(
            'AQUASENSE BRIDGE READY'
        )

    def pose_cb(self, msg):
        p = msg.pose.pose.position

        self.x = float(p.x)
        self.y = float(p.y)
        self.world_z = float(p.z)

        self.depth = max(
            0.0,
            SURFACE_Z - self.world_z
        )

        q = msg.pose.pose.orientation

        siny = 2.0 * (
            q.w * q.z + q.x * q.y
        )

        cosy = 1.0 - 2.0 * (
            q.y * q.y + q.z * q.z
        )

        self.heading = math.atan2(
            siny,
            cosy
        )

    def vel_cb(self, msg):
        t = msg.twist.twist

        self.vx = float(t.linear.x)
        self.vy = float(t.linear.y)
        self.vz = float(t.linear.z)

    def dvl_cb(self, msg):
        values = np.asarray(
            msg.range[:4],
            dtype=float
        )

        if len(values) != 4:
            return

        self.dvl = values
        self.have_dvl = True

    def mag_cb(self, msg):
        m = msg.magnetic_field

        self.mag_uT = math.sqrt(
            m.x*m.x +
            m.y*m.y +
            m.z*m.z
        ) * 1e6

    def target_strength(self):

        targets = [
            (35.0, -40.0, 1.00),
            (110.0, 25.0, 0.85),
            (135.0, -40.0, 0.95),
        ]

        best = 0.0

        for tx, ty, strength in targets:

            d = math.sqrt(
                (self.x - tx)**2 +
                (self.y - ty)**2
            )

            value = strength * math.exp(
                -(d*d) / (2.0 * 12.0**2)
            )

            best = max(best, value)

        return float(np.clip(best, 0.0, 1.0))

    def get_standoff(self):

        if not self.have_dvl:
            return 0.0

        valid = self.dvl[
            np.isfinite(self.dvl) &
            (self.dvl > 0.05) &
            (self.dvl < 49.5)
        ]

        if len(valid) == 0:
            return 0.0

        slant = float(np.median(valid))

        return (
            slant *
            math.cos(math.radians(DVL_ELEVATION_DEG))
        )

    def publish_data(self):

        target = self.target_strength()

        standoff = self.get_standoff()

        # --------------------------------------------------
        # MAGNETOMETER
        # sensor_msgs/MagneticField, SI Tesla
        # --------------------------------------------------

        mag = MagneticField()

        mag.header.stamp = (
            self.get_clock().now().to_msg()
        )

        mag.header.frame_id = 'magnetometer_link'

        # Preserve real HoloOcean background field.
        # Add simulated target response for the PoC.
        field = self.mag_uT + 30.0 * target

        mag.magnetic_field.x = 0.0
        mag.magnetic_field.y = 0.0
        mag.magnetic_field.z = field * 1e-6

        self.pub_mag.publish(mag)

        # --------------------------------------------------
        # PI-EM
        # --------------------------------------------------

        em = (
            0.0086 +
            0.85 * target
        )

        self.pub_em.publish(
            Float32MultiArray(
                data=[
                    em * 0.25,
                    em * 0.35,
                    em * 0.55,
                    em * 0.80,
                    em
                ]
            )
        )

        # --------------------------------------------------
        # ACOUSTIC
        # --------------------------------------------------

        acoustic = float(np.clip(
            0.30 + 0.50 * target,
            0.0,
            1.0
        ))

        self.pub_acoustic.publish(
            Float32MultiArray(
                data=[
                    standoff,
                    acoustic
                ]
            )
        )

        # --------------------------------------------------
        # DVL
        # --------------------------------------------------

        dvl_values = []

        for v in self.dvl:
            if np.isfinite(v):
                dvl_values.append(
                    float(np.clip(v, 0.0, 50.0))
                )
            else:
                dvl_values.append(0.0)

        self.pub_dvl.publish(
            Float32MultiArray(
                data=dvl_values
            )
        )

        # --------------------------------------------------
        # POSITION
        #
        # [x, y, depth, heading, world_z]
        # --------------------------------------------------

        self.pub_position.publish(
            Float32MultiArray(
                data=[
                    self.x,
                    self.y,
                    self.depth,
                    self.heading,
                    self.world_z
                ]
            )
        )

        self.pub_velocity.publish(
            Float32MultiArray(
                data=[
                    self.vx,
                    self.vy,
                    self.vz
                ]
            )
        )

        # --------------------------------------------------
        # SEAFLOOR POINT
        #
        # Only use DVL when it has a real bottom return.
        # A saturated 50 m reading is NOT a bottom point.
        # --------------------------------------------------

        if standoff > 0.0:

            floor_z = (
                self.world_z -
                standoff
            )

            floor_depth = (
                SURFACE_Z -
                floor_z
            )

            self.pub_floor.publish(
                Float32MultiArray(
                    data=[
                        self.x,
                        self.y,
                        floor_z,
                        standoff,
                        floor_depth
                    ]
                )
            )

        if int(
            self.get_clock().now().nanoseconds / 1e9
        ) % 5 == 0:

            self.get_logger().info(
                f'DEPTH={self.depth:.2f} m | '
                f'Z={self.world_z:.2f} | '
                f'DVL_STANDOFF={standoff:.2f} m | '
                f'TARGET={target:.2f}'
            )


def main():
    rclpy.init()

    node = AquaSenseBridge()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()

    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
