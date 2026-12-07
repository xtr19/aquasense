#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np
from sensor_msgs.msg import Range
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from visualization_msgs.msg import Marker
import tf2_ros

class SimulationDriverNode(Node):
    def __init__(self):
        super().__init__('simulation_driver_node')
        self.odom_pub = self.create_publisher(Odometry, '/odom', 20)
        self.alt_pub = self.create_publisher(Range, '/altitude', 20)
        self.anomaly_pub = self.create_publisher(Marker, '/raw_anomalies', 10)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        
        self.timer = self.create_timer(0.05, self.update_simulation)
        self.time_elapsed = 0.0
        self.vehicle_x = 0.0
        self.vehicle_y = 0.0
        self.vehicle_z = 0.0
        self.descent_complete = False
        
        # Target mineral deposits configured at operating seabed floor
        self.anomaly_targets = [
            (20.0, 40.0, -1000.0, "em"),
            (21.5, 42.0, -1000.0, "mag"),
            (-30.0, 80.0, -1000.0, "em")
        ]

    def update_simulation(self):
        self.time_elapsed += 0.05
        
        # Phase 1: Descent to ~1000 meters
        if not self.descent_complete:
            self.vehicle_z -= 8.0
            if self.vehicle_z <= -985.0:
                self.vehicle_z = -985.0
                self.descent_complete = True
                self.get_logger().info("Target seafloor depth reached! Moving to lawnmower pattern.")
        # Phase 2: Horizontal lawnmower mapping pattern
        else:
            self.vehicle_x += 0.5 * np.cos(self.time_elapsed * 0.1)
            self.vehicle_y += 0.8
            
        # Model Seabed terrain depth fluctuations 
        seafloor_elevation = -1000.0 + 6.0 * np.sin(self.vehicle_x * 0.05) + 4.0 * np.cos(self.vehicle_y * 0.05)
        current_altitude = self.vehicle_z - seafloor_elevation
        now = self.get_clock().now().to_msg()
        
        # Coordinate frame transforms
        t1 = TransformStamped()
        t1.header.stamp = now
        t1.header.frame_id = 'world'
        t1.child_frame_id = 'odom'
        self.tf_broadcaster.sendTransform(t1)

        t2 = TransformStamped()
        t2.header.stamp = now
        t2.header.frame_id = 'odom'
        t2.child_frame_id = 'base_link'
        t2.transform.translation.x = self.vehicle_x
        t2.transform.translation.y = self.vehicle_y
        t2.transform.translation.z = self.vehicle_z
        t2.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(t2)

        t3 = TransformStamped()
        t3.header.stamp = now
        t3.header.frame_id = 'base_link'
        t3.child_frame_id = 'altimeter_link'
        t3.transform.translation.z = -0.5
        t3.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(t3)

        # Publish state indicators
        odom = Odometry()
        odom.header.stamp = now
        odom.header.frame_id = 'world'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x = self.vehicle_x
        odom.pose.pose.position.y = self.vehicle_y
        odom.pose.pose.position.z = self.vehicle_z
        self.odom_pub.publish(odom)

        alt = Range()
        alt.header.stamp = now
        alt.header.frame_id = 'altimeter_link'
        alt.radiation_type = Range.ULTRASOUND
        alt.field_of_view = 0.6
        alt.min_range = 0.1
        alt.max_range = 200.0
        alt.range = float(current_altitude)
        self.alt_pub.publish(alt)

        # Emit raw mineral anomaly triggers when nearby
        for i, target in enumerate(self.anomaly_targets):
            dist = np.linalg.norm(np.array([self.vehicle_x, self.vehicle_y, seafloor_elevation]) - np.array(target[:3]))
            if dist < 12.0:
                raw_marker = Marker()
                raw_marker.header.stamp = now
                raw_marker.header.frame_id = 'world'
                raw_marker.ns = target
                raw_marker.id = i
                raw_marker.type = Marker.CYLINDER
                raw_marker.action = Marker.ADD
                raw_marker.pose.position.x = target
                raw_marker.pose.position.y = target
                raw_marker.pose.position.z = target + 2.0
                raw_marker.scale.x = 1.0
                raw_marker.scale.y = 1.0
                raw_marker.scale.z = 5.0
                raw_marker.color.r = 1.0 if target == "em" else 0.0
                raw_marker.color.g = 1.0 if target == "mag" else 0.0
                raw_marker.color.b = 1.0
                raw_marker.color.a = 0.8
                self.anomaly_pub.publish(raw_marker)

def main(args=None):
    rclpy.init(args=args)
    node = SimulationDriverNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
