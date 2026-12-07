#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np
import struct
import multiprocessing
from std_msgs.msg import Header
from sensor_msgs.msg import Range, PointCloud2, PointField
from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped, TransformStamped
from visualization_msgs.msg import Marker, MarkerArray
import tf2_ros

# --- MATPLOTLIB INDEPENDENT REAL-TIME MULTIPROCESS DASHBOARD ---
def run_telemetry_dashboard(pipe_conn):
    import matplotlib.pyplot as plt
    plt.ion()
    
    fig, axs = plt.subplots(2, 2, figsize=(10, 6))
    fig.canvas.manager.set_window_title('AQUASENSE Mission Dashboard (SIH 2026)')
    fig.patch.set_facecolor('#0d1117')
    
    titles = ['Deep Pressure Depth (m)', 'Fluxgate Magnetometer (nT)', 'Pulse Induction EM Volt', 'Acoustic Backscatter Intensity']
    colors = ['#00d2ff', '#ff007f', '#39ff14', '#ffaa00']
    
    buffers = {i: [] for i in range(4)}
    max_history = 100
    lines = []
    
    for i, ax in enumerate(axs.flat):
        ax.set_facecolor('#070a0f')
        ax.set_title(titles[i], color='white', fontsize=10, fontweight='bold')
        ax.tick_params(colors='white', labelsize=8)
        ax.grid(True, color='#21262d', linestyle=':')
        line, = ax.plot([], [], color=colors[i], linewidth=2)
        lines.append(line)
        
    plt.tight_layout()

    while plt.fignum_exists(fig.number):
        while pipe_conn.poll():
            try:
                packet = pipe_conn.recv()
                for i in range(4):
                    buffers[i].append(packet[i])
                    if len(buffers[i]) > max_history:
                        buffers[i].pop(0)
            except EOFError:
                break
                
        for i, line in enumerate(lines):
            if buffers[i]:
                line.set_data(np.arange(len(buffers[i])), buffers[i])
                ax = axs.flat[i]
                ax.relim()
                ax.autoscale_view()
                
        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.03)

# --- ROS 2 INTEGRATION MAPPING ENGINE ---
class CentralMapperNode(Node):
    def __init__(self):
        super().__init__('central_mapper_node')
        
        # Multiprocessing Pipeline setup
        self.p_parent, self.p_child = multiprocessing.Pipe()
        self.dash_process = multiprocessing.Process(target=run_telemetry_dashboard, args=(self.p_child,), daemon=True)
        self.dash_process.start()
        
        # Static and Dynamic TF Broadcasters
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        
        # True 3D Mesh Continuous Grid Array initialization
        self.resolution = 2.0
        self.gx = np.arange(-150.0, 150.0, self.resolution)
        self.gy = np.arange(-150.0, 150.0, self.resolution)
        self.X, self.Y = np.meshgrid(self.gx, self.gy)
        
        # Generate topographic contours
        self.Z_seafloor = -1000.0 + 10.0 * np.sin(self.X * 0.04) * np.cos(self.Y * 0.04)
        self.prospectivity = np.zeros_like(self.X)
        self.inject_hotspots()
        
        # Current active simulation clock tracking stamp
        self.latest_sim_time = self.get_clock().now().to_msg()
        
        # Updated output publishers matching old topic trees
        self.mesh_pub = self.create_publisher(PointCloud2, '/seafloor_points', 10)
        self.heatmap_pub = self.create_publisher(PointCloud2, '/aquasense/prospectivity_map', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/fused_prospects', 10)
        
        # Subscriptions
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.create_subscription(Range, '/altitude', self.altitude_callback, 10)
        
        self.timer = self.create_timer(0.2, self.publish_maps)
        self.get_logger().info("AQUASENSE Visual Core Engine Booted successfully with Auto-TF sync.")

    def inject_hotspots(self):
        hotspots = [(20.0, 30.0, 0.95), (-50.0, 40.0, 0.88)]
        for hx, hy, val in hotspots:
            d = np.sqrt((self.X - hx)**2 + (self.Y - hy)**2)
            self.prospectivity += val * np.exp(-d**2 / (2 * 15.0**2))
        self.prospectivity = np.clip(self.prospectivity, 0.0, 1.0)

    def odom_callback(self, msg: Odometry):
        self.latest_sim_time = msg.header.stamp
        
        # Dynamic structural anchoring: inject fallback root transformation frame securely
        t = TransformStamped()
        t.header.stamp = msg.header.stamp
        t.header.frame_id = 'world'
        t.child_frame_id = 'odom'
        t.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(t)
        
        # Pipeline chart data calculations
        z = msg.pose.pose.position.z
        mag_val = 45000.0 + 200.0 * np.sin(msg.pose.pose.position.y * 0.05)
        em_val = 8.0 * np.exp(-((msg.pose.pose.position.x - 20.0)**2)/200.0)
        backscatter = -35.0 + 5.0 * np.cos(msg.pose.pose.position.x * 0.1)
        
        try:
            self.p_parent.send([z, mag_val, em_val, backscatter])
        except Exception:
            pass

    def altitude_callback(self, msg: Range):
        self.latest_sim_time = msg.header.stamp

    def publish_maps(self):
        # Sync visualization array timestamps to simulation clock
        header = Header(frame_id="world", stamp=self.latest_sim_time)
        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.UINT32, count=1)
        ]
        
        buf_t = bytearray(); buf_h = bytearray()
        fX, fY, fZ, fP = self.X.flatten(), self.Y.flatten(), self.Z_seafloor.flatten(), self.prospectivity.flatten()
        
        for i in range(len(fX)):
            x, y, z, p = fX[i], fY[i], fZ[i], fP[i]
            nz = (z - (-1015.0)) / 30.0
            rgb_t = (0 << 16) | (int(max(0, min(nz*150, 255))) << 8) | int(max(0, min(100+nz*155, 255)))
            buf_t.extend(struct.pack('fffI', x, y, z, rgb_t))
            
            rgb_h = (int(p*255) << 16) | (int((1.0-abs(p-0.5)*2)*255) << 8) | int((1.0-p)*255 if p<0.8 else 0)
            buf_h.extend(struct.pack('fffI', x, y, z + 0.1, rgb_h))
            
        self.mesh_pub.publish(PointCloud2(header=header, height=1, width=len(fX), is_dense=True, fields=fields, point_step=16, row_step=16*len(fX), data=bytes(buf_t)))
        self.heatmap_pub.publish(PointCloud2(header=header, height=1, width=len(fX), is_dense=True, fields=fields, point_step=16, row_step=16*len(fX), data=bytes(buf_h)))
        
        # Publish structural display labels
        array = MarkerArray()
        t = Marker(header=header, ns="labels", id=99, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
        t.pose.position.x, t.pose.position.y, t.pose.position.z = 20.0, 30.0, -975.0
        t.scale.z = 6.0
        t.color.r = t.color.g = t.color.b = t.color.a = 1.0
        t.text = "HIGH CONFIDENCE DEPOSIT POCKET"
        array.markers.append(t)
        self.marker_pub.publish(array)

def main(args=None):
    rclpy.init(args=args)
    node = CentralMapperNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally: rclpy.shutdown()

if __name__ == '__main__':
    main()
