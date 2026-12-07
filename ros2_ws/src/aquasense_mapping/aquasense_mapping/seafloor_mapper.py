#!/usr/bin/env python3

import math
import struct
from collections import deque

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32MultiArray, String, Header
from sensor_msgs.msg import PointCloud2, PointField
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped, Point
from visualization_msgs.msg import Marker


class AquaSenseProspectivityMapper(Node):

    SURFACE_Z = -292.5

    # 2 km x 2 km survey blueprint
    DEPLOY_X = 35.0
    DEPLOY_Y = -40.5
    SURVEY_HALF_SIZE = 1000.0

    # Mapping resolution
    GRID_RESOLUTION = 10.0

    # DVL geometry
    DVL_ANGLE_DEG = 22.5

    # Limits
    MAX_POSITION_JUMP = 30.0
    MAX_DVL = 50.0

    # Display limits
    MAX_TERRAIN_POINTS = 30000
    MAX_PROSPECTIVITY_POINTS = 15000
    MAX_PATH_POINTS = 10000
    MAX_ANOMALY_MARKERS = 100

    def __init__(self):
        super().__init__('seafloor_mapper')

        self.position = None
        self.world_z = self.SURFACE_Z
        self.depth = 0.0

        self.dvl_standoff = float('nan')

        self.fusion_confidence = 0.0
        self.ai_confidence = 0.0
        self.ai_prediction = 1.0

        self.fusion_status = "UNKNOWN"
        self.mission_phase = "UNKNOWN"

        self.have_position = False
        self.last_position = None

        self.path = deque(maxlen=self.MAX_PATH_POINTS)

        # key -> [x, y, z, prospectivity, count]
        self.terrain_cells = {}

        self.latest_measurement = None

        # ------------------------------------------------------------
        # Subscribers
        # ------------------------------------------------------------

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/position',
            self.position_callback,
            20
        )

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/dvl_range',
            self.dvl_callback,
            20
        )

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/fused_data',
            self.fusion_callback,
            20
        )

        self.create_subscription(
            Float32MultiArray,
            '/aquasense/ai_detection',
            self.ai_callback,
            20
        )

        self.create_subscription(
            String,
            '/aquasense/fusion_status',
            self.fusion_status_callback,
            20
        )

        self.create_subscription(
            String,
            '/aquasense/status',
            self.status_callback,
            20
        )

        # ------------------------------------------------------------
        # Publishers
        # ------------------------------------------------------------

        self.seafloor_pub = self.create_publisher(
            PointCloud2,
            '/aquasense/seafloor_pointcloud',
            2
        )

        self.prospectivity_pub = self.create_publisher(
            PointCloud2,
            '/aquasense/prospectivity_pointcloud',
            2
        )

        self.anomaly_pub = self.create_publisher(
            PointCloud2,
            '/aquasense/anomaly_pointcloud',
            2
        )

        self.path_pub = self.create_publisher(
            Path,
            '/aquasense/mission_path',
            2
        )

        self.marker_pub = self.create_publisher(
            Marker,
            '/aquasense/anomaly_3d_markers',
            2
        )

        self.boundary_pub = self.create_publisher(
            Marker,
            '/aquasense/survey_boundary',
            2
        )

        self.auv_pub = self.create_publisher(
            Marker,
            '/aquasense/auv_position',
            2
        )

        # ------------------------------------------------------------
        # Timers
        # ------------------------------------------------------------

        self.create_timer(0.5, self.publish_maps)

        self.get_logger().info(
            "===================================================="
        )
        self.get_logger().info(
            "AQUASENSE LIVE 3D PROSPECTIVITY MAPPER"
        )
        self.get_logger().info(
            "===================================================="
        )
        self.get_logger().info(
            "Survey area          : 2000 m x 2000 m"
        )
        self.get_logger().info(
            "Map resolution       : 10 m"
        )
        self.get_logger().info(
            "Real World-Z         : ENABLED"
        )
        self.get_logger().info(
            "Real DVL seafloor    : ENABLED"
        )
        self.get_logger().info(
            "Fusion prospectivity : ENABLED"
        )
        self.get_logger().info(
            "AI prospectivity     : ENABLED"
        )
        self.get_logger().info(
            "3D anomaly mapping  : ENABLED"
        )
        self.get_logger().info(
            "===================================================="
        )

    # ================================================================
    # CALLBACKS
    # ================================================================

    def position_callback(self, msg):

        if len(msg.data) < 5:
            return

        try:
            x = float(msg.data[0])
            y = float(msg.data[1])
            z = float(msg.data[4])
        except Exception:
            return

        if not all(math.isfinite(v) for v in (x, y, z)):
            return

        if abs(x) > 100000 or abs(y) > 100000:
            return

        # Reject impossible single-frame coordinate jumps.
        if self.last_position is not None:
            dx = x - self.last_position[0]
            dy = y - self.last_position[1]
            dz = z - self.last_position[2]

            jump = math.sqrt(dx * dx + dy * dy + dz * dz)

            if jump > self.MAX_POSITION_JUMP:
                self.get_logger().warning(
                    f"Rejected position jump: {jump:.1f} m"
                )
                return

        self.last_position = (x, y, z)
        self.position = (x, y)
        self.world_z = z

        self.depth = max(
            0.0,
            self.SURFACE_Z - self.world_z
        )

        self.have_position = True

        self.path.append(
            (x, y, z)
        )

        self.update_terrain()

    def dvl_callback(self, msg):

        if not msg.data:
            return

        values = []

        for value in msg.data:
            try:
                v = float(value)
                if math.isfinite(v) and 0.05 < v < self.MAX_DVL:
                    values.append(v)
            except Exception:
                pass

        if not values:
            return

        # Four-beam DVL ranges.
        # Convert slanted beam distance to approximate vertical clearance.
        correction = math.cos(
            math.radians(self.DVL_ANGLE_DEG)
        )

        vertical_ranges = [
            v * correction for v in values
        ]

        self.dvl_standoff = min(vertical_ranges)

        self.update_terrain()

    def fusion_callback(self, msg):

        if len(msg.data) < 8:
            return

        try:
            self.fusion_confidence = float(msg.data[7])
        except Exception:
            return

        if not math.isfinite(self.fusion_confidence):
            self.fusion_confidence = 0.0

        self.fusion_confidence = max(
            0.0,
            min(1.0, self.fusion_confidence)
        )

        self.update_terrain()

    def ai_callback(self, msg):

        if len(msg.data) < 7:
            return

        try:
            self.ai_prediction = float(msg.data[4])
            self.ai_confidence = float(msg.data[6])
        except Exception:
            return

        if not math.isfinite(self.ai_confidence):
            self.ai_confidence = 0.0

        self.ai_confidence = max(
            0.0,
            min(1.0, self.ai_confidence)
        )

        self.update_terrain()

    def fusion_status_callback(self, msg):
        self.fusion_status = msg.data

    def status_callback(self, msg):
        self.mission_phase = msg.data

    # ================================================================
    # TERRAIN + PROSPECTIVITY
    # ================================================================

    def update_terrain(self):

        if not self.have_position:
            return

        if not math.isfinite(self.dvl_standoff):
            return

        if not (0.05 < self.dvl_standoff < self.MAX_DVL):
            return

        x, y = self.position

        bottom_z = self.world_z - self.dvl_standoff

        # Combined AI + physics fusion score.
        prospectivity = (
            0.45 * self.fusion_confidence
            + 0.55 * self.ai_confidence
        )

        # Give a small boost when AI explicitly labels anomaly.
        if self.ai_prediction < 0:
            prospectivity += 0.10

        prospectivity = max(
            0.0,
            min(1.0, prospectivity)
        )

        gx = round(x / self.GRID_RESOLUTION)
        gy = round(y / self.GRID_RESOLUTION)

        key = (gx, gy)

        if key in self.terrain_cells:

            old = self.terrain_cells[key]

            count = old[4]

            # Running average terrain height.
            new_z = (
                old[2] * count + bottom_z
            ) / (count + 1)

            # Running maximum-ish prospectivity.
            new_score = max(
                old[3] * 0.85,
                prospectivity
            )

            self.terrain_cells[key] = [
                old[0],
                old[1],
                new_z,
                new_score,
                count + 1
            ]

        else:

            self.terrain_cells[key] = [
                x,
                y,
                bottom_z,
                prospectivity,
                1
            ]

        self.latest_measurement = (
            x,
            y,
            bottom_z,
            prospectivity
        )

    # ================================================================
    # COLOR
    # ================================================================

    def rainbow_color(self, value):

        value = max(0.0, min(1.0, value))

        # Blue -> cyan -> green -> yellow -> red
        h = (1.0 - value) * 240.0
        s = 1.0
        v = 1.0

        c = v * s
        hp = h / 60.0
        x = c * (1.0 - abs((hp % 2.0) - 1.0))
        m = v - c

        if 0 <= hp < 1:
            r, g, b = c, x, 0
        elif 1 <= hp < 2:
            r, g, b = x, c, 0
        elif 2 <= hp < 3:
            r, g, b = 0, c, x
        elif 3 <= hp < 4:
            r, g, b = 0, x, c
        elif 4 <= hp < 5:
            r, g, b = x, 0, c
        else:
            r, g, b = c, 0, x

        return (
            int((r + m) * 255),
            int((g + m) * 255),
            int((b + m) * 255)
        )

    # ================================================================
    # POINT CLOUD
    # ================================================================

    def make_cloud(self, points, use_rgb=False):

        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = "world"

        if use_rgb:

            fields = [
                PointField(
                    name='x',
                    offset=0,
                    datatype=PointField.FLOAT32,
                    count=1
                ),
                PointField(
                    name='y',
                    offset=4,
                    datatype=PointField.FLOAT32,
                    count=1
                ),
                PointField(
                    name='z',
                    offset=8,
                    datatype=PointField.FLOAT32,
                    count=1
                ),
                PointField(
                    name='rgb',
                    offset=12,
                    datatype=PointField.UINT32,
                    count=1
                )
            ]

            data = bytearray()

            for x, y, z, value in points:

                r, g, b = self.rainbow_color(value)

                rgb = (
                    (r << 16)
                    | (g << 8)
                    | b
                )

                data.extend(
                    struct.pack(
                        '<fffI',
                        float(x),
                        float(y),
                        float(z),
                        rgb
                    )
                )

            return PointCloud2(
                header=header,
                height=1,
                width=len(points),
                fields=fields,
                is_bigendian=False,
                point_step=16,
                row_step=16 * len(points),
                data=bytes(data),
                is_dense=True
            )

        fields = [
            PointField(
                name='x',
                offset=0,
                datatype=PointField.FLOAT32,
                count=1
            ),
            PointField(
                name='y',
                offset=4,
                datatype=PointField.FLOAT32,
                count=1
            ),
            PointField(
                name='z',
                offset=8,
                datatype=PointField.FLOAT32,
                count=1
            ),
            PointField(
                name='intensity',
                offset=12,
                datatype=PointField.FLOAT32,
                count=1
            )
        ]

        data = bytearray()

        for x, y, z, value in points:

            data.extend(
                struct.pack(
                    '<ffff',
                    float(x),
                    float(y),
                    float(z),
                    float(value)
                )
            )

        return PointCloud2(
            header=header,
            height=1,
            width=len(points),
            fields=fields,
            is_bigendian=False,
            point_step=16,
            row_step=16 * len(points),
            data=bytes(data),
            is_dense=True
        )

    # ================================================================
    # PUBLISH MAPS
    # ================================================================

    def publish_maps(self):

        now = self.get_clock().now().to_msg()

        # ------------------------------------------------------------
        # Terrain
        # ------------------------------------------------------------

        cells = list(self.terrain_cells.values())

        if cells:

            if len(cells) > self.MAX_TERRAIN_POINTS:
                cells = cells[-self.MAX_TERRAIN_POINTS:]

            zs = [
                c[2] for c in cells
                if math.isfinite(c[2])
            ]

            if zs:

                zmin = min(zs)
                zmax = max(zs)

                span = max(
                    0.01,
                    zmax - zmin
                )

                terrain_points = []

                for x, y, z, score, count in cells:

                    terrain_value = (
                        z - zmin
                    ) / span

                    terrain_points.append(
                        (
                            x,
                            y,
                            z,
                            terrain_value
                        )
                    )

                self.seafloor_pub.publish(
                    self.make_cloud(
                        terrain_points,
                        use_rgb=True
                    )
                )

                # ----------------------------------------------------
                # Prospectivity layer
                # ----------------------------------------------------

                prospectivity_points = []

                for x, y, z, score, count in cells:

                    # Only show meaningful prospectivity.
                    if score >= 0.20:

                        prospectivity_points.append(
                            (
                                x,
                                y,
                                z + 0.25,
                                score
                            )
                        )

                if len(prospectivity_points) > self.MAX_PROSPECTIVITY_POINTS:
                    prospectivity_points = prospectivity_points[
                        -self.MAX_PROSPECTIVITY_POINTS:
                    ]

                self.prospectivity_pub.publish(
                    self.make_cloud(
                        prospectivity_points,
                        use_rgb=True
                    )
                )

                # ----------------------------------------------------
                # High-confidence anomaly layer
                # ----------------------------------------------------

                anomaly_points = [
                    p for p in prospectivity_points
                    if p[3] >= 0.60
                ]

                self.anomaly_pub.publish(
                    self.make_cloud(
                        anomaly_points,
                        use_rgb=True
                    )
                )

        # ------------------------------------------------------------
        # AUV path
        # ------------------------------------------------------------

        path_msg = Path()
        path_msg.header.stamp = now
        path_msg.header.frame_id = "world"

        for x, y, z in self.path:

            pose = PoseStamped()
            pose.header = path_msg.header

            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = z

            pose.pose.orientation.w = 1.0

            path_msg.poses.append(pose)

        self.path_pub.publish(path_msg)

        # ------------------------------------------------------------
        # Survey boundary
        # ------------------------------------------------------------

        self.publish_boundary(now)

        # ------------------------------------------------------------
        # AUV marker
        # ------------------------------------------------------------

        self.publish_auv_marker(now)

        # ------------------------------------------------------------
        # Anomaly markers
        # ------------------------------------------------------------

        self.publish_anomaly_markers(now)

    # ================================================================
    # SURVEY BOUNDARY
    # ================================================================

    def publish_boundary(self, now):

        marker = Marker()

        marker.header.stamp = now
        marker.header.frame_id = "world"

        marker.ns = "aquasense_survey"
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD

        marker.scale.x = 2.0

        marker.color.r = 0.2
        marker.color.g = 0.8
        marker.color.b = 1.0
        marker.color.a = 0.8

        xmin = self.DEPLOY_X - self.SURVEY_HALF_SIZE
        xmax = self.DEPLOY_X + self.SURVEY_HALF_SIZE

        ymin = self.DEPLOY_Y - self.SURVEY_HALF_SIZE
        ymax = self.DEPLOY_Y + self.SURVEY_HALF_SIZE

        points = [
            (xmin, ymin),
            (xmax, ymin),
            (xmax, ymax),
            (xmin, ymax),
            (xmin, ymin)
        ]

        for x, y in points:

            p = Point()

            p.x = x
            p.y = y
            p.z = self.SURFACE_Z

            marker.points.append(p)

        self.boundary_pub.publish(marker)

    # ================================================================
    # AUV MARKER
    # ================================================================

    def publish_auv_marker(self, now):

        if not self.have_position:
            return

        marker = Marker()

        marker.header.stamp = now
        marker.header.frame_id = "world"

        marker.ns = "aquasense_auv"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD

        marker.pose.position.x = self.position[0]
        marker.pose.position.y = self.position[1]
        marker.pose.position.z = self.world_z

        marker.pose.orientation.w = 1.0

        marker.scale.x = 8.0
        marker.scale.y = 8.0
        marker.scale.z = 8.0

        marker.color.r = 1.0
        marker.color.g = 1.0
        marker.color.b = 1.0
        marker.color.a = 1.0

        self.auv_pub.publish(marker)

    # ================================================================
    # ANOMALY MARKERS
    # ================================================================

    def publish_anomaly_markers(self, now):

        candidates = [
            c for c in self.terrain_cells.values()
            if c[3] >= 0.60
        ]

        candidates.sort(
            key=lambda c: c[3],
            reverse=True
        )

        candidates = candidates[
            :self.MAX_ANOMALY_MARKERS
        ]

        marker = Marker()

        marker.header.stamp = now
        marker.header.frame_id = "world"

        marker.ns = "aquasense_targets"
        marker.id = 0
        marker.type = Marker.SPHERE_LIST
        marker.action = Marker.ADD

        marker.scale.x = 12.0
        marker.scale.y = 12.0
        marker.scale.z = 12.0

        marker.color.r = 1.0
        marker.color.g = 0.05
        marker.color.b = 0.0
        marker.color.a = 0.95

        for x, y, z, score, count in candidates:

            p = Point()
            p.x = x
            p.y = y
            p.z = z + 2.0

            marker.points.append(p)

        self.marker_pub.publish(marker)


def main(args=None):

    rclpy.init(args=args)

    node = AquaSenseProspectivityMapper()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
