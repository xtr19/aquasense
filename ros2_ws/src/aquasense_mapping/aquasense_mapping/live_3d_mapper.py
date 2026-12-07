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


class Live3DMapper(Node):

    # ============================================================
    # FIXED WORLD / SURVEY DEFINITION
    # ============================================================

    SURFACE_Z = -292.5

    DEPLOY_X = 35.0
    DEPLOY_Y = -40.5

    SURVEY_HALF_SIZE = 1000.0

    X_MIN = DEPLOY_X - SURVEY_HALF_SIZE
    X_MAX = DEPLOY_X + SURVEY_HALF_SIZE

    Y_MIN = DEPLOY_Y - SURVEY_HALF_SIZE
    Y_MAX = DEPLOY_Y + SURVEY_HALF_SIZE

    # ============================================================
    # MAP PARAMETERS
    # ============================================================

    MEASUREMENT_RESOLUTION = 10.0
    DISPLAY_RESOLUTION = 20.0

    INTERPOLATION_RADIUS = 80.0

    MAX_TERRAIN_CELLS = 30000
    MAX_PATH_POINTS = 12000
    MAX_TARGETS = 100

    # ============================================================
    # DVL
    # ============================================================

    DVL_BEAM_ANGLE_DEG = 22.5

    # ============================================================
    # POSITION SAFETY
    # ============================================================

    MAX_POSITION_JUMP = 30.0

    # ============================================================
    # STATE
    # ============================================================

    def __init__(self):

        super().__init__('live_3d_mapper')

        self.position_valid = False

        self.x = 0.0
        self.y = 0.0
        self.world_z = self.SURFACE_Z
        self.depth = 0.0

        self.dvl_standoff = float('nan')

        self.fusion_confidence = 0.0
        self.ai_confidence = 0.0
        self.ai_prediction = 1.0

        self.fusion_status = "UNKNOWN"
        self.mission_phase = "UNKNOWN"

        self.last_x = None
        self.last_y = None
        self.last_z = None

        # ========================================================
        # RAW MEASUREMENT GRID
        #
        # key = (grid_x, grid_y)
        #
        # value:
        # [x, y, z, prospectivity, count]
        # ========================================================

        self.cells = {}

        # ========================================================
        # TRAJECTORY
        # ========================================================

        self.path_points = deque(
            maxlen=self.MAX_PATH_POINTS
        )

        self.last_path_x = None
        self.last_path_y = None

        # ========================================================
        # PUBLISHERS
        # ========================================================

        self.terrain_pub = self.create_publisher(
            Marker,
            '/aquasense/seafloor_mesh',
            2
        )

        self.terrain_cloud_pub = self.create_publisher(
            PointCloud2,
            '/aquasense/seafloor_pointcloud',
            2
        )

        self.prospectivity_pub = self.create_publisher(
            PointCloud2,
            '/aquasense/prospectivity_map',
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

        self.target_pub = self.create_publisher(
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

        self.depth_label_pub = self.create_publisher(
            Marker,
            '/aquasense/map_information',
            2
        )

        # ========================================================
        # SUBSCRIBERS
        # ========================================================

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

        # ========================================================
        # PUBLISH TIMER
        # ========================================================

        self.create_timer(
            0.5,
            self.publish_everything
        )

        self.get_logger().info(
            "============================================================"
        )
        self.get_logger().info(
            " AQUASENSE LIVE 3D SEAFLOOR MAPPING ENGINE"
        )
        self.get_logger().info(
            "============================================================"
        )
        self.get_logger().info(
            "Survey size             : 2000 m x 2000 m"
        )
        self.get_logger().info(
            "Measurement resolution  : 10 m"
        )
        self.get_logger().info(
            "Display resolution      : 20 m"
        )
        self.get_logger().info(
            "Bathymetry              : ENABLED"
        )
        self.get_logger().info(
            "DVL seafloor            : ENABLED"
        )
        self.get_logger().info(
            "Fusion prospectivity    : ENABLED"
        )
        self.get_logger().info(
            "AI prospectivity        : ENABLED"
        )
        self.get_logger().info(
            "3D terrain surface      : ENABLED"
        )
        self.get_logger().info(
            "3D anomaly targets      : ENABLED"
        )
        self.get_logger().info(
            "Live trajectory         : ENABLED"
        )
        self.get_logger().info(
            "============================================================"
        )

    # ============================================================
    # POSITION
    # ============================================================

    def position_callback(self, msg):
        """
        AQUASENSE bridge position format:

            data[0] = X position [m]
            data[1] = Y position [m]
            data[2] = relative depth [m]
            data[3] = reserved
            data[4] = HoloOcean world-Z [m]

        IMPORTANT:
        HoloOcean OpenWater does NOT use Z=0 at the surface.
        Surface reference is approximately -292.5 m.
        Therefore world-Z must come from data[4], while depth
        comes from data[2].
        """

        if not hasattr(msg, "data") or len(msg.data) < 3:
            return

        try:
            x = float(msg.data[0])
            y = float(msg.data[1])

            if len(msg.data) >= 5:
                depth = float(msg.data[2])
                world_z = float(msg.data[4])
            else:
                # Backward compatibility with [x, y, world_z]
                world_z = float(msg.data[2])
                depth = max(
                    0.0,
                    float(self.SURFACE_Z) - world_z
                )

        except (ValueError, TypeError, IndexError):
            return

        # Reject impossible numerical values.
        if not all(
            __import__("math").isfinite(v)
            for v in (x, y, depth, world_z)
        ):
            return

        # Reject obviously corrupt position jumps.
        # This prevents one bad ROS sample from throwing the
        # entire 3D map thousands of metres away.
        if getattr(self, "have_position", False):
            try:
                old_x = float(self.x)
                old_y = float(self.y)

                jump = (
                    (x - old_x) ** 2 +
                    (y - old_y) ** 2
                ) ** 0.5

                if jump > 100.0:
                    return
            except Exception:
                pass

        self.x = x
        self.y = y
        self.world_z = world_z

        # Bridge depth is authoritative when supplied.
        self.depth = max(0.0, depth)

        # Keep a derived depth available for code paths that
        # depend only on world-Z.
        self.depth_from_world_z = max(
            0.0,
            float(self.SURFACE_Z) - self.world_z
        )

        self.have_position = True

        # Useful for diagnostics and trajectory logic.
        self.current_x = self.x
        self.current_y = self.y
        self.current_world_z = self.world_z
        self.current_depth = self.depth

    def dvl_callback(self, msg):

        if len(msg.data) == 0:
            return

        valid = []

        for value in msg.data:

            try:
                v = float(value)
            except Exception:
                continue

            if (
                math.isfinite(v)
                and
                0.05 < v < 50.0
            ):
                valid.append(v)

        if not valid:
            return

        # Four-beam DVL range is slanted.
        #
        # Convert beam distance to approximate vertical
        # seafloor clearance.

        correction = math.cos(
            math.radians(
                self.DVL_BEAM_ANGLE_DEG
            )
        )

        vertical = [
            v * correction
            for v in valid
        ]

        # Closest valid beam
        self.dvl_standoff = min(vertical)

        self.update_map_cell()

    # ============================================================
    # FUSION
    # ============================================================

    def fusion_callback(self, msg):

        if len(msg.data) < 8:
            return

        try:
            value = float(msg.data[7])
        except Exception:
            return

        if not math.isfinite(value):
            return

        self.fusion_confidence = max(
            0.0,
            min(1.0, value)
        )

        self.update_map_cell()

    # ============================================================
    # AI
    # ============================================================

    def ai_callback(self, msg):

        if len(msg.data) < 7:
            return

        try:
            prediction = float(msg.data[4])
            confidence = float(msg.data[6])
        except Exception:
            return

        if not math.isfinite(confidence):
            confidence = 0.0

        self.ai_prediction = prediction

        self.ai_confidence = max(
            0.0,
            min(1.0, confidence)
        )

        self.update_map_cell()

    # ============================================================
    # STATUS
    # ============================================================

    def fusion_status_callback(self, msg):
        self.fusion_status = msg.data

    def status_callback(self, msg):
        self.mission_phase = msg.data

    # ============================================================
    # MAP CELL UPDATE
    # ============================================================

    def update_map_cell(self):

        if not self.position_valid:
            return

        if not math.isfinite(
            self.dvl_standoff
        ):
            return

        if not (
            0.05 <
            self.dvl_standoff <
            50.0
        ):
            return

        x = self.x
        y = self.y

        # --------------------------------------------------------
        # Keep measurements inside the 2 km survey boundary
        # --------------------------------------------------------

        if not (
            self.X_MIN <= x <= self.X_MAX
            and
            self.Y_MIN <= y <= self.Y_MAX
        ):
            return

        # --------------------------------------------------------
        # Seafloor elevation
        # --------------------------------------------------------

        seafloor_z = (
            self.world_z -
            self.dvl_standoff
        )

        # --------------------------------------------------------
        # AI + Fusion prospectivity
        # --------------------------------------------------------

        score = (
            0.45 * self.fusion_confidence
            +
            0.55 * self.ai_confidence
        )

        # AI anomaly prediction = -1
        if self.ai_prediction < 0:
            score += 0.10

        score = max(
            0.0,
            min(1.0, score)
        )

        # --------------------------------------------------------
        # Spatial cell
        # --------------------------------------------------------

        gx = math.floor(
            x / self.MEASUREMENT_RESOLUTION
        )

        gy = math.floor(
            y / self.MEASUREMENT_RESOLUTION
        )

        key = (
            gx,
            gy
        )

        if key in self.cells:

            old = self.cells[key]

            old_x = old[0]
            old_y = old[1]
            old_z = old[2]
            old_score = old[3]
            count = old[4]

            # Running terrain average

            new_z = (
                old_z * count
                +
                seafloor_z
            ) / (count + 1)

            # Preserve strongest evidence

            new_score = max(
                old_score * 0.90,
                score
            )

            self.cells[key] = [
                old_x,
                old_y,
                new_z,
                new_score,
                count + 1
            ]

        else:

            self.cells[key] = [
                x,
                y,
                seafloor_z,
                score,
                1
            ]

        # Safety limit

        if len(self.cells) > self.MAX_TERRAIN_CELLS:

            # Remove oldest-ish entry.
            # Python dictionaries preserve insertion order.

            first_key = next(
                iter(self.cells)
            )

            del self.cells[first_key]

    # ============================================================
    # IDW TERRAIN INTERPOLATION
    # ============================================================

    def interpolate(self, x, y):

        gx = math.floor(
            x / self.MEASUREMENT_RESOLUTION
        )

        gy = math.floor(
            y / self.MEASUREMENT_RESOLUTION
        )

        radius_cells = int(
            self.INTERPOLATION_RADIUS
            /
            self.MEASUREMENT_RESOLUTION
        )

        samples = []

        for ix in range(
            gx - radius_cells,
            gx + radius_cells + 1
        ):

            for iy in range(
                gy - radius_cells,
                gy + radius_cells + 1
            ):

                key = (
                    ix,
                    iy
                )

                if key not in self.cells:
                    continue

                cell = self.cells[key]

                cx = cell[0]
                cy = cell[1]
                cz = cell[2]
                score = cell[3]

                d = math.sqrt(
                    (x - cx) ** 2
                    +
                    (y - cy) ** 2
                )

                if d <= self.INTERPOLATION_RADIUS:

                    if d < 0.001:

                        return (
                            cz,
                            score
                        )

                    weight = 1.0 / (
                        d * d
                    )

                    samples.append(
                        (
                            weight,
                            cz,
                            score
                        )
                    )

        if len(samples) < 1:
            return None

        total_weight = sum(
            s[0] for s in samples
        )

        if total_weight <= 0:
            return None

        z = sum(
            s[0] * s[1]
            for s in samples
        ) / total_weight

        score = sum(
            s[0] * s[2]
            for s in samples
        ) / total_weight

        return (
            z,
            max(
                0.0,
                min(1.0, score)
            )
        )

    # ============================================================
    # RGB COLOR
    # ============================================================

    def depth_color(
        self,
        normalized
    ):

        normalized = max(
            0.0,
            min(1.0, normalized)
        )

        # Blue -> cyan -> green -> yellow -> red

        h = (
            240.0
            -
            normalized * 240.0
        )

        s = 1.0
        v = 1.0

        c = v * s
        hp = h / 60.0

        xx = c * (
            1.0
            -
            abs(
                (hp % 2.0)
                -
                1.0
            )
        )

        m = v - c

        if 0 <= hp < 1:
            r, g, b = c, xx, 0

        elif 1 <= hp < 2:
            r, g, b = xx, c, 0

        elif 2 <= hp < 3:
            r, g, b = 0, c, xx

        elif 3 <= hp < 4:
            r, g, b = 0, xx, c

        elif 4 <= hp < 5:
            r, g, b = xx, 0, c

        else:
            r, g, b = c, 0, xx

        return (
            int(
                (r + m) * 255
            ),
            int(
                (g + m) * 255
            ),
            int(
                (b + m) * 255
            )
        )

    def prospectivity_color(
        self,
        score
    ):

        score = max(
            0.0,
            min(1.0, score)
        )

        # Low = blue
        # Medium = yellow
        # High = red

        if score < 0.5:

            t = score * 2.0

            r = int(
                255 * t
            )

            g = int(
                255 * t
            )

            b = 255

        else:

            t = (
                score - 0.5
            ) * 2.0

            r = 255

            g = int(
                255 * (
                    1.0 - t
                )
            )

            b = int(
                255 * (
                    1.0 - t
                )
            )

        return (
            r,
            g,
            b
        )

    # ============================================================
    # GENERIC RGB CLOUD
    # ============================================================

    def make_rgb_cloud(
        self,
        points
    ):

        header = Header()

        header.stamp = (
            self.get_clock()
            .now()
            .to_msg()
        )

        header.frame_id = "world"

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

        for x, y, z, r, g, b in points:

            rgb = (
                (int(r) << 16)
                |
                (int(g) << 8)
                |
                int(b)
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

    # ============================================================
    # BUILD INTERPOLATED TERRAIN
    # ============================================================

    def build_display_surface(self):

        if len(self.cells) < 1:
            return []

        # --------------------------------------------------------
        # IMPORTANT:
        #
        # Do NOT require a complete rectangular grid.
        # Real-time mapping must display partial surveyed terrain.
        # --------------------------------------------------------

        surface = []

        # Use every measured cell first.
        for cell in self.cells.values():

            x, y, z, score, count = cell

            if not (
                math.isfinite(x)
                and math.isfinite(y)
                and math.isfinite(z)
            ):
                continue

            surface.append(
                (
                    x,
                    y,
                    z,
                    score
                )
            )

        # --------------------------------------------------------
        # Add interpolated points around the actual surveyed area.
        #
        # This makes a continuous-looking terrain as the vehicle
        # progresses instead of waiting for a perfect grid.
        # --------------------------------------------------------

        if len(self.cells) >= 3:

            xs = [
                c[0]
                for c in self.cells.values()
            ]

            ys = [
                c[1]
                for c in self.cells.values()
            ]

            min_x = min(xs)
            max_x = max(xs)

            min_y = min(ys)
            max_y = max(ys)

            step = self.DISPLAY_RESOLUTION

            # Limit interpolation to a reasonable live area.
            # It expands naturally as the AUV moves.
            min_x = max(
                self.X_MIN,
                min_x - self.INTERPOLATION_RADIUS
            )

            max_x = min(
                self.X_MAX,
                max_x + self.INTERPOLATION_RADIUS
            )

            min_y = max(
                self.Y_MIN,
                min_y - self.INTERPOLATION_RADIUS
            )

            max_y = min(
                self.Y_MAX,
                max_y + self.INTERPOLATION_RADIUS
            )

            x = (
                math.floor(
                    min_x / step
                ) * step
            )

            while x <= max_x:

                y = (
                    math.floor(
                        min_y / step
                    ) * step
                )

                while y <= max_y:

                    result = self.interpolate(
                        x,
                        y
                    )

                    if result is not None:

                        z, score = result

                        # Don't duplicate exact measurement cells.
                        gx = math.floor(
                            x /
                            self.MEASUREMENT_RESOLUTION
                        )

                        gy = math.floor(
                            y /
                            self.MEASUREMENT_RESOLUTION
                        )

                        key = (
                            gx,
                            gy
                        )

                        if key not in self.cells:

                            surface.append(
                                (
                                    x,
                                    y,
                                    z,
                                    score
                                )
                            )

                    y += step

                x += step

        # --------------------------------------------------------
        # Safety limit
        # --------------------------------------------------------

        if len(surface) > 30000:

            # Keep measured points preferentially by using
            # the newest spatially distributed portion.
            surface = surface[-30000:]

        return surface

    # ============================================================
    # TERRAIN TRIANGLE MESH
    # ============================================================

    def build_triangle_mesh(
        self,
        surface
    ):

        if len(surface) < 4:
            return []

        grid = {}

        for x, y, z, score in surface:

            gx = round(
                x /
                self.DISPLAY_RESOLUTION
            )

            gy = round(
                y /
                self.DISPLAY_RESOLUTION
            )

            grid[
                (gx, gy)
            ] = (
                x,
                y,
                z,
                score
            )

        triangles = []

        for (
            gx,
            gy
        ), p00 in list(grid.items()):

            p10 = grid.get(
                (
                    gx + 1,
                    gy
                )
            )

            p01 = grid.get(
                (
                    gx,
                    gy + 1
                )
            )

            p11 = grid.get(
                (
                    gx + 1,
                    gy + 1
                )
            )

            if (
                p10 is None
                or
                p01 is None
                or
                p11 is None
            ):
                continue

            # Triangle 1
            triangles.append(
                (
                    p00,
                    p10,
                    p11
                )
            )

            # Triangle 2
            triangles.append(
                (
                    p00,
                    p11,
                    p01
                )
            )

        return triangles

    # ============================================================
    # TRIANGLE MARKER
    # ============================================================

    def publish_terrain_mesh(
        self,
        surface
    ):

        triangles = self.build_triangle_mesh(
            surface
        )

        marker = Marker()

        marker.header.stamp = (
            self.get_clock()
            .now()
            .to_msg()
        )

        marker.header.frame_id = "world"

        marker.ns = "aquasense_bathymetry"
        marker.id = 0

        marker.type = Marker.TRIANGLE_LIST
        marker.action = Marker.ADD

        marker.pose.orientation.w = 1.0

        marker.scale.x = 1.0
        marker.scale.y = 1.0
        marker.scale.z = 1.0

        marker.color.a = 1.0

        if not triangles:

            marker.action = Marker.DELETE

            self.terrain_pub.publish(
                marker
            )

            return

        # --------------------------------------------------------
        # Depth range
        # --------------------------------------------------------

        zs = [
            p[2]
            for p in surface
        ]

        zmin = min(zs)
        zmax = max(zs)

        zspan = max(
            0.01,
            zmax - zmin
        )

        for triangle in triangles:

            for p in triangle:

                x, y, z, score = p

                marker.points.append(
                    Point(
                        x=float(x),
                        y=float(y),
                        z=float(z)
                    )
                )

                normalized = (
                    z - zmin
                ) / zspan

                r, g, b = self.depth_color(
                    normalized
                )

                from std_msgs.msg import ColorRGBA

                marker.colors.append(
                    ColorRGBA(
                        r=r / 255.0,
                        g=g / 255.0,
                        b=b / 255.0,
                        a=0.90
                    )
                )

        self.terrain_pub.publish(
            marker
        )

    # ============================================================
    # PUBLISH TERRAIN CLOUD
    # ============================================================

    def publish_terrain_cloud(
        self,
        surface
    ):

        if not surface:
            return

        zs = [
            p[2]
            for p in surface
        ]

        zmin = min(zs)
        zmax = max(zs)

        span = max(
            0.01,
            zmax - zmin
        )

        points = []

        for x, y, z, score in surface:

            normalized = (
                z - zmin
            ) / span

            r, g, b = self.depth_color(
                normalized
            )

            points.append(
                (
                    x,
                    y,
                    z,
                    r,
                    g,
                    b
                )
            )

        self.terrain_cloud_pub.publish(
            self.make_rgb_cloud(
                points
            )
        )

    # ============================================================
    # PROSPECTIVITY CLOUD
    # ============================================================

    def publish_prospectivity(
        self,
        surface
    ):

        points = []

        for x, y, z, score in surface:

            if score < 0.10:
                continue

            r, g, b = self.prospectivity_color(
                score
            )

            # Slightly above the terrain
            points.append(
                (
                    x,
                    y,
                    z + 1.0,
                    r,
                    g,
                    b
                )
            )

        if points:

            self.prospectivity_pub.publish(
                self.make_rgb_cloud(
                    points
                )
            )

        else:

            self.prospectivity_pub.publish(
                self.make_rgb_cloud([])
            )

    # ============================================================
    # HIGH CONFIDENCE ANOMALIES
    # ============================================================

    def publish_anomalies(
        self,
        surface
    ):

        points = []

        for x, y, z, score in surface:

            if score < 0.60:
                continue

            r, g, b = (
                255,
                30,
                0
            )

            points.append(
                (
                    x,
                    y,
                    z + 2.0,
                    r,
                    g,
                    b
                )
            )

        self.anomaly_pub.publish(
            self.make_rgb_cloud(
                points
            )
        )

    # ============================================================
    # PATH
    # ============================================================

    def publish_path(self):

        msg = Path()

        msg.header.stamp = (
            self.get_clock()
            .now()
            .to_msg()
        )

        msg.header.frame_id = "world"

        for x, y, z in self.path_points:

            pose = PoseStamped()

            pose.header = msg.header

            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = z

            pose.pose.orientation.w = 1.0

            msg.poses.append(
                pose
            )

        self.path_pub.publish(
            msg
        )

    # ============================================================
    # SURVEY BOUNDARY
    # ============================================================

    def publish_boundary(self):

        marker = Marker()

        marker.header.stamp = (
            self.get_clock()
            .now()
            .to_msg()
        )

        marker.header.frame_id = "world"

        marker.ns = "aquasense_survey"
        marker.id = 0

        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD

        marker.scale.x = 3.0

        marker.color.r = 0.0
        marker.color.g = 0.8
        marker.color.b = 1.0
        marker.color.a = 0.9

        corners = [

            (
                self.X_MIN,
                self.Y_MIN
            ),

            (
                self.X_MAX,
                self.Y_MIN
            ),

            (
                self.X_MAX,
                self.Y_MAX
            ),

            (
                self.X_MIN,
                self.Y_MAX
            ),

            (
                self.X_MIN,
                self.Y_MIN
            )
        ]

        for x, y in corners:

            marker.points.append(
                Point(
                    x=x,
                    y=y,
                    z=self.SURFACE_Z
                )
            )

        self.boundary_pub.publish(
            marker
        )

    # ============================================================
    # AUV
    # ============================================================

    def publish_auv(self):

        if not self.position_valid:
            return

        marker = Marker()

        marker.header.stamp = (
            self.get_clock()
            .now()
            .to_msg()
        )

        marker.header.frame_id = "world"

        marker.ns = "aquasense_auv"
        marker.id = 0

        marker.type = Marker.SPHERE
        marker.action = Marker.ADD

        marker.pose.position.x = self.x
        marker.pose.position.y = self.y
        marker.pose.position.z = self.world_z

        marker.pose.orientation.w = 1.0

        marker.scale.x = 12.0
        marker.scale.y = 12.0
        marker.scale.z = 12.0

        marker.color.r = 1.0
        marker.color.g = 1.0
        marker.color.b = 1.0
        marker.color.a = 1.0

        self.auv_pub.publish(
            marker
        )

    # ============================================================
    # TARGET MARKERS
    # ============================================================

    def publish_targets(self):

        targets = [
            c
            for c in self.cells.values()
            if c[3] >= 0.60
        ]

        targets.sort(
            key=lambda c: c[3],
            reverse=True
        )

        targets = targets[
            :self.MAX_TARGETS
        ]

        marker = Marker()

        marker.header.stamp = (
            self.get_clock()
            .now()
            .to_msg()
        )

        marker.header.frame_id = "world"

        marker.ns = "aquasense_targets"
        marker.id = 0

        marker.type = Marker.SPHERE_LIST
        marker.action = Marker.ADD

        marker.scale.x = 18.0
        marker.scale.y = 18.0
        marker.scale.z = 18.0

        marker.color.r = 1.0
        marker.color.g = 0.03
        marker.color.b = 0.0
        marker.color.a = 0.95

        for x, y, z, score, count in targets:

            marker.points.append(
                Point(
                    x=x,
                    y=y,
                    z=z + 5.0
                )
            )

        self.target_pub.publish(
            marker
        )

    # ============================================================
    # INFORMATION PANEL
    # ============================================================

    def publish_information(self):

        if not self.position_valid:
            return

        marker = Marker()

        marker.header.stamp = (
            self.get_clock()
            .now()
            .to_msg()
        )

        marker.header.frame_id = "world"

        marker.ns = "aquasense_info"
        marker.id = 0

        marker.type = Marker.TEXT_VIEW_FACING
        marker.action = Marker.ADD

        marker.pose.position.x = self.x
        marker.pose.position.y = self.y
        marker.pose.position.z = self.world_z + 25.0

        marker.pose.orientation.w = 1.0

        marker.scale.z = 10.0

        marker.color.r = 1.0
        marker.color.g = 1.0
        marker.color.b = 1.0
        marker.color.a = 1.0

        marker.text = (
            f"AQUASENSE AUV\n"
            f"X: {self.x:.1f} m\n"
            f"Y: {self.y:.1f} m\n"
            f"Depth: {self.depth:.1f} m\n"
            f"Seafloor Z: "
            f"{self.world_z - self.dvl_standoff:.1f} m\n"
            f"DVL: {self.dvl_standoff:.1f} m\n"
            f"Fusion: "
            f"{self.fusion_confidence * 100:.1f}%\n"
            f"AI: "
            f"{self.ai_confidence * 100:.1f}%"
        )

        self.depth_label_pub.publish(
            marker
        )

    # ============================================================
    # MAIN PUBLISH
    # ============================================================

    def publish_everything(self):

        if not self.position_valid:
            return

        surface = (
            self.build_display_surface()
        )

        if surface:

            self.publish_terrain_cloud(
                surface
            )

            self.publish_terrain_mesh(
                surface
            )

            self.publish_prospectivity(
                surface
            )

            self.publish_anomalies(
                surface
            )

        self.publish_path()

        self.publish_boundary()

        self.publish_auv()

        self.publish_targets()

        self.publish_information()

        self.get_logger().info(
            f"MAP | cells={len(self.cells):5d} "
            f"surface={len(surface):5d} "
            f"X={self.x:8.1f} "
            f"Y={self.y:8.1f} "
            f"DEPTH={self.depth:7.1f}m "
            f"DVL={self.dvl_standoff:5.2f}m "
            f"FUSION={self.fusion_confidence:.2f} "
            f"AI={self.ai_confidence:.2f}"
        )


def main(args=None):

    rclpy.init(
        args=args
    )

    node = Live3DMapper()

    try:

        rclpy.spin(
            node
        )

    except KeyboardInterrupt:
        pass

    finally:

        node.destroy_node()

        rclpy.shutdown()


if __name__ == '__main__':
    main()
