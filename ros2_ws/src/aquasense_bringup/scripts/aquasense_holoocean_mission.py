#!/usr/bin/env python3

import math
import numpy as np

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseWithCovarianceStamped
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray, String

from holoocean_interfaces.msg import AgentCommand
from holoocean_interfaces.msg import DVLSensorRange


# ============================================================
# AQUASENSE — HOLOOCEAN SEAFLOOR SURVEY
#
# IMPORTANT:
# HoloOcean ROS coordinates are used directly.
#
# Surface is approximately Z = 0 in the verified
# LocationSensor output.
#
# Positive Z = up
# Negative Z = underwater
#
# Mission:
#   SURFACE
#       ↓
#   DESCENT
#       ↓
#   DVL bottom detection
#       ↓
#   3.5 m bottom standoff
#       ↓
#   SURVEY
#
# ============================================================


# ============================================================
# HOLOOCEAN COORDINATE FRAME
# ============================================================

SURFACE_Z = 0.0

MIN_BOTTOM_CLEARANCE = 3.0
TARGET_BOTTOM_CLEARANCE = 3.5
BOTTOM_TOLERANCE = 0.30

MAX_OPERATIONAL_DEPTH = 1000.0


# ============================================================
# DVL
# ============================================================

DVL_MAX_RANGE = 49.5
DVL_MIN_RANGE = 0.05

DVL_ELEVATION_DEG = 22.5

DVL_VERTICAL_FACTOR = math.cos(
    math.radians(DVL_ELEVATION_DEG)
)


# ============================================================
# OBSTACLE SAFETY
# ============================================================

WALL_MIN_CLEARANCE = 3.0
WALL_DETECTION_RANGE = 10.0
WALL_MAX_SENSOR_RANGE = 35.0


# ============================================================
# CONTROL
# ============================================================

DESCENT_STEP = 1.0
VERTICAL_STEP_MAX = 1.0

LANE_LENGTH = 2000.0
LANE_SPACING = 25.0

SURFACE_HOLD_TIME = 3.0


class AquaSenseMission(Node):

    def __init__(self):

        super().__init__(
            "aquasense_holoocean_mission"
        )

        # ====================================================
        # LIVE VEHICLE STATE
        # ====================================================

        self.x = 0.0
        self.y = 0.0
        self.world_z = SURFACE_Z

        self.depth = 0.0

        self.heading = 0.0

        self.have_pose = False

        # ====================================================
        # SURVEY ORIGIN
        #
        # Captured from the actual HoloOcean vehicle position.
        # No hard-coded 35/-40.5 coordinates.
        # ====================================================

        self.survey_origin_x = None
        self.survey_origin_y = None

        self.survey_min_x = None
        self.survey_max_x = None
        self.survey_min_y = None
        self.survey_max_y = None

        # ====================================================
        # DVL
        # ====================================================

        self.dvl = np.zeros(
            4,
            dtype=float
        )

        self.have_dvl = False
        self.filtered_standoff = None

        # ====================================================
        # OBSTACLE SCANNER
        # ====================================================

        self.scan_ranges = None

        self.scan_angle_min = 0.0
        self.scan_angle_increment = 0.0

        self.have_scan = False

        self.closest_obstacle = None
        self.obstacle_angle = None

        # ====================================================
        # MISSION STATE
        # ====================================================

        self.phase = "WAIT_FOR_POSE"

        self.surface_start = None
        self.bottom_lock_time = None

        # ====================================================
        # SURVEY STATE
        # ====================================================

        self.lane_y = None
        self.lane_direction = 1

        self.survey_started = False

        # ====================================================
        # COMMAND
        # ====================================================

        self.command_pub = self.create_publisher(
            AgentCommand,
            "/holoocean/command/agent",
            20
        )

        self.phase_pub = self.create_publisher(
            String,
            "/aquasense/mission_phase",
            10
        )

        # ====================================================
        # HOLOOCEAN LOCATION
        # ====================================================

        self.create_subscription(
            PoseWithCovarianceStamped,
            "/holoocean/auv0/LocationSensor",
            self.pose_callback,
            20
        )

        # ====================================================
        # DVL
        # ====================================================

        self.create_subscription(
            DVLSensorRange,
            "/holoocean/auv0/DVLSensorRange",
            self.dvl_callback,
            20
        )

        # ====================================================
        # OBSTACLE SCANNER
        # ====================================================

        self.create_subscription(
            LaserScan,
            "/holoocean/auv0/ObstacleRangeFinder",
            self.scan_callback,
            20
        )

        # ====================================================
        # CONTROL LOOP
        # ====================================================

        self.timer = self.create_timer(
            0.10,
            self.control_loop
        )

        # ====================================================
        # LOG
        # ====================================================

        self.get_logger().info("")
        self.get_logger().info(
            "=================================================="
        )
        self.get_logger().info(
            " AQUASENSE HOLOOCEAN SEAFLOOR SURVEY"
        )
        self.get_logger().info(
            "=================================================="
        )
        self.get_logger().info(
            "COORDINATE FRAME: HOLOOCEAN ROS WORLD"
        )
        self.get_logger().info(
            "SURFACE Z: 0.0 m"
        )
        self.get_logger().info(
            "TARGET BOTTOM STANDOFF: 3.5 m"
        )
        self.get_logger().info(
            "MINIMUM BOTTOM CLEARANCE: 3.0 m"
        )
        self.get_logger().info(
            "SURVEY SIZE: 2000 m x 2000 m"
        )
        self.get_logger().info(
            "DVL: REAL-TIME SEAFLOOR STANDOFF"
        )
        self.get_logger().info(
            "=================================================="
        )


    # ========================================================
    # LOCATION
    # ========================================================

    def pose_callback(self, msg):

        try:

            p = msg.pose.pose.position

            self.x = float(p.x)
            self.y = float(p.y)
            self.world_z = float(p.z)

            # HoloOcean: positive Z = up.
            # Therefore underwater depth is -Z.
            self.depth = max(
                0.0,
                -self.world_z
            )

            self.have_pose = True

            # Capture actual deployment point once.
            if self.survey_origin_x is None:

                self.survey_origin_x = self.x
                self.survey_origin_y = self.y

                # Verified HoloOcean world survey limits.
                # Exact 2 km x 2 km area.
                self.survey_min_x = -1000.0
                self.survey_max_x = 1000.0
                self.survey_min_y = -1000.0
                self.survey_max_y = 1000.0

                self.get_logger().info(
                    "SURVEY ORIGIN LOCKED"
                )

                self.get_logger().info(
                    f"ORIGIN X={self.survey_origin_x:.2f} "
                    f"Y={self.survey_origin_y:.2f}"
                )

        except Exception as exc:

            self.get_logger().error(
                f"Location callback error: {exc}"
            )


    # ========================================================
    # DVL
    # ========================================================

    def dvl_callback(self, msg):

        try:

            values = np.asarray(
                msg.range[:4],
                dtype=float
            )

        except Exception:

            return

        if len(values) != 4:

            return

        self.dvl = values

        self.have_dvl = True


    # ========================================================
    # LASER SCAN
    # ========================================================

    def scan_callback(self, msg):

        if len(msg.ranges) == 0:

            return

        self.scan_ranges = np.asarray(
            msg.ranges,
            dtype=float
        )

        self.scan_angle_min = float(
            msg.angle_min
        )

        self.scan_angle_increment = float(
            msg.angle_increment
        )

        self.have_scan = True

        valid = (
            np.isfinite(self.scan_ranges)
            &
            (self.scan_ranges > 0.05)
            &
            (self.scan_ranges < WALL_MAX_SENSOR_RANGE)
        )

        if np.any(valid):

            indices = np.where(valid)[0]

            nearest_index = indices[
                np.argmin(
                    self.scan_ranges[indices]
                )
            ]

            self.closest_obstacle = float(
                self.scan_ranges[nearest_index]
            )

            self.obstacle_angle = (
                self.scan_angle_min
                +
                nearest_index *
                self.scan_angle_increment
            )

        else:

            self.closest_obstacle = None
            self.obstacle_angle = None


    # ========================================================
    # DVL STANDOFF
    # ========================================================

    def get_standoff(self):

        if not self.have_dvl:

            return None

        valid = self.dvl[
            np.isfinite(self.dvl)
            &
            (self.dvl > DVL_MIN_RANGE)
            &
            (self.dvl < DVL_MAX_RANGE)
        ]

        if len(valid) == 0:

            self.filtered_standoff = None

            return None

        closest = float(
            np.min(valid)
        )

        vertical = (
            closest *
            DVL_VERTICAL_FACTOR
        )

        raw = max(
            0.0,
            vertical
        )

        if self.filtered_standoff is None:

            self.filtered_standoff = raw

        else:

            alpha = 0.35

            self.filtered_standoff = (
                alpha * raw
                +
                (1.0 - alpha)
                * self.filtered_standoff
            )

        return self.filtered_standoff


    # ========================================================
    # OBSTACLE VECTOR
    # ========================================================

    def obstacle_vector(self):

        if not self.have_scan:

            return 0.0, 0.0, False

        ranges = self.scan_ranges

        if ranges is None:

            return 0.0, 0.0, False

        rep_x = 0.0
        rep_y = 0.0

        hard = False
        valid_count = 0

        for i, r in enumerate(ranges):

            if not np.isfinite(r):
                continue

            if r <= 0.05:
                continue

            if r > WALL_DETECTION_RANGE:
                continue

            angle = (
                self.scan_angle_min
                +
                i *
                self.scan_angle_increment
            )

            ox = math.cos(angle)
            oy = math.sin(angle)

            weight = (
                WALL_DETECTION_RANGE - r
            ) / WALL_DETECTION_RANGE

            weight = max(
                0.0,
                min(1.0, weight)
            )

            weight = weight ** 2

            rep_x -= ox * weight
            rep_y -= oy * weight

            valid_count += 1

            if r < WALL_MIN_CLEARANCE:

                hard = True

        if valid_count == 0:

            return 0.0, 0.0, False

        magnitude = math.hypot(
            rep_x,
            rep_y
        )

        if magnitude < 1e-6:

            return 0.0, 0.0, hard

        rep_x /= magnitude
        rep_y /= magnitude

        c = math.cos(self.heading)
        s = math.sin(self.heading)

        world_x = (
            c * rep_x -
            s * rep_y
        )

        world_y = (
            s * rep_x +
            c * rep_y
        )

        return world_x, world_y, hard


    # ========================================================
    # SAFE TARGET
    # ========================================================

    def safe_target(
        self,
        target_x,
        target_y
    ):

        if (
            self.survey_min_x is None
            or self.survey_max_x is None
            or self.survey_min_y is None
            or self.survey_max_y is None
        ):

            return (
                target_x,
                target_y,
                False
            )

        ox, oy, hard = self.obstacle_vector()

        if self.closest_obstacle is None:

            return (
                target_x,
                target_y,
                False
            )

        if self.closest_obstacle >= WALL_DETECTION_RANGE:

            return (
                target_x,
                target_y,
                False
            )

        distance = self.closest_obstacle

        strength = max(
            0.0,
            min(
                1.0,
                (
                    WALL_DETECTION_RANGE -
                    distance
                )
                /
                WALL_DETECTION_RANGE
            )
        )

        if hard:

            strength = 1.0

        shift = 8.0 * strength

        target_x += ox * shift
        target_y += oy * shift

        target_x = max(
            self.survey_min_x + 3.0,
            min(
                self.survey_max_x - 3.0,
                target_x
            )
        )

        target_y = max(
            self.survey_min_y + 3.0,
            min(
                self.survey_max_y - 3.0,
                target_y
            )
        )

        return (
            target_x,
            target_y,
            hard
        )


    # ========================================================
    # COMMAND
    # ========================================================

    def send_command(
        self,
        x,
        y,
        z,
        yaw=None
    ):

        if yaw is None:

            yaw = self.heading

        msg = AgentCommand()

        msg.header.frame_id = "auv0"

        # HoveringAUV PID control scheme:
        # [x, y, z, roll, pitch, yaw]

        msg.command = [
            float(x),
            float(y),
            float(z),
            0.0,
            0.0,
            float(yaw)
        ]

        self.command_pub.publish(msg)


    # ========================================================
    # SURFACE
    # ========================================================

    def surface_phase(self):

        if not self.have_pose:

            return

        # Hold current horizontal deployment position.
        self.send_command(
            self.x,
            self.y,
            SURFACE_Z,
            self.heading
        )

        if self.surface_start is None:

            self.surface_start = (
                self.get_clock().now()
            )

            return

        elapsed = (
            self.get_clock().now()
            -
            self.surface_start
        ).nanoseconds / 1e9

        # IMPORTANT:
        # Actual HoloOcean surface is approximately Z=0,
        # verified from LocationSensor.
        if elapsed >= SURFACE_HOLD_TIME:

            self.phase = "DESCENT"

            self.get_logger().info(
                "================================================"
            )

            self.get_logger().info(
                "SURFACE LOCKED"
            )

            self.get_logger().info(
                "STARTING REAL DESCENT"
            )

            self.get_logger().info(
                f"START POSITION "
                f"X={self.x:.2f} "
                f"Y={self.y:.2f} "
                f"Z={self.world_z:.2f}"
            )

            self.get_logger().info(
                "================================================"
            )


    # ========================================================
    # DESCENT
    # ========================================================

    def descent(self):

        if not self.have_pose:

            return

        # Keep current horizontal position during descent.
        tx = self.x
        ty = self.y

        # Detect bottom using real DVL.
        stand = self.get_standoff()

        if stand is not None:

            self.get_logger().info(
                f"DVL BOTTOM RANGE = "
                f"{stand:.2f} m"
            )

            # If already at/under desired standoff,
            # switch to bottom-following.
            if stand <= (
                TARGET_BOTTOM_CLEARANCE +
                BOTTOM_TOLERANCE
            ):

                self.phase = "SEAFLOOR_APPROACH"

                self.bottom_lock_time = None

                self.get_logger().info(
                    "DVL SEAFLOOR DETECTED"
                )

                return

        # Safety depth limit.
        if self.depth >= MAX_OPERATIONAL_DEPTH:

            self.get_logger().error(
                "1000 m SAFETY LIMIT REACHED"
            )

            self.phase = "HOLD"

            return

        # Descend by a small step.
        next_depth = min(
            self.depth + DESCENT_STEP,
            MAX_OPERATIONAL_DEPTH
        )

        target_z = -next_depth

        self.send_command(
            tx,
            ty,
            target_z,
            self.heading
        )


    # ========================================================
    # SEAFLOOR APPROACH
    # ========================================================

    def seafloor_approach(self):

        if not self.have_pose:

            return

        stand = self.get_standoff()

        if stand is None:

            self.get_logger().warn(
                "DVL BOTTOM LOST -> RESUMING DESCENT"
            )

            self.phase = "DESCENT"

            return

        tx = self.x
        ty = self.y

        # ----------------------------------------------------
        # TOO CLOSE TO SEAFLOOR
        # Move UP.
        # ----------------------------------------------------

        if stand < MIN_BOTTOM_CLEARANCE:

            correction = min(
                VERTICAL_STEP_MAX,
                max(
                    0.5,
                    TARGET_BOTTOM_CLEARANCE - stand
                )
            )

            target_z = (
                self.world_z +
                correction
            )

            self.send_command(
                tx,
                ty,
                target_z,
                self.heading
            )

            self.bottom_lock_time = None

            return

        # ----------------------------------------------------
        # TOO FAR FROM SEAFLOOR
        # Move DOWN.
        # ----------------------------------------------------

        if stand > (
            TARGET_BOTTOM_CLEARANCE +
            BOTTOM_TOLERANCE
        ):

            correction = min(
                VERTICAL_STEP_MAX,
                stand -
                TARGET_BOTTOM_CLEARANCE
            )

            target_z = (
                self.world_z -
                correction
            )

            self.send_command(
                tx,
                ty,
                target_z,
                self.heading
            )

            self.bottom_lock_time = None

            return

        # ----------------------------------------------------
        # CORRECT 3.5 m STANDOFF
        # ----------------------------------------------------

        self.send_command(
            tx,
            ty,
            self.world_z,
            self.heading
        )

        if self.bottom_lock_time is None:

            self.bottom_lock_time = (
                self.get_clock().now()
            )

        lock_time = (
            self.get_clock().now()
            -
            self.bottom_lock_time
        ).nanoseconds / 1e9

        if lock_time >= 3.0:

            self.phase = "SURVEY"

            self.survey_started = True

            self.lane_y = (
                self.survey_min_y
            )

            self.lane_direction = 1

            self.get_logger().info(
                "================================================"
            )

            self.get_logger().info(
                "3.5 m SEAFLOOR ALTITUDE LOCKED"
            )

            self.get_logger().info(
                f"DEPTH = {self.depth:.2f} m"
            )

            self.get_logger().info(
                "STARTING 2 km x 2 km SURVEY"
            )

            self.get_logger().info(
                "================================================"
            )


    # ========================================================
    # SURVEY
    # ========================================================

    def survey(self):

        if not self.have_pose:

            return

        if self.lane_y is None:

            self.lane_y = self.survey_min_y

        # ====================================================
        # Maintain seafloor standoff first.
        # ====================================================

        stand = self.get_standoff()

        if stand is None:

            self.get_logger().warn(
                "DVL LOST DURING SURVEY -> HOLDING"
            )

            self.send_command(
                self.x,
                self.y,
                self.world_z,
                self.heading
            )

            return

        # ====================================================
        # Vertical terrain following.
        # ====================================================

        target_z = self.world_z

        if stand < MIN_BOTTOM_CLEARANCE:

            correction = min(
                VERTICAL_STEP_MAX,
                max(
                    0.5,
                    TARGET_BOTTOM_CLEARANCE - stand
                )
            )

            target_z = (
                self.world_z +
                correction
            )

        elif stand > (
            TARGET_BOTTOM_CLEARANCE +
            BOTTOM_TOLERANCE
        ):

            correction = min(
                VERTICAL_STEP_MAX,
                stand -
                TARGET_BOTTOM_CLEARANCE
            )

            target_z = (
                self.world_z -
                correction
            )

        # ====================================================
        # Horizontal lawnmower survey.
        # ====================================================

        if self.lane_direction > 0:

            target_x = (
                self.survey_max_x
            )

        else:

            target_x = (
                self.survey_min_x
            )

        target_y = self.lane_y

        target_x, target_y, hard = (
            self.safe_target(
                target_x,
                target_y
            )
        )

        # ====================================================
        # Hard obstacle: hold vertical position and avoid.
        # ====================================================

        if hard:

            self.send_command(
                target_x,
                target_y,
                target_z,
                self.heading
            )

            return

        # ====================================================
        # Normal survey command.
        # ====================================================

        self.send_command(
            target_x,
            target_y,
            target_z,
            self.heading
        )

        # ====================================================
        # Lane completion.
        # ====================================================

        reached_x = False

        if self.lane_direction > 0:

            if self.x >= (
                self.survey_max_x - 5.0
            ):

                reached_x = True

        else:

            if self.x <= (
                self.survey_min_x + 5.0
            ):

                reached_x = True

        if reached_x:

            next_lane_y = (
                self.lane_y +
                LANE_SPACING
            )

            if next_lane_y > (
                self.survey_max_y
            ):

                self.phase = "COMPLETE"

                self.get_logger().info(
                    "================================================"
                )

                self.get_logger().info(
                    "AQUASENSE SURVEY COMPLETE"
                )

                self.get_logger().info(
                    "================================================"
                )

                return

            self.lane_y = next_lane_y

            self.lane_direction *= -1

            self.get_logger().info(
                f"SURVEY LANE CHANGE -> "
                f"Y={self.lane_y:.2f}"
            )


    # ========================================================
    # HOLD
    # ========================================================

    def hold(self):

        if not self.have_pose:

            return

        self.send_command(
            self.x,
            self.y,
            self.world_z,
            self.heading
        )


    # ========================================================
    # COMPLETE
    # ========================================================

    def complete(self):

        if not self.have_pose:

            return

        self.send_command(
            self.x,
            self.y,
            self.world_z,
            self.heading
        )


    # ========================================================
    # CONTROL LOOP
    # ========================================================

    def control_loop(self):

        phase_msg = String()
        phase_msg.data = self.phase
        self.phase_pub.publish(phase_msg)

        if self.phase == "WAIT_FOR_POSE":

            if self.have_pose:

                self.phase = "SURFACE"

                self.surface_start = (
                    self.get_clock().now()
                )

                self.get_logger().info(
                    "HOLOOCEAN POSE RECEIVED"
                )

            return

        if self.phase == "SURFACE":

            self.surface_phase()

        elif self.phase == "DESCENT":

            self.descent()

        elif self.phase == "SEAFLOOR_APPROACH":

            self.seafloor_approach()

        elif self.phase == "SURVEY":

            self.survey()

        elif self.phase == "HOLD":

            self.hold()

        elif self.phase == "COMPLETE":

            self.complete()


# ============================================================
# MAIN
# ============================================================

def main(args=None):

    rclpy.init(args=args)

    node = AquaSenseMission()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == "__main__":

    main()
