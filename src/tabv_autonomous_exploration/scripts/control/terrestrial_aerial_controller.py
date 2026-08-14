#!/usr/bin/env python3
import copy
import math
import threading

import rospy
import tf2_ros
from gazebo_msgs.msg import ModelState, ModelStates
from geometry_msgs.msg import Pose, PoseStamped, Quaternion, TransformStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32, String


def clamp(value, low, high):
    return max(low, min(high, value))


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def clearance_recovery_vertical_speed(
    floor_distance,
    floor_clearance,
    ceiling_distance,
    ceiling_clearance,
    recovery_speed,
):
    """下视安全线触发后优先抬高，而不是永远停在台阶上方。

    只有下方过近且上方仍满足原有净空阈值时才返回正速度；任何一侧的安全阈值
    都没有放宽。若上下同时受限，则保持悬停并交给规划器换路线或安全返航。
    """
    if not math.isfinite(float(floor_distance)):
        return 0.0
    if float(floor_distance) >= float(floor_clearance):
        return 0.0
    if math.isfinite(float(ceiling_distance)) and float(
        ceiling_distance
    ) < float(ceiling_clearance):
        return 0.0
    return max(0.0, float(recovery_speed))


def vertical_tracking_velocity(
    height_error,
    maximum_speed,
    maximum_acceleration,
    position_gain,
):
    """远处保持高速，接近高度航点时按制动距离平滑减速。"""
    error = float(height_error)
    if abs(error) <= 1e-6:
        return 0.0
    speed_limit = max(0.0, float(maximum_speed))
    acceleration = max(1e-6, float(maximum_acceleration))
    gain = max(0.1, float(position_gain))
    braking_speed = math.sqrt(2.0 * acceleration * abs(error))
    speed = min(speed_limit, gain * abs(error), braking_speed)
    return math.copysign(speed, error)


def yaw_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def quaternion_from_yaw(yaw):
    return Quaternion(z=math.sin(0.5 * yaw), w=math.cos(0.5 * yaw))


class BimodalVehicleController:
    def __init__(self):
        self.model_name = rospy.get_param("~model_name", "tabv_hybrid_robot")
        self.ground_z = rospy.get_param("~ground_z", 0.025)
        self.ground_world_heights = [
            float(value) for value in rospy.get_param(
                "~ground_world_heights", [self.ground_z, self.ground_z + 3.0]
            )
        ]
        self.rate_hz = rospy.get_param("~rate", 50.0)
        self.cmd_timeout = rospy.Duration(rospy.get_param("~cmd_timeout", 0.5))
        self.max_ground_speed = rospy.get_param("~max_ground_speed", 0.42)
        self.max_ground_yaw_rate = rospy.get_param("~max_ground_yaw_rate", 0.9)
        self.max_flight_xy_speed = rospy.get_param("~max_flight_xy_speed", 0.55)
        self.max_flight_z_speed = rospy.get_param("~max_flight_z_speed", 0.32)
        self.max_flight_yaw_rate = rospy.get_param("~max_flight_yaw_rate", 0.8)
        self.ground_heading_slow = rospy.get_param("~ground_heading_slow", 0.75)
        self.ground_heading_stop = rospy.get_param("~ground_heading_stop", 1.15)
        self.ground_heading_speed_scale = clamp(
            float(rospy.get_param("~ground_heading_speed_scale", 0.25)),
            0.05,
            1.0,
        )
        self.ground_heading_cosine_min_scale = clamp(
            float(
                rospy.get_param("~ground_heading_cosine_min_scale", 0.28)
            ),
            0.05,
            1.0,
        )
        self.front_slow_distance = rospy.get_param("~front_slow_distance", 0.75)
        self.front_stop_distance = rospy.get_param("~front_stop_distance", 0.36)
        self.front_sector_half_angle = rospy.get_param(
            "~front_sector_half_angle", 0.22
        )
        self.ceiling_clearance = rospy.get_param("~ceiling_clearance", 0.30)
        self.floor_clearance = rospy.get_param("~floor_clearance", 0.12)
        self.floor_clearance_recovery_speed = max(
            0.05,
            float(
                rospy.get_param("~floor_clearance_recovery_speed", 0.32)
            ),
        )
        self.flight_omni_stop_distance = rospy.get_param(
            "~flight_omni_stop_distance", 0.0
        )
        self.max_ground_accel = rospy.get_param("~max_ground_accel", 0.65)
        self.max_ground_decel = rospy.get_param("~max_ground_decel", 0.90)
        self.max_flight_accel = rospy.get_param("~max_flight_accel", 1.20)
        self.max_vertical_accel = rospy.get_param("~max_vertical_accel", 0.85)
        self.max_yaw_accel = rospy.get_param("~max_yaw_accel", 2.20)
        self.flight_vertical_position_gain = max(
            0.1,
            float(
                rospy.get_param("~flight_vertical_position_gain", 2.6)
            ),
        )
        self.configured_origin_pose = None
        if rospy.has_param("~origin_world_x") and rospy.has_param("~origin_world_y"):
            self.configured_origin_pose = Pose()
            self.configured_origin_pose.position.x = float(
                rospy.get_param("~origin_world_x")
            )
            self.configured_origin_pose.position.y = float(
                rospy.get_param("~origin_world_y")
            )
            self.configured_origin_pose.position.z = float(
                rospy.get_param("~origin_world_z", self.ground_z)
            )
            self.configured_origin_pose.orientation = quaternion_from_yaw(
                float(rospy.get_param("~origin_world_yaw", 0.0))
            )

        self.lock = threading.RLock()
        self.pose = None
        self.twist = Twist()
        self.origin_pose = None
        self.mapping_cmd = Twist()
        self.mapping_cmd_stamp = rospy.Time(0)
        self.setpoint = None
        self.control_active = False
        self.ground_control_enabled = True
        self.mode = "mapping"
        self.scan = None
        self.ceiling_scan = None
        self.floor_scan = None
        self.speed_limit = max(self.max_ground_speed, self.max_flight_xy_speed)
        self.last_update_stamp = rospy.Time(0)

        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()

        self.state_pub = rospy.Publisher("/gazebo/set_model_state", ModelState, queue_size=1)
        self.odom_pub = rospy.Publisher("/odom", Odometry, queue_size=10)
        self.status_pub = rospy.Publisher("/bimodal/controller_status", String, queue_size=1, latch=True)
        rospy.Subscriber("/gazebo/model_states", ModelStates, self.model_states_callback, queue_size=1)
        rospy.Subscriber("/cmd_vel", Twist, self.mapping_cmd_callback, queue_size=1)
        rospy.Subscriber("/scan", LaserScan, self.scan_callback, queue_size=1)
        rospy.Subscriber("/tof/up", LaserScan, self.ceiling_scan_callback, queue_size=1)
        rospy.Subscriber("/tof/down", LaserScan, self.floor_scan_callback, queue_size=1)
        rospy.Subscriber("/bimodal/setpoint", PoseStamped, self.setpoint_callback, queue_size=1)
        rospy.Subscriber("/bimodal/control_active", Bool, self.active_callback, queue_size=1)
        rospy.Subscriber(
            rospy.get_param(
                "~ground_control_authority_topic",
                "/active_slam/control_enabled",
            ),
            Bool,
            self.ground_control_enabled_callback,
            queue_size=1,
        )
        rospy.Subscriber("/bimodal/mode_command", String, self.mode_callback, queue_size=1)
        rospy.Subscriber(
            "/bimodal/speed_limit", Float32, self.speed_limit_callback, queue_size=1
        )

        self.timer = rospy.Timer(rospy.Duration(1.0 / max(1.0, self.rate_hz)), self.update)

    def model_states_callback(self, msg):
        try:
            index = msg.name.index(self.model_name)
        except ValueError:
            return
        with self.lock:
            if self.pose is None:
                self.pose = copy.deepcopy(msg.pose[index])
                self.twist = copy.deepcopy(msg.twist[index])
            if self.origin_pose is None:
                self.origin_pose = copy.deepcopy(
                    self.configured_origin_pose
                    if self.configured_origin_pose is not None
                    else msg.pose[index]
                )

    def mapping_cmd_callback(self, msg):
        with self.lock:
            self.mapping_cmd = copy.deepcopy(msg)
            self.mapping_cmd_stamp = rospy.Time.now()

    def scan_callback(self, msg):
        with self.lock:
            self.scan = msg

    def ceiling_scan_callback(self, msg):
        with self.lock:
            self.ceiling_scan = msg

    def floor_scan_callback(self, msg):
        with self.lock:
            self.floor_scan = msg

    def setpoint_callback(self, msg):
        with self.lock:
            self.setpoint = copy.deepcopy(msg)

    def active_callback(self, msg):
        with self.lock:
            self.control_active = bool(msg.data)

    def ground_control_enabled_callback(self, msg):
        with self.lock:
            self.ground_control_enabled = bool(msg.data)

    def mode_callback(self, msg):
        mode = (msg.data or "hold").strip().lower()
        if mode not in ("mapping", "ground", "takeoff", "flight", "landing", "hold"):
            rospy.logwarn_throttle(2.0, "Unknown bimodal mode: %s", mode)
            return
        with self.lock:
            self.mode = mode

    def speed_limit_callback(self, msg):
        with self.lock:
            self.speed_limit = max(0.0, float(msg.data))

    def sector_min(self, scan, low, high):
        if scan is None:
            return float("inf")
        best = float("inf")
        angle = scan.angle_min
        for distance in scan.ranges:
            if low <= angle <= high and math.isfinite(distance):
                best = min(best, distance)
            angle += scan.angle_increment
        return best

    def centered_sector_min(self, scan, center, half_width):
        if scan is None:
            return 0.0
        center = wrap_angle(center)
        # 有限视场外没有观测就必须视为未知，飞行器应先转向再平移。
        if (
            center - half_width < scan.angle_min
            or center + half_width > scan.angle_max
        ):
            return 0.0
        best = float("inf")
        angle = scan.angle_min
        for distance in scan.ranges:
            if (
                abs(wrap_angle(angle - center)) <= half_width
                and math.isfinite(distance)
            ):
                best = min(best, distance)
            angle += scan.angle_increment
        return best if math.isfinite(best) else 0.0

    def frame_pose(self, frame_id):
        try:
            transform = self.tf_buffer.lookup_transform(
                frame_id, "base_link", rospy.Time(0), rospy.Duration(0.03)
            )
        except Exception:
            return None
        translation = transform.transform.translation
        return translation.x, translation.y, translation.z, yaw_from_quaternion(transform.transform.rotation)

    def mapping_step(self, pose, cmd, scan, dt):
        yaw = yaw_from_quaternion(pose.orientation)
        front = self.centered_sector_min(scan, 0.0, self.front_sector_half_angle)
        speed = clamp(cmd.linear.x, -0.24, self.max_ground_speed)
        yaw_rate = clamp(cmd.angular.z, -self.max_ground_yaw_rate, self.max_ground_yaw_rate)
        if speed > 0.0 and front < self.front_stop_distance:
            speed = 0.0
        yaw = wrap_angle(yaw + yaw_rate * dt)
        pose.position.x += math.cos(yaw) * speed * dt
        pose.position.y += math.sin(yaw) * speed * dt
        pose.position.z = min(
            self.ground_world_heights,
            key=lambda height: abs(height - pose.position.z),
        )
        pose.orientation = quaternion_from_yaw(yaw)
        twist = Twist()
        twist.linear.x = speed
        twist.angular.z = yaw_rate
        return twist

    def navigation_step(self, pose, setpoint, mode, scan, dt):
        if setpoint is None:
            return Twist(), "waiting for navigation setpoint"
        target_frame = setpoint.header.frame_id or "map"
        map_pose = self.frame_pose(target_frame)
        if map_pose is None:
            return Twist(), "waiting for %s setpoint transform" % target_frame

        map_x, map_y, map_z, map_yaw = map_pose
        target = setpoint.pose.position
        dx_map = target.x - map_x
        dy_map = target.y - map_y
        dz_map = target.z - map_z
        distance_xy = math.hypot(dx_map, dy_map)

        world_yaw = yaw_from_quaternion(pose.orientation)
        map_to_world_yaw = wrap_angle(world_yaw - map_yaw)
        cos_yaw = math.cos(map_to_world_yaw)
        sin_yaw = math.sin(map_to_world_yaw)
        dx_world = cos_yaw * dx_map - sin_yaw * dy_map
        dy_world = sin_yaw * dx_map + cos_yaw * dy_map

        target_map_yaw = yaw_from_quaternion(setpoint.pose.orientation)
        target_world_yaw = wrap_angle(target_map_yaw + map_to_world_yaw)
        twist = Twist()

        if mode == "hold":
            return twist, "holding position"

        if mode == "ground":
            desired_world_yaw = math.atan2(dy_world, dx_world) if distance_xy > 0.06 else target_world_yaw
            heading_error = wrap_angle(desired_world_yaw - world_yaw)
            yaw_rate = clamp(1.8 * heading_error, -self.max_ground_yaw_rate, self.max_ground_yaw_rate)
            speed_cap = min(self.max_ground_speed, max(0.0, self.speed_limit))
            speed = min(speed_cap, 0.75 * distance_xy)
            if abs(heading_error) > self.ground_heading_stop:
                speed = 0.0
            elif abs(heading_error) > self.ground_heading_slow:
                # 中等转角采用低速滚动转向，不再逐个航点停住、原地对准后再走。
                # 前向 ToF 的停车线仍在后面独立生效，因此这里只改善连续性。
                speed *= self.ground_heading_speed_scale
            else:
                speed *= max(
                    self.ground_heading_cosine_min_scale,
                    math.cos(heading_error),
                )

            front = self.centered_sector_min(
                scan, 0.0, self.front_sector_half_angle
            )
            emergency_stop = speed > 0.0 and front < self.front_stop_distance
            if speed > 0.0 and front < self.front_stop_distance:
                speed = 0.0
            elif speed > 0.0 and front < self.front_slow_distance:
                scale = (front - self.front_stop_distance) / max(
                    0.01, self.front_slow_distance - self.front_stop_distance
                )
                speed *= clamp(scale, 0.18, 1.0)

            previous_speed = max(0.0, self.twist.linear.x)
            if emergency_stop:
                speed = 0.0
            else:
                speed = clamp(
                    speed,
                    max(0.0, previous_speed - self.max_ground_decel * dt),
                    previous_speed + self.max_ground_accel * dt,
                )
            previous_yaw_rate = self.twist.angular.z
            yaw_rate = clamp(
                yaw_rate,
                previous_yaw_rate - self.max_yaw_accel * dt,
                previous_yaw_rate + self.max_yaw_accel * dt,
            )

            world_yaw = wrap_angle(world_yaw + yaw_rate * dt)
            pose.position.x += math.cos(world_yaw) * speed * dt
            pose.position.y += math.sin(world_yaw) * speed * dt
            pose.position.z = self.ground_z + target.z
            pose.orientation = quaternion_from_yaw(world_yaw)
            twist.linear.x = speed
            twist.angular.z = yaw_rate
            return twist, "ground tracking"

        flight_speed_cap = min(
            self.max_flight_xy_speed, max(0.0, self.speed_limit)
        )
        xy_step = min(distance_xy, flight_speed_cap * dt)
        flight_emergency_stop = False
        flight_yaw_target = target_world_yaw
        if distance_xy > 0.05:
            desired_world_yaw = math.atan2(dy_world, dx_world)
            flight_yaw_target = desired_world_yaw
            flight_heading_error = abs(wrap_angle(desired_world_yaw - world_yaw))
            if flight_heading_error > 0.48:
                xy_step = 0.0
            movement_angle = wrap_angle(desired_world_yaw - world_yaw)
            front = self.centered_sector_min(
                scan, movement_angle, self.front_sector_half_angle
            )
            if front < self.front_stop_distance:
                xy_step = 0.0
                flight_emergency_stop = True
            elif front < self.front_slow_distance:
                scale = (front - self.front_stop_distance) / max(
                    0.01, self.front_slow_distance - self.front_stop_distance
                )
                xy_step *= clamp(scale, 0.15, 1.0)
        desired_vx = 0.0
        desired_vy = 0.0
        if distance_xy > 1e-6 and dt > 1e-6:
            desired_vx = dx_world / distance_xy * xy_step / dt
            desired_vy = dy_world / distance_xy * xy_step / dt
        delta_vx = desired_vx - self.twist.linear.x
        delta_vy = desired_vy - self.twist.linear.y
        delta_speed = math.hypot(delta_vx, delta_vy)
        maximum_delta = self.max_flight_accel * dt
        if delta_speed > maximum_delta > 0.0:
            scale = maximum_delta / delta_speed
            delta_vx *= scale
            delta_vy *= scale
        velocity_x = self.twist.linear.x + delta_vx
        velocity_y = self.twist.linear.y + delta_vy
        current_speed = math.hypot(velocity_x, velocity_y)
        if current_speed > 0.03:
            velocity_direction = wrap_angle(
                math.atan2(velocity_y, velocity_x) - world_yaw
            )
            velocity_clearance = self.centered_sector_min(
                scan, velocity_direction, self.front_sector_half_angle
            )
            if velocity_clearance < self.front_stop_distance:
                velocity_x = 0.0
                velocity_y = 0.0
                flight_emergency_stop = True
        omni_clearance = self.sector_min(scan, -math.pi, math.pi)
        if (
            self.flight_omni_stop_distance > 0.0
            and omni_clearance < self.flight_omni_stop_distance
        ):
            velocity_x = 0.0
            velocity_y = 0.0
            flight_emergency_stop = True
        floor_distance = self.sector_min(self.floor_scan, -math.pi, math.pi)
        floor_clearance_recovery = bool(
            mode != "landing" and floor_distance < self.floor_clearance
        )
        if mode != "landing" and floor_distance < self.floor_clearance:
            # 旧逻辑只停车却不给抬升动作，机器人会在台阶上方永久保持同高，
            # 随后被停滞计时器误判并返航。这里仍先停止水平运动，竖直通道
            # 在上方净空满足原阈值时主动恢复离地间隙。
            velocity_x = 0.0
            velocity_y = 0.0
            flight_emergency_stop = True
        if flight_emergency_stop:
            velocity_x = 0.0
            velocity_y = 0.0
        pose.position.x += velocity_x * dt
        pose.position.y += velocity_y * dt
        desired_z_velocity = vertical_tracking_velocity(
            dz_map,
            self.max_flight_z_speed,
            self.max_vertical_accel,
            self.flight_vertical_position_gain,
        )
        ceiling_distance = self.sector_min(self.ceiling_scan, -math.pi, math.pi)
        recovery_z_velocity = clearance_recovery_vertical_speed(
            floor_distance,
            self.floor_clearance,
            ceiling_distance,
            self.ceiling_clearance,
            min(
                self.floor_clearance_recovery_speed,
                self.max_flight_z_speed,
            ),
        )
        if mode != "landing" and recovery_z_velocity > 0.0:
            desired_z_velocity = max(
                desired_z_velocity, recovery_z_velocity
            )
        if desired_z_velocity > 0.0 and ceiling_distance < self.ceiling_clearance:
            desired_z_velocity = 0.0
        if (
            desired_z_velocity < 0.0
            and mode != "landing"
            and floor_distance < self.floor_clearance
        ):
            desired_z_velocity = 0.0
        z_velocity = clamp(
            desired_z_velocity,
            self.twist.linear.z - self.max_vertical_accel * dt,
            self.twist.linear.z + self.max_vertical_accel * dt,
        )
        z_step = z_velocity * dt
        pose.position.z += z_step
        if mode == "landing":
            landing_world_z = self.ground_z + target.z
            if pose.position.z < landing_world_z:
                pose.position.z = landing_world_z
                z_velocity = 0.0
        yaw_error = wrap_angle(flight_yaw_target - world_yaw)
        desired_yaw_rate = clamp(
            yaw_error / max(dt, 1e-6),
            -self.max_flight_yaw_rate,
            self.max_flight_yaw_rate,
        )
        yaw_rate = clamp(
            desired_yaw_rate,
            self.twist.angular.z - self.max_yaw_accel * dt,
            self.twist.angular.z + self.max_yaw_accel * dt,
        )
        yaw_step = yaw_rate * dt
        pose.orientation = quaternion_from_yaw(wrap_angle(world_yaw + yaw_step))
        if dt > 1e-6:
            twist.linear.x = velocity_x
            twist.linear.y = velocity_y
            twist.linear.z = z_velocity
            twist.angular.z = yaw_rate
        if floor_clearance_recovery and recovery_z_velocity > 0.0:
            return twist, "%s tracking: raising for floor clearance" % mode
        if floor_clearance_recovery:
            return twist, "%s tracking: floor/ceiling clearance constrained" % mode
        return twist, "%s tracking" % mode

    def publish_model_state(self, pose, twist):
        if rospy.is_shutdown():
            return
        state = ModelState()
        state.model_name = self.model_name
        state.reference_frame = "world"
        state.pose = pose
        state.twist = Twist()
        try:
            self.state_pub.publish(state)
        except rospy.ROSException:
            if not rospy.is_shutdown():
                raise

    def publish_odometry(self, pose, twist, stamp):
        if self.origin_pose is None or rospy.is_shutdown():
            return
        origin_yaw = yaw_from_quaternion(self.origin_pose.orientation)
        dx = pose.position.x - self.origin_pose.position.x
        dy = pose.position.y - self.origin_pose.position.y
        cos_yaw = math.cos(origin_yaw)
        sin_yaw = math.sin(origin_yaw)
        odom_x = cos_yaw * dx + sin_yaw * dy
        odom_y = -sin_yaw * dx + cos_yaw * dy
        odom_z = pose.position.z - self.ground_z
        odom_yaw = wrap_angle(yaw_from_quaternion(pose.orientation) - origin_yaw)

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_footprint"
        odom.pose.pose.position.x = odom_x
        odom.pose.pose.position.y = odom_y
        odom.pose.pose.position.z = odom_z
        odom.pose.pose.orientation = quaternion_from_yaw(odom_yaw)
        odom.twist.twist = twist
        transform = TransformStamped()
        transform.header = odom.header
        transform.child_frame_id = odom.child_frame_id
        transform.transform.translation.x = odom_x
        transform.transform.translation.y = odom_y
        transform.transform.translation.z = odom_z
        transform.transform.rotation = odom.pose.pose.orientation
        try:
            self.odom_pub.publish(odom)
            self.tf_broadcaster.sendTransform(transform)
        except rospy.ROSException:
            # rospy 关闭发布器与定时器回调存在很短的竞态窗口；退出阶段不应打印伪故障。
            if not rospy.is_shutdown():
                raise

    def update(self, event):
        now = rospy.Time.now()
        if now.is_zero():
            return
        if self.last_update_stamp == rospy.Time(0):
            dt = 1.0 / max(1.0, self.rate_hz)
        else:
            dt = (now - self.last_update_stamp).to_sec()
            if dt <= 0.0:
                return
            dt = min(0.1, dt)
        self.last_update_stamp = now
        with self.lock:
            if self.pose is None:
                return
            pose = copy.deepcopy(self.pose)
            scan = self.scan
            control_active = self.control_active
            mode = self.mode
            setpoint = copy.deepcopy(self.setpoint)
            cmd = copy.deepcopy(self.mapping_cmd)
            cmd_fresh = now - self.mapping_cmd_stamp <= self.cmd_timeout
            speed_limit = self.speed_limit
            ground_control_enabled = self.ground_control_enabled

        if control_active:
            twist, status = self.navigation_step(pose, setpoint, mode, scan, dt)
        elif not ground_control_enabled:
            # 跨层规划发布 active 之前也可能存在几十毫秒空档；授权锁可阻止陈旧
            # /cmd_vel 在这个窗口重新驱动车辆。
            twist = Twist()
            status = "ground mapping control paused by duplex manager"
        else:
            twist = self.mapping_step(pose, cmd if cmd_fresh else Twist(), scan, dt)
            status = "ground mapping control"

        self.publish_model_state(pose, twist)
        self.publish_odometry(pose, twist, now)
        self.status_pub.publish(status)
        with self.lock:
            self.pose = pose
            self.twist = twist


if __name__ == "__main__":
    rospy.init_node("terrestrial_aerial_controller")
    BimodalVehicleController()
    rospy.spin()
