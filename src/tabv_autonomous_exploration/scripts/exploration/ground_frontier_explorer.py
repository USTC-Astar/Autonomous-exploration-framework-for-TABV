#!/usr/bin/env python3
import collections
import heapq
import json
import math
import threading

import numpy as np
import rospy
import tf2_ros
try:
    from cartographer_ros_msgs.srv import FinishTrajectory
except ImportError:
    FinishTrajectory = None
from gazebo_msgs.msg import ContactsState
from geometry_msgs.msg import Point, PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Int32, String
from visualization_msgs.msg import Marker, MarkerArray


def clamp(value, low, high):
    return max(low, min(high, value))


def yaw_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def angle_diff(target, current):
    return math.atan2(math.sin(target - current), math.cos(target - current))


def discrete_survey_target(start_yaw, heading_index, heading_count):
    """返回窄视场补扫的离散朝向，最后一帧不必再多转一整圈。"""
    count = max(1, int(heading_count))
    return angle_diff(start_yaw + heading_index * 2.0 * math.pi / count, 0.0)


def known_cells_for_area(area_m2, resolution, fallback_cells):
    """用物理面积生成栅格阈值，避免地图分辨率变化后沿用固定 2800/3000。"""
    if area_m2 <= 0.0 or resolution <= 0.0:
        return max(0, int(fallback_cells))
    return int(math.ceil(area_m2 / (resolution * resolution)))


def select_survey_heading_indices(
    unknown_gains,
    minimum_gain,
    maximum_headings,
    force_full=False,
):
    """选择真正还有未知收益的补扫方向，并按最小转角顺序排列。

    第一次环视必须覆盖完整一圈；后续环视只补地图仍未知的扇区。这样窄视场
    传感器不会每移动几米就机械地重复八个方向，同时也不会跳过尚未观察的区域。
    """
    count = len(unknown_gains)
    if count <= 0:
        return []
    if force_full:
        return list(range(count))

    eligible = [
        index
        for index, gain in enumerate(unknown_gains)
        if float(gain) >= float(minimum_gain)
    ]
    limit = max(0, int(maximum_headings))
    if limit and len(eligible) > limit:
        eligible = sorted(
            eligible,
            key=lambda index: (-float(unknown_gains[index]), index),
        )[:limit]

    remaining = set(eligible)
    ordered = []
    current = 0
    while remaining:
        following = min(
            remaining,
            key=lambda index: (
                min((index - current) % count, (current - index) % count),
                0 if (index - current) % count <= (current - index) % count else 1,
                index,
            ),
        )
        ordered.append(following)
        remaining.remove(following)
        current = following
    return ordered


def coverage_completion_ready(
    no_frontier_cycles,
    required_no_frontier_cycles,
    frontier_cell_count,
    coverage_closed,
    runtime_ready,
    map_stable,
    travel_ready,
    maximum_residual_frontier_cells=0,
):
    """覆盖稳定后允许忽略极少量由稀疏测距边缘形成的残余前沿。

    完全没有前沿时仍要求连续多轮确认；存在少量残余格时则依靠覆盖闭合、
    地图稳定时间、运行时间和行驶距离共同约束。这样 60° 稀疏 ToF 在墙角留下
    十几个锯齿格时不会无限追逐，但大片未探索区域仍绝不会触发完成。
    """
    residual_limit = max(0, int(maximum_residual_frontier_cells))
    frontier_cells = max(0, int(frontier_cell_count))
    frontier_exhausted = frontier_cells <= residual_limit
    frontier_confirmation_ready = (
        no_frontier_cycles >= required_no_frontier_cycles
        if frontier_cells <= 0
        else residual_limit > 0
    )
    return (
        frontier_confirmation_ready
        and frontier_exhausted
        and coverage_closed
        and runtime_ready
        and map_stable
        and travel_ready
    )


def choose_recent_escape_point(
    current, visited_positions, minimum_distance, maximum_distance, is_safe
):
    """优先返回进入死角前最近的安全历史点。"""
    for candidate in reversed(visited_positions):
        distance = math.hypot(
            candidate[0] - current[0], candidate[1] - current[1]
        )
        if (
            minimum_distance <= distance <= maximum_distance
            and is_safe(candidate)
        ):
            return candidate
    return None


def path_cell_is_blocked(value, occupied_threshold):
    """未知格不是新障碍；只有明确占据格才应立即废弃正在执行的路径。"""
    return int(value) >= int(occupied_threshold)


def committed_goal_timeout_seconds(
    path_length_m,
    cruise_speed,
    minimum_seconds,
    time_factor,
    overhead_seconds,
    maximum_seconds,
):
    """按路线长度生成目标截止时间，避免长路线被固定十几秒误判超时。

    这里保留上限，防止真实卡死时无限占着旧目标；正常的地图更新只会重算到
    同一目标的路径，不会重新开始计时，也不会转向刚出现的高分前沿。
    """
    expected_seconds = max(0.0, float(path_length_m)) / max(
        0.05, float(cruise_speed)
    )
    timeout = max(
        float(minimum_seconds),
        expected_seconds * max(1.0, float(time_factor))
        + max(0.0, float(overhead_seconds)),
    )
    return min(max(float(minimum_seconds), float(maximum_seconds)), timeout)


class ActiveSlamExplorer:
    def __init__(self):
        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        self.status_pub = rospy.Publisher("/active_slam/status", String, queue_size=1, latch=True)
        self.metrics_pub = rospy.Publisher("/active_slam/metrics", String, queue_size=1, latch=True)
        self.recovery_state_pub = rospy.Publisher(
            "/active_slam/recovery_state", String, queue_size=1, latch=True
        )
        self.path_pub = rospy.Publisher("/active_slam/path", Path, queue_size=1, latch=True)
        self.target_pub = rospy.Publisher("/active_slam/target", PoseStamped, queue_size=1, latch=True)
        self.frontier_pub = rospy.Publisher("/active_slam/frontiers", MarkerArray, queue_size=1, latch=True)
        self.costmap_pub = rospy.Publisher("/active_slam/costmap", OccupancyGrid, queue_size=1, latch=True)
        self.completed_pub = rospy.Publisher("/active_slam/completed", Bool, queue_size=1, latch=True)
        self.flight_escape_pub = rospy.Publisher(
            rospy.get_param(
                "~flight_escape_goal_topic", "/bimodal/internal_escape_goal"
            ),
            PoseStamped,
            queue_size=1,
        )

        self.map_lock = threading.RLock()
        self.last_known_cell_count = 0
        self.current_known_cell_count = 0
        self.last_map_growth_time = rospy.Time.now()
        self.map_topic = rospy.get_param("~map_topic", "/map")
        self.coverage_map_topic = rospy.get_param(
            "~coverage_map_topic", "/self_map/coverage_map"
        )
        self.map_frame = rospy.get_param("~map_frame", "map")
        self.odom_topic = rospy.get_param("~odom_topic", "/odom")
        self.active_floor = 0
        self.bimodal_control_active = False
        self.bimodal_planning_active = False
        self.ground_control_enabled = True

        self.map_msg = None
        self.coverage_msg = None
        self.scan = None
        self.scan_angle_min = -math.pi
        self.scan_angle_max = math.pi
        self.scan_points = []
        self.scan_observations = []
        self.odom = None
        self.last_contact_time = rospy.Time(0)
        self.current_plan = []
        self.current_goal_cell = None
        self.current_goal_world = None
        self.current_goal_source = None
        self.goal_deadline = rospy.Time(0)
        self.committed_goal_unreachable_cycles = 0
        self.local_target = None
        self.blacklist = {}
        self.blacklist_zones = []
        self.unreachable_frontier_candidates = []
        self.unreachable_frontier_blacklist = {}
        self.last_unreachable_frontier_cell_count = 0
        self.recent_patrol_goals = collections.deque(maxlen=10)
        self.recent_closure_goals = collections.deque(maxlen=16)
        self.visited_positions = collections.deque(maxlen=120)

        self.free_threshold = int(rospy.get_param("~free_threshold", 35))
        self.occupied_threshold = int(rospy.get_param("~occupied_threshold", 58))
        self.inflate_radius = float(rospy.get_param("~inflate_radius", 0.22))
        self.costmap_radius = float(rospy.get_param("~costmap_radius", 0.52))
        self.relaxed_inflate_radius = min(
            self.inflate_radius,
            float(rospy.get_param("~relaxed_inflate_radius", 0.14)),
        )
        self.relaxed_costmap_radius = min(
            self.costmap_radius,
            float(rospy.get_param("~relaxed_costmap_radius", 0.26)),
        )
        self.costmap_weight = rospy.get_param("~costmap_weight", 0.10)
        self.unknown_cost_radius = rospy.get_param("~unknown_cost_radius", 0.24)
        self.unknown_cost_weight = rospy.get_param("~unknown_cost_weight", 0.45)
        self.min_frontier_cells = int(rospy.get_param("~min_frontier_cells", 10))
        self.min_frontier_path_distance = rospy.get_param("~min_frontier_path_distance", 1.2)
        self.frontier_gain_weight = rospy.get_param("~frontier_gain_weight", 2.4)
        self.frontier_distance_weight = rospy.get_param("~frontier_distance_weight", 0.45)
        self.frontier_heading_weight = rospy.get_param("~frontier_heading_weight", 0.45)
        self.sensor_horizontal_fov = float(
            rospy.get_param("~sensor_horizontal_fov", math.radians(60.0))
        )
        self.frontier_view_gain_weight = float(
            rospy.get_param("~frontier_view_gain_weight", 0.55)
        )
        self.frontier_view_yaw_cost_weight = float(
            rospy.get_param("~frontier_view_yaw_cost_weight", 0.18)
        )
        self.frontier_far_bonus = rospy.get_param("~frontier_far_bonus", 0.20)
        self.frontier_goal_hysteresis = rospy.get_param("~frontier_goal_hysteresis", 3.0)
        self.patrol_min_distance = rospy.get_param("~patrol_min_distance", 1.5)
        self.patrol_max_distance = rospy.get_param("~patrol_max_distance", 5.0)
        self.patrol_unknown_radius = int(rospy.get_param("~patrol_unknown_radius", 5))
        self.patrol_min_visible_unknown = int(rospy.get_param("~patrol_min_visible_unknown", 6))
        self.patrol_cell_stride = int(rospy.get_param("~patrol_cell_stride", 4))
        self.closure_start_ratio = rospy.get_param("~closure_start_ratio", 0.72)
        self.closure_min_runtime = rospy.Duration(rospy.get_param("~closure_min_runtime", 90.0))
        self.closure_unknown_radius = int(rospy.get_param("~closure_unknown_radius", 24))
        self.closure_cell_stride = int(rospy.get_param("~closure_cell_stride", 4))
        self.closure_min_visible_unknown = int(rospy.get_param("~closure_min_visible_unknown", 10))
        self.closure_min_distance = rospy.get_param("~closure_min_distance", 0.35)
        self.closure_max_distance = rospy.get_param("~closure_max_distance", 8.0)
        self.closure_bbox_margin = int(rospy.get_param("~closure_bbox_margin", 4))
        self.closure_bounds = (
            rospy.get_param("~closure_bounds_min_x", float("nan")),
            rospy.get_param("~closure_bounds_min_y", float("nan")),
            rospy.get_param("~closure_bounds_max_x", float("nan")),
            rospy.get_param("~closure_bounds_max_y", float("nan")),
        )
        self.completion_no_frontier_cycles = int(rospy.get_param("~completion_no_frontier_cycles", 6))
        self.completion_max_residual_frontier_cells = max(
            0,
            int(
                rospy.get_param(
                    "~completion_max_residual_frontier_cells", 0
                )
            ),
        )
        self.completion_stable_seconds = rospy.Duration(rospy.get_param("~completion_stable_seconds", 12.0))
        self.completion_min_runtime = rospy.Duration(rospy.get_param("~completion_min_runtime", 45.0))
        self.completion_min_travel_distance = rospy.get_param("~completion_min_travel_distance", 24.0)
        self.completion_min_known_cells = int(rospy.get_param("~completion_min_known_cells", 0))
        self.completion_min_known_area = float(
            rospy.get_param("~completion_min_known_area", 0.0)
        )
        self.completion_max_interior_unknown = int(
            rospy.get_param("~completion_max_interior_unknown", 10 ** 9)
        )
        self.completion_max_interior_unknown_by_floor = [
            max(0, int(value))
            for value in rospy.get_param(
                "~completion_max_interior_unknown_by_floor", []
            )
        ]
        self.completion_known_growth_cells = int(rospy.get_param("~completion_known_growth_cells", 20))
        self.visit_record_distance = rospy.get_param("~visit_record_distance", 0.75)
        self.home_reached_distance = rospy.get_param("~home_reached_distance", 0.48)
        self.home_timeout = rospy.Duration(rospy.get_param("~home_timeout", 90.0))
        self.max_bfs_cells = int(rospy.get_param("~max_bfs_cells", 90000))
        self.replan_interval = rospy.Duration(rospy.get_param("~replan_interval", 2.8))
        self.goal_timeout = rospy.Duration(rospy.get_param("~goal_timeout", 16.0))
        self.goal_commitment = rospy.Duration(rospy.get_param("~goal_commitment", 8.0))
        self.hard_goal_commitment = bool(
            rospy.get_param("~hard_goal_commitment", True)
        )
        self.goal_timeout_time_factor = max(
            1.0, float(rospy.get_param("~goal_timeout_time_factor", 2.6))
        )
        self.goal_timeout_overhead = max(
            0.0, float(rospy.get_param("~goal_timeout_overhead", 10.0))
        )
        self.goal_timeout_maximum = max(
            self.goal_timeout.to_sec(),
            float(rospy.get_param("~goal_timeout_maximum", 120.0)),
        )
        self.committed_goal_unreachable_limit = max(
            1, int(rospy.get_param("~committed_goal_unreachable_limit", 3))
        )
        self.blacklist_seconds = rospy.Duration(rospy.get_param("~blacklist_seconds", 18.0))
        self.blacklist_radius = rospy.get_param("~blacklist_radius", 0.55)
        self.strong_blacklist_seconds = rospy.Duration(
            rospy.get_param("~strong_blacklist_seconds", 90.0)
        )
        self.strong_blacklist_radius = rospy.get_param("~strong_blacklist_radius", 1.0)
        self.lookahead_distance = rospy.get_param("~lookahead_distance", 1.35)
        self.min_lookahead_distance = min(
            self.lookahead_distance,
            float(rospy.get_param("~min_lookahead_distance", 0.55)),
        )
        self.lookahead_time = max(
            0.0, float(rospy.get_param("~lookahead_time", 1.20))
        )
        self.min_local_target_distance = rospy.get_param("~min_local_target_distance", 0.16)
        self.goal_reached_distance = rospy.get_param("~goal_reached_distance", 0.26)
        self.frontier_probe_distance = rospy.get_param("~frontier_probe_distance", 1.4)
        self.frontier_probe_seconds = rospy.Duration(rospy.get_param("~frontier_probe_seconds", 5.0))
        self.frontier_probe_speed = rospy.get_param("~frontier_probe_speed", 0.42)
        self.frontier_probe_unknown_radius = int(rospy.get_param("~frontier_probe_unknown_radius", 18))
        self.finish_cartographer_on_complete = rospy.get_param("~finish_cartographer_on_complete", True)
        self.return_home_on_complete = rospy.get_param("~return_home_on_complete", True)
        self.release_cmd_on_completion = rospy.get_param("~release_cmd_on_completion", False)
        self.hold_map_to_odom_on_completion = rospy.get_param(
            "~hold_map_to_odom_on_completion", False
        )

        self.cruise_speed = rospy.get_param("~cruise_speed", 0.62)
        self.min_drive_speed = rospy.get_param("~min_drive_speed", 0.24)
        self.max_angular_speed = rospy.get_param("~max_angular_speed", 1.75)
        self.turn_gain = rospy.get_param("~turn_gain", 1.85)
        self.local_heading_samples = int(rospy.get_param("~local_heading_samples", 17))
        self.local_heading_limit = rospy.get_param("~local_heading_limit", 1.35)
        self.local_clear_distance = rospy.get_param("~local_clear_distance", 1.35)
        self.local_stop_margin = rospy.get_param("~local_stop_margin", 0.12)
        self.obstacle_clearance_weight = rospy.get_param("~obstacle_clearance_weight", 1.25)
        self.heading_tracking_weight = rospy.get_param("~heading_tracking_weight", 2.2)
        self.forward_heading_weight = rospy.get_param("~forward_heading_weight", 0.35)
        self.local_heading_hysteresis_weight = max(
            0.0,
            float(rospy.get_param("~local_heading_hysteresis_weight", 0.48)),
        )
        self.local_heading_switch_penalty = max(
            0.0,
            float(rospy.get_param("~local_heading_switch_penalty", 0.70)),
        )
        self.local_block_replan_delay = rospy.Duration(
            max(0.05, float(rospy.get_param("~local_block_replan_delay", 0.35)))
        )
        self.local_clear_hold = rospy.Duration(
            max(0.05, float(rospy.get_param("~local_clear_hold", 0.45)))
        )
        self.curvature_slow_angle = max(
            0.20, float(rospy.get_param("~curvature_slow_angle", 1.20))
        )
        self.curvature_min_speed_scale = clamp(
            float(rospy.get_param("~curvature_min_speed_scale", 0.24)),
            0.05,
            1.0,
        )
        self.front_slow_distance = rospy.get_param("~front_slow_distance", 0.82)
        self.front_stop_distance = rospy.get_param("~front_stop_distance", 0.42)
        self.emergency_distance = rospy.get_param("~emergency_distance", 0.25)
        self.side_stop_distance = rospy.get_param("~side_stop_distance", 0.25)
        self.rear_stop_distance = rospy.get_param("~rear_stop_distance", 0.31)
        self.robot_half_width = rospy.get_param("~robot_half_width", 0.15)
        self.robot_front_radius = rospy.get_param("~robot_front_radius", 0.16)
        self.laser_offset_x = rospy.get_param("~laser_offset_x", 0.065)
        self.scan_self_filter_radius = rospy.get_param("~scan_self_filter_radius", 0.13)
        self.corridor_margin = rospy.get_param("~corridor_margin", 0.04)
        self.max_linear_deceleration = rospy.get_param("~max_linear_deceleration", 1.45)
        self.cmd_smoothing_enabled = rospy.get_param("~cmd_smoothing_enabled", False)
        self.max_linear_accel = rospy.get_param("~max_linear_accel", 0.40)
        self.max_linear_decel = rospy.get_param("~max_linear_decel", 0.70)
        self.max_angular_accel = rospy.get_param("~max_angular_accel", 2.20)
        self.stuck_timeout = rospy.Duration(rospy.get_param("~stuck_timeout", 4.0))
        self.stuck_distance = rospy.get_param("~stuck_distance", 0.06)
        self.stationary_timeout = rospy.Duration(rospy.get_param("~stationary_timeout", 7.0))
        self.stationary_distance = rospy.get_param("~stationary_distance", 0.10)
        self.blocked_timeout = rospy.Duration(rospy.get_param("~blocked_timeout", 2.0))
        self.contact_hold = rospy.Duration(rospy.get_param("~contact_hold", 0.45))
        self.brake_seconds = rospy.Duration(rospy.get_param("~brake_seconds", 0.16))
        self.backup_seconds = rospy.Duration(rospy.get_param("~backup_seconds", 1.05))
        self.turn_seconds = rospy.Duration(rospy.get_param("~turn_seconds", 1.15))
        self.probe_seconds = rospy.Duration(rospy.get_param("~probe_seconds", 0.9))
        self.recovery_reset_seconds = rospy.Duration(rospy.get_param("~recovery_reset_seconds", 12.0))
        self.backup_speed = rospy.get_param("~backup_speed", 0.30)
        self.recovery_turn_speed = rospy.get_param("~recovery_turn_speed", 1.25)
        self.recovery_turn_target_angle = rospy.get_param("~recovery_turn_target_angle", 1.55)
        self.recovery_min_escape_distance = rospy.get_param("~recovery_min_escape_distance", 0.24)
        self.recovery_clear_path_distance = rospy.get_param("~recovery_clear_path_distance", 0.82)
        self.strong_recovery_attempt = int(rospy.get_param("~strong_recovery_attempt", 3))
        self.strong_backup_seconds = rospy.Duration(
            rospy.get_param("~strong_backup_seconds", 3.2)
        )
        self.enable_flight_escape = bool(
            rospy.get_param("~enable_flight_escape", True)
        )
        self.unreachable_frontier_flight_enabled = bool(
            rospy.get_param("~unreachable_frontier_flight_enabled", True)
        )
        self.unreachable_frontier_min_cycles = max(
            1, int(rospy.get_param("~unreachable_frontier_min_cycles", 2))
        )
        self.unreachable_frontier_min_distance = max(
            0.4, float(rospy.get_param("~unreachable_frontier_min_distance", 1.2))
        )
        self.unreachable_frontier_blacklist_seconds = rospy.Duration(
            max(
                10.0,
                float(
                    rospy.get_param(
                        "~unreachable_frontier_blacklist_seconds", 90.0
                    )
                ),
            )
        )
        self.flight_escape_after_attempts = max(
            2, int(rospy.get_param("~flight_escape_after_attempts", 3))
        )
        self.flight_escape_min_distance = max(
            0.6, float(rospy.get_param("~flight_escape_min_distance", 1.20))
        )
        self.flight_escape_max_distance = max(
            self.flight_escape_min_distance,
            float(rospy.get_param("~flight_escape_max_distance", 3.20)),
        )
        self.flight_escape_timeout = rospy.Duration(
            max(8.0, float(rospy.get_param("~flight_escape_timeout", 35.0)))
        )
        self.flight_escape_cooldown = rospy.Duration(
            max(5.0, float(rospy.get_param("~flight_escape_cooldown", 45.0)))
        )
        self.ground_heights = [
            float(value)
            for value in rospy.get_param("~ground_heights", [0.0, 3.0])
        ]
        self.post_recovery_grace = rospy.Duration(
            rospy.get_param("~post_recovery_grace", 5.0)
        )
        self.recovery_survey_suppression_distance = rospy.get_param(
            "~recovery_survey_suppression_distance", 2.6
        )
        self.recovery_survey_suppression_seconds = rospy.Duration(
            rospy.get_param("~recovery_survey_suppression_seconds", 18.0)
        )
        self.survey_turn_speed = rospy.get_param("~survey_turn_speed", 0.62)
        self.survey_interval_distance = rospy.get_param("~survey_interval_distance", 1.35)
        self.survey_heading_count = max(
            1, int(rospy.get_param("~survey_heading_count", 8))
        )
        self.survey_heading_dwell = rospy.Duration(
            max(0.05, float(rospy.get_param("~survey_heading_dwell_seconds", 0.30)))
        )
        self.survey_yaw_tolerance = max(
            0.03, float(rospy.get_param("~survey_yaw_tolerance", 0.10))
        )
        self.survey_unknown_radius = max(
            4, int(rospy.get_param("~survey_unknown_radius", 26))
        )
        self.survey_min_unknown_gain = max(
            0, int(rospy.get_param("~survey_min_unknown_gain", 7))
        )
        self.survey_max_incremental_headings = max(
            1, int(rospy.get_param("~survey_max_incremental_headings", 5))
        )
        self.dead_end_front_distance = rospy.get_param("~dead_end_front_distance", 0.58)
        self.dead_end_side_distance = rospy.get_param("~dead_end_side_distance", 0.52)
        self.dead_end_backup_extra = rospy.Duration(rospy.get_param("~dead_end_backup_extra", 0.55))
        self.enable_dead_end_turn_recovery = bool(
            rospy.get_param("~enable_dead_end_turn_recovery", True)
        )
        self.in_place_turn_threshold = float(
            rospy.get_param("~in_place_turn_threshold", 0.78)
        )
        self.in_place_turn_min_speed = float(
            rospy.get_param("~in_place_turn_min_speed", 0.38)
        )
        self.spin_timeout = rospy.Duration(rospy.get_param("~spin_timeout", 4.2))
        self.spin_min_angle = rospy.get_param("~spin_min_angle", 4.5)
        self.spin_max_translation = rospy.get_param("~spin_max_translation", 0.16)
        self.control_rate = rospy.get_param("~control_rate", 24.0)

        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()
        self.held_map_to_odom = None
        self.navigation_handoff_ready = False
        self.last_plan_time = rospy.Time(0)
        self.goal_started = rospy.Time(0)
        self.progress_pose = None
        self.progress_time = rospy.Time.now()
        self.stationary_pose = None
        self.stationary_time = rospy.Time.now()
        self.recovery_mode = None
        self.recovery_until = rospy.Time(0)
        self.recovery_turn_sign = 1.0
        self.recovery_attempt = 0
        self.recovery_reason = ""
        self.last_recovery_time = rospy.Time(0)
        self.recovery_start_position = None
        self.recovery_max_displacement = 0.0
        self.recovery_turn_last_yaw = None
        self.recovery_turn_accumulated = 0.0
        self.recovery_turn_target = self.recovery_turn_target_angle
        self.flight_escape_pending = False
        self.flight_escape_started = rospy.Time(0)
        self.flight_escape_last_request = rospy.Time(0)
        self.flight_escape_seen_activity = False
        self.flight_escape_inactive_since = rospy.Time(0)
        self.flight_escape_origin = None
        self.flight_escape_goal = None
        self.flight_escape_reason = "ground recovery"
        self.latest_traversable = None
        self.survey_active = True
        self.survey_start_yaw = None
        self.survey_heading_index = 0
        self.survey_heading_indices = []
        self.survey_heading_cursor = 0
        self.survey_hold_since = rospy.Time(0)
        self.completed_survey_sites = 0
        self.last_survey_position = None
        self.survey_suppressed_until = rospy.Time(0)
        self.dead_end_suppressed_until = rospy.Time(0)
        self.blocked_since = None
        self.blocked_turn_sign = 1.0
        self.local_clear_since = rospy.Time(0)
        self.last_local_heading = 0.0
        self.local_heading_valid = False
        self.local_block_replan_requested = False
        self.last_command = Twist()
        self.last_cmd_time = rospy.Time(0)
        self.spin_start_time = None
        self.spin_start_position = None
        self.spin_last_yaw = None
        self.spin_accumulated_angle = 0.0
        self.home_position = None
        self.home_yaw = 0.0
        self.mapping_start_time = None
        self.no_frontier_cycles = 0
        self.last_frontier_cell_count = 0
        self.returning_home = False
        self.mapping_completed = False
        self.total_travel_distance = 0.0
        self.travel_reference = None
        self.last_visit_position = None
        self.frontier_probe_active = False
        self.frontier_probe_start = None
        self.frontier_probe_heading = 0.0
        self.frontier_probe_until = rospy.Time(0)
        self.finish_trajectory_started = False
        self.last_interior_unknown_count = 10 ** 9
        self.completed_pub.publish(False)

        # 锁存的地图/双模状态可能在订阅建立后立即回调，因此必须等全部字段初始化
        # 完成后再注册 Subscriber，避免启动瞬间访问尚不存在的路径或参数。
        self.map_sub = rospy.Subscriber(
            self.map_topic, OccupancyGrid, self.map_callback, queue_size=1
        )
        self.coverage_map_sub = rospy.Subscriber(
            self.coverage_map_topic,
            OccupancyGrid,
            self.coverage_map_callback,
            queue_size=1,
        )
        self.scan_sub = rospy.Subscriber(
            "/scan", LaserScan, self.scan_callback, queue_size=1
        )
        self.odom_sub = rospy.Subscriber(
            self.odom_topic, Odometry, self.odom_callback, queue_size=1
        )
        self.contact_sub = rospy.Subscriber(
            "/bumper", ContactsState, self.contact_callback, queue_size=1
        )
        self.reset_sub = rospy.Subscriber(
            "/active_slam/reset", Bool, self.reset_callback, queue_size=1
        )
        self.active_floor_sub = rospy.Subscriber(
            rospy.get_param("~active_floor_topic", "/hybrid_mapping/active_floor"),
            Int32,
            self.active_floor_callback,
            queue_size=1,
        )
        self.bimodal_control_sub = rospy.Subscriber(
            "/bimodal/control_active",
            Bool,
            self.bimodal_control_active_callback,
            queue_size=1,
        )
        self.bimodal_planning_sub = rospy.Subscriber(
            "/bimodal/planning_active",
            Bool,
            self.bimodal_planning_active_callback,
            queue_size=1,
        )
        self.bimodal_succeeded_sub = rospy.Subscriber(
            "/bimodal/navigation_succeeded",
            Bool,
            self.bimodal_navigation_succeeded_callback,
            queue_size=1,
        )
        self.ground_control_sub = rospy.Subscriber(
            rospy.get_param(
                "~ground_control_authority_topic",
                "/active_slam/control_enabled",
            ),
            Bool,
            self.ground_control_enabled_callback,
            queue_size=1,
        )

        self.timer = rospy.Timer(rospy.Duration(1.0 / max(1.0, self.control_rate)), self.update)
        self.metrics_timer = rospy.Timer(rospy.Duration(1.0), self.publish_metrics)

    def publish_metrics(self, _event):
        now = rospy.Time.now()
        runtime = (
            max(0.0, (now - self.mapping_start_time).to_sec())
            if self.mapping_start_time is not None
            else 0.0
        )
        stable_seconds = max(0.0, (now - self.last_map_growth_time).to_sec())
        maximum_interior_unknown = self.maximum_interior_unknown_for_floor()
        resolution = self.map_msg.info.resolution if self.map_msg is not None else 0.0
        known_area = self.current_known_cell_count * resolution * resolution
        coverage_closed = (
            self.current_known_cell_count >= self.completion_min_known_cells
            and self.last_interior_unknown_count <= maximum_interior_unknown
        )
        self.metrics_pub.publish(
            json.dumps(
                {
                    "runtime_s": round(runtime, 1),
                    "travel_m": round(self.total_travel_distance, 2),
                    "known_cells": self.current_known_cell_count,
                    "known_area_m2": round(known_area, 2),
                    "interior_unknown": self.last_interior_unknown_count,
                    "interior_unknown_target": maximum_interior_unknown,
                    "stable_s": round(stable_seconds, 1),
                    "no_frontier_cycles": self.no_frontier_cycles,
                    "reachable_frontier_cells": self.last_frontier_cell_count,
                    "residual_frontier_target": self.completion_max_residual_frontier_cells,
                    "unreachable_frontier_cells": (
                        self.last_unreachable_frontier_cell_count
                    ),
                    "survey_sites": self.completed_survey_sites,
                    "coverage_closed": coverage_closed,
                    "returning_home": self.returning_home,
                    "committed_goal": self.current_goal_source or "",
                },
                separators=(",", ":"),
            )
        )

    def reset_callback(self, msg):
        if not msg.data:
            return
        now = rospy.Time.now()
        with self.map_lock:
            self.mapping_completed = False
            self.returning_home = False
            self.finish_trajectory_started = False
            self.navigation_handoff_ready = False
            self.held_map_to_odom = None
            self.map_msg = None
            self.coverage_msg = None
            self.current_plan = []
            self.current_goal_cell = None
            self.current_goal_world = None
            self.current_goal_source = None
            self.goal_deadline = rospy.Time(0)
            self.committed_goal_unreachable_cycles = 0
            self.local_target = None
            self.blacklist = {}
            self.blacklist_zones = []
            self.unreachable_frontier_candidates = []
            self.unreachable_frontier_blacklist = {}
            self.last_unreachable_frontier_cell_count = 0
            self.recent_patrol_goals.clear()
            self.recent_closure_goals.clear()
            self.visited_positions.clear()
            self.last_plan_time = rospy.Time(0)
            self.last_map_growth_time = now
            self.last_known_cell_count = 0
            self.current_known_cell_count = 0
            self.last_interior_unknown_count = 10 ** 9
            self.home_position = None
            self.home_yaw = 0.0
            self.mapping_start_time = None
            self.no_frontier_cycles = 0
            self.last_frontier_cell_count = 0
            self.total_travel_distance = 0.0
            self.travel_reference = None
            self.last_visit_position = None
            self.survey_active = True
            self.survey_start_yaw = None
            self.survey_heading_index = 0
            self.survey_heading_indices = []
            self.survey_heading_cursor = 0
            self.survey_hold_since = rospy.Time(0)
            self.completed_survey_sites = 0
            self.last_survey_position = None
            self.frontier_probe_active = False
            self.recovery_mode = None
            self.recovery_attempt = 0
            self.flight_escape_pending = False
            self.flight_escape_started = rospy.Time(0)
            self.flight_escape_seen_activity = False
            self.flight_escape_inactive_since = rospy.Time(0)
            self.flight_escape_origin = None
            self.flight_escape_goal = None
            self.flight_escape_reason = "ground recovery"
            self.blocked_since = None
            self.local_clear_since = rospy.Time(0)
            self.last_local_heading = 0.0
            self.local_heading_valid = False
            self.local_block_replan_requested = False
            self.spin_start_time = None
            self.stationary_pose = None
            self.stationary_time = now
            self.progress_pose = None
            self.progress_time = now
            self.survey_suppressed_until = rospy.Time(0)
            self.dead_end_suppressed_until = rospy.Time(0)
        self.publish_cmd(Twist(), immediate=True)
        self.completed_pub.publish(False)
        self.status_pub.publish("active exploration reset for next floor")

    def active_floor_callback(self, message):
        self.active_floor = max(0, int(message.data))

    def bimodal_control_active_callback(self, message):
        self.bimodal_control_active = bool(message.data)
        if message.data and not getattr(self, "flight_escape_pending", False):
            with self.map_lock:
                self.invalidate_local_path(
                    preserve_goal=True, clear_visual=True
                )
        if getattr(self, "flight_escape_pending", False) and message.data:
            self.flight_escape_seen_activity = True
            self.flight_escape_inactive_since = rospy.Time(0)

    def bimodal_planning_active_callback(self, message):
        self.bimodal_planning_active = bool(message.data)
        if message.data and not getattr(self, "flight_escape_pending", False):
            with self.map_lock:
                self.invalidate_local_path(
                    preserve_goal=True, clear_visual=True
                )
        if getattr(self, "flight_escape_pending", False) and message.data:
            self.flight_escape_seen_activity = True
            self.flight_escape_inactive_since = rospy.Time(0)

    def bimodal_navigation_succeeded_callback(self, message):
        if not message.data or not getattr(
            self, "flight_escape_pending", False
        ):
            return
        now = rospy.Time.now()
        reason = getattr(self, "flight_escape_reason", "ground recovery")
        with self.map_lock:
            self.flight_escape_pending = False
            self.flight_escape_started = rospy.Time(0)
            self.flight_escape_seen_activity = False
            self.flight_escape_inactive_since = rospy.Time(0)
            self.flight_escape_origin = None
            self.flight_escape_goal = None
            self.flight_escape_reason = "ground recovery"
            self.recovery_mode = None
            self.recovery_attempt = 0
            self.current_plan = []
            self.current_goal_cell = None
            self.current_goal_world = None
            self.current_goal_source = None
            self.goal_deadline = rospy.Time(0)
            self.committed_goal_unreachable_cycles = 0
            self.local_target = None
            self.last_plan_time = rospy.Time(0)
            self.progress_pose = None
            self.progress_time = now
            self.stationary_pose = None
            self.stationary_time = now
            self.blocked_since = None
            self.local_clear_since = rospy.Time(0)
            self.local_block_replan_requested = False
            self.survey_active = False
            self.survey_suppressed_until = (
                now + self.recovery_survey_suppression_seconds
            )
        self.recovery_state_pub.publish("idle")
        self.status_pub.publish(
            "%s flight landed safely; resuming committed ground-first exploration"
            % reason
        )

    def ground_control_enabled_callback(self, message):
        self.ground_control_enabled = bool(message.data)
        if message.data or rospy.is_shutdown():
            return
        try:
            with self.map_lock:
                self.invalidate_local_path(
                    preserve_goal=True, clear_visual=True
                )
            self.publish_cmd(Twist(), immediate=True)
        except rospy.ROSException:
            # ROS 关闭锁存发布器与订阅回调存在极短竞态；退出阶段不应打印伪故障。
            if not rospy.is_shutdown():
                raise

    def invalidate_local_path(self, preserve_goal=True, clear_visual=False):
        """使正在执行的局部路径立即失效，并按需清除 RViz 中的旧路线。

        当前目标可以保留给下一次重规划，这样新障碍只会改变到达方式，不会因为
        一帧噪声就频繁切换到房间另一侧的前沿。
        """
        self.current_plan = []
        self.local_target = None
        self.last_plan_time = rospy.Time(0)
        if not preserve_goal:
            self.current_goal_cell = None
            self.current_goal_world = None
            self.current_goal_source = None
            self.goal_deadline = rospy.Time(0)
            self.committed_goal_unreachable_cycles = 0
        # 保留目标时，旧线只存在到下一控制周期的新路径发布；不先发布空 Path，
        # 可以消除 RViz 中“路线突然消失”的闪烁，同时 current_plan 已经清空，
        # 控制器不会继续执行被判定失效的旧路线。
        if hasattr(self, "path_pub") and (clear_visual or not preserve_goal):
            self.publish_path([])

    def maximum_interior_unknown_for_floor(self):
        if self.active_floor < len(self.completion_max_interior_unknown_by_floor):
            return self.completion_max_interior_unknown_by_floor[self.active_floor]
        return self.completion_max_interior_unknown

    def map_callback(self, msg):
        with self.map_lock:
            self.map_msg = msg
            if msg.header.frame_id:
                self.map_frame = msg.header.frame_id
            self.invalidate_blocked_path(msg)

    def coverage_map_callback(self, msg):
        """接收不会因动态障碍消失而回退的观测覆盖图。"""
        with self.map_lock:
            self.coverage_msg = msg
            known_cells = sum(1 for value in msg.data if value >= 0)
            self.current_known_cell_count = known_cells
            self.completion_min_known_cells = known_cells_for_area(
                self.completion_min_known_area,
                msg.info.resolution,
                self.completion_min_known_cells,
            )
            growth_threshold = getattr(self, "completion_known_growth_cells", 20)
            if known_cells > self.last_known_cell_count + growth_threshold:
                self.last_map_growth_time = rospy.Time.now()
                # 新观测出现后必须重新验证前沿，不能沿用此前累计的“无前沿”次数。
                self.no_frontier_cycles = 0
            self.last_known_cell_count = max(self.last_known_cell_count, known_cells)

    def invalidate_blocked_path(self, msg):
        if not self.current_plan:
            return
        width = msg.info.width
        path_start = 0
        if self.odom is not None:
            odom_position = self.odom.pose.pose.position
            robot_cell = self.world_to_cell(odom_position.x, odom_position.y)
            path_start = min(
                range(len(self.current_plan)),
                key=lambda index: (
                    self.current_plan[index][0] - robot_cell[0]
                )
                ** 2
                + (self.current_plan[index][1] - robot_cell[1]) ** 2,
            )
        future_path = self.current_plan[path_start : path_start + 80]
        path_invalid = any(
            not (0 <= cell[0] < width and 0 <= cell[1] < msg.info.height)
            or path_cell_is_blocked(
                msg.data[cell[1] * width + cell[0]],
                self.occupied_threshold,
            )
            for cell in future_path
        )
        if path_invalid:
            # 只有稳定静态层中的明确障碍才抢占当前路线；动态层由局部 ToF 避让。
            self.invalidate_local_path(preserve_goal=True)

    def coverage_data(self):
        """返回与当前导航图对齐的单调观测覆盖数据。"""
        if self.map_msg is None:
            return []
        coverage = self.coverage_msg
        if (
            coverage is not None
            and coverage.info.width == self.map_msg.info.width
            and coverage.info.height == self.map_msg.info.height
            and abs(coverage.info.resolution - self.map_msg.info.resolution) < 1e-6
            and abs(
                coverage.info.origin.position.x
                - self.map_msg.info.origin.position.x
            )
            < 1e-6
            and abs(
                coverage.info.origin.position.y
                - self.map_msg.info.origin.position.y
            )
            < 1e-6
        ):
            return coverage.data
        # 兼容旧日志或实机尚未升级覆盖层节点的情况。
        return self.map_msg.data

    def scan_callback(self, msg):
        self.scan = msg
        self.scan_angle_min = msg.angle_min
        self.scan_angle_max = msg.angle_max
        points = []
        observations = []
        angle = msg.angle_min
        for value in msg.ranges:
            if math.isfinite(value) and self.scan_self_filter_radius <= value <= msg.range_max:
                x = self.laser_offset_x + value * math.cos(angle)
                y = value * math.sin(angle)
                inside_robot = (
                    -self.robot_front_radius - 0.03 <= x <= self.robot_front_radius + 0.03 and
                    abs(y) <= self.robot_half_width + 0.025
                )
                if not inside_robot:
                    points.append((x, y))
                    observations.append((value, angle))
            angle += msg.angle_increment
        self.scan_points = points
        self.scan_observations = observations

    def odom_callback(self, msg):
        self.odom = msg

    def contact_callback(self, msg):
        for state in msg.states:
            other_name = state.collision2_name.lower()
            if "tabv_hybrid_robot" not in state.collision1_name:
                other_name = state.collision1_name.lower()
            if "floor" in other_name or "ground_plane" in other_name:
                continue
            horizontal_contact = any(abs(normal.z) < 0.65 for normal in state.contact_normals)
            if horizontal_contact or not state.contact_normals:
                self.last_contact_time = rospy.Time.now()
                return

    def pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, "base_link", rospy.Time(0), rospy.Duration(0.05))
        except Exception:
            return None
        t = tf.transform.translation
        yaw = yaw_from_quaternion(tf.transform.rotation)
        return t.x, t.y, yaw

    def sector_min(self, low, high):
        if self.scan is None:
            return float("inf")
        best = float("inf")
        for value, angle in self.scan_observations:
            if low <= angle <= high:
                best = min(best, value)
        return best

    def finite_sector_clearance(self, low, high):
        value = self.sector_min(low, high)
        if math.isfinite(value):
            return value
        if self.scan is not None:
            return min(self.local_clear_distance, self.scan.range_max)
        return 0.0

    def rear_min(self):
        if self.scan_angle_min > -2.55 or self.scan_angle_max < 2.55:
            return 0.0
        return min(
            self.sector_min(2.55, math.pi),
            self.sector_min(-math.pi, -2.55),
        )

    def map_direction_clearance(self, relative_heading, max_distance=1.0):
        if self.map_msg is None:
            return 0.0
        pose = self.pose()
        if pose is None:
            return 0.0
        heading = pose[2] + relative_heading
        resolution = max(0.02, self.map_msg.info.resolution)
        half_width = self.robot_half_width + self.corridor_margin
        lateral_offsets = np.linspace(-half_width, half_width, 5)
        distance = resolution
        while distance <= max_distance:
            for lateral in lateral_offsets:
                x = pose[0] + distance * math.cos(heading) - lateral * math.sin(heading)
                y = pose[1] + distance * math.sin(heading) + lateral * math.cos(heading)
                cell = self.world_to_cell(x, y)
                if not self.inside(*cell):
                    return max(0.0, distance - resolution)
                value = self.map_msg.data[self.index(cell)]
                if value < 0 or value >= self.occupied_threshold:
                    return max(0.0, distance - resolution)
            distance += resolution
        return max_distance

    def safe_rear_clearance(self):
        sensor_clearance = self.rear_min()
        map_clearance = self.map_direction_clearance(math.pi, max_distance=1.0)
        return max(sensor_clearance, map_clearance)

    def side_clearance(self, turn_sign):
        side_heading = math.copysign(math.pi * 0.5, turn_sign)
        diagonal_heading = math.copysign(math.radians(42.0), turn_sign)
        map_side = self.map_direction_clearance(side_heading, max_distance=0.75)
        map_diagonal = self.map_direction_clearance(diagonal_heading, max_distance=0.75)
        if turn_sign > 0.0:
            sensor_side = self.sector_min(0.22, self.scan_angle_max)
        else:
            sensor_side = self.sector_min(self.scan_angle_min, -0.22)
        clearances = [value for value in (map_side, map_diagonal, sensor_side) if value > 0.0]
        return min(clearances) if clearances else 0.0

    def prepare_survey(self, pose, force_full=False):
        """在当前地图上生成一次按未知收益裁剪过的离散环视任务。"""
        position = self.motion_position(pose)
        yaw = self.motion_yaw(pose)
        gains = [0] * self.survey_heading_count
        if self.map_msg is not None:
            cell = self.world_to_cell(pose[0], pose[1])
            if self.inside(*cell):
                for index in range(self.survey_heading_count):
                    heading = discrete_survey_target(
                        yaw, index, self.survey_heading_count
                    )
                    gains[index] = self.visible_unknown_cells(
                        cell,
                        self.survey_unknown_radius,
                        None,
                        center_angle=heading,
                        field_of_view=self.sensor_horizontal_fov,
                    )
        self.survey_heading_indices = select_survey_heading_indices(
            gains,
            self.survey_min_unknown_gain,
            self.survey_max_incremental_headings,
            force_full=force_full or self.completed_survey_sites <= 0,
        )
        self.survey_heading_cursor = 0
        self.survey_heading_index = (
            self.survey_heading_indices[0]
            if self.survey_heading_indices
            else 0
        )
        self.survey_start_yaw = yaw
        self.survey_hold_since = rospy.Time(0)
        if self.survey_heading_indices:
            self.survey_active = True
            return True

        # 周围没有可见未知扇区时，记录该位置已经完成检查，但不机械空转一整圈。
        self.survey_active = False
        self.last_survey_position = position
        self.survey_start_yaw = None
        self.completed_survey_sites += 1
        return False

    def survey_command(self, pose):
        position = self.motion_position(pose)
        yaw = self.motion_yaw(pose)
        if self.last_survey_position is None:
            self.last_survey_position = position
        if not self.survey_active:
            if rospy.Time.now() < self.survey_suppressed_until:
                return None
            distance = math.hypot(
                position[0] - self.last_survey_position[0],
                position[1] - self.last_survey_position[1],
            )
            if distance >= self.survey_interval_distance:
                self.prepare_survey(pose)
        if not self.survey_active:
            return None
        if self.survey_start_yaw is None or not self.survey_heading_indices:
            if not self.prepare_survey(pose):
                return None

        self.survey_heading_index = self.survey_heading_indices[
            self.survey_heading_cursor
        ]

        target_yaw = discrete_survey_target(
            self.survey_start_yaw,
            self.survey_heading_index,
            self.survey_heading_count,
        )
        error = angle_diff(target_yaw, yaw)
        if abs(error) > self.survey_yaw_tolerance:
            self.survey_hold_since = rospy.Time(0)
            command = Twist()
            turn_speed = clamp(
                1.8 * abs(error), 0.24, self.survey_turn_speed
            )
            command.angular.z = math.copysign(turn_speed, error)
            return command

        now = rospy.Time.now()
        if self.survey_hold_since == rospy.Time(0):
            self.survey_hold_since = now
            return Twist()
        if now - self.survey_hold_since < self.survey_heading_dwell:
            return Twist()

        self.survey_heading_cursor += 1
        self.survey_hold_since = rospy.Time(0)
        if self.survey_heading_cursor >= len(self.survey_heading_indices):
            self.survey_active = False
            self.last_survey_position = position
            self.survey_start_yaw = None
            self.survey_heading_index = 0
            self.survey_heading_indices = []
            self.survey_heading_cursor = 0
            self.completed_survey_sites += 1
            self.reset_spin_monitor()
            # 环视是对当前任务的短暂停靠，而不是完成一个探索目标。旧实现会在
            # 每次窄视场补扫结束后清空目标，于是机器人走到半路便转向新前沿。
            # 保留目标和全局路线；若环视期间地图确实新增静态障碍，map_callback
            # 会只让局部路径失效，并在下一周期重算到同一个承诺目标。
            now = rospy.Time.now()
            self.progress_pose = position
            self.progress_time = now
            self.stationary_pose = position
            self.stationary_time = now
            return Twist()
        self.survey_heading_index = self.survey_heading_indices[
            self.survey_heading_cursor
        ]
        return Twist()

    def heading_clearance(self, heading):
        """Distance along a candidate corridor, including the robot footprint."""
        if self.scan is None:
            return 0.0
        fov_margin = min(0.06, 0.2 * max(0.0, self.scan_angle_max - self.scan_angle_min))
        if heading < self.scan_angle_min + fov_margin or heading > self.scan_angle_max - fov_margin:
            return 0.0
        observed = any(
            abs(angle_diff(angle, heading)) <= max(0.08, fov_margin)
            for _, angle in self.scan_observations
        )
        if not observed:
            # NaN/缺测不是自由空间；先停下并转向复测，不能沿盲区继续前进。
            return 0.0
        corridor_half_width = self.robot_half_width + self.corridor_margin
        cos_h = math.cos(heading)
        sin_h = math.sin(heading)
        best = float("inf")
        for x, y in self.scan_points:
            longitudinal = cos_h * x + sin_h * y
            lateral = -sin_h * x + cos_h * y
            if longitudinal > 0.0 and abs(lateral) <= corridor_half_width:
                best = min(best, longitudinal)
        return best

    def motion_position(self, map_pose):
        if self.odom is not None:
            position = self.odom.pose.pose.position
            return position.x, position.y
        return map_pose[:2]

    def motion_yaw(self, map_pose):
        if self.odom is not None:
            return yaw_from_quaternion(self.odom.pose.pose.orientation)
        return map_pose[2]

    def reset_spin_monitor(self):
        self.spin_start_time = None
        self.spin_start_position = None
        self.spin_last_yaw = None
        self.spin_accumulated_angle = 0.0

    def rotation_loop_detected(self, pose):
        now = rospy.Time.now()
        position = self.motion_position(pose)
        yaw = self.motion_yaw(pose)
        if abs(self.last_command.angular.z) < 0.35:
            self.reset_spin_monitor()
            return False
        if self.spin_start_time is None:
            if abs(self.last_command.angular.z) < 0.55:
                return False
            self.spin_start_time = now
            self.spin_start_position = position
            self.spin_last_yaw = yaw
            return False

        self.spin_accumulated_angle += abs(angle_diff(yaw, self.spin_last_yaw))
        self.spin_last_yaw = yaw
        moved = math.hypot(
            position[0] - self.spin_start_position[0],
            position[1] - self.spin_start_position[1],
        )
        if moved > self.spin_max_translation:
            self.reset_spin_monitor()
            return False
        return (
            now - self.spin_start_time > self.spin_timeout and
            self.spin_accumulated_angle > self.spin_min_angle
        )

    def choose_local_heading(self, desired_heading):
        samples = max(5, self.local_heading_samples)
        observed_limit = max(
            0.20,
            min(abs(self.scan_angle_min), abs(self.scan_angle_max)) - 0.06,
        )
        limit = min(max(0.20, self.local_heading_limit), observed_limit)
        candidates = [0.0, clamp(desired_heading, -limit, limit)]
        for index in range(samples):
            ratio = index / float(max(1, samples - 1))
            candidates.append(-limit + 2.0 * limit * ratio)

        best_heading = 0.0
        best_clearance = 0.0
        best_score = -float("inf")
        fallback_heading = 0.0
        fallback_clearance = 0.0

        for heading in candidates:
            clearance = self.heading_clearance(heading)
            if not math.isfinite(clearance):
                clearance = self.local_clear_distance
            clearance_norm = clamp(clearance / max(0.1, self.local_clear_distance), 0.0, 1.0)
            if clearance > fallback_clearance:
                fallback_clearance = clearance
                fallback_heading = heading

            safe = clearance > max(
                self.front_stop_distance + self.local_stop_margin,
                self.robot_front_radius + self.corridor_margin,
            )
            tracking = math.cos(angle_diff(heading, desired_heading))
            forward = math.cos(heading)
            score = (
                self.heading_tracking_weight * tracking +
                self.obstacle_clearance_weight * clearance_norm +
                self.forward_heading_weight * forward
            )
            if self.local_heading_valid:
                score += self.local_heading_hysteresis_weight * math.cos(
                    angle_diff(heading, self.last_local_heading)
                )
                if (
                    abs(heading) > 0.12
                    and abs(self.last_local_heading) > 0.12
                    and heading * self.last_local_heading < 0.0
                ):
                    # 一点测距波动不能让绕障方向每帧左右翻转。
                    score -= self.local_heading_switch_penalty
            if not safe:
                score -= 4.0
            if abs(heading) > 1.1:
                score -= 0.25 * (abs(heading) - 1.1)
            if score > best_score:
                best_score = score
                best_heading = heading
                best_clearance = clearance

        if best_clearance <= self.front_stop_distance + self.local_stop_margin:
            return fallback_heading, fallback_clearance, False
        self.last_local_heading = best_heading
        self.local_heading_valid = True
        return best_heading, best_clearance, True

    def world_to_cell(self, x, y):
        info = self.map_msg.info
        return int((x - info.origin.position.x) / info.resolution), int((y - info.origin.position.y) / info.resolution)

    def cell_to_world(self, cell):
        gx, gy = cell
        info = self.map_msg.info
        return (
            info.origin.position.x + (gx + 0.5) * info.resolution,
            info.origin.position.y + (gy + 0.5) * info.resolution,
        )

    @staticmethod
    def grid_line_cells(start, end):
        x0, y0 = start
        x1, y1 = end
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        error = dx - dy
        cells = []
        while True:
            cells.append((x0, y0))
            if x0 == x1 and y0 == y1:
                return cells
            doubled = 2 * error
            if doubled > -dy:
                error -= dy
                x0 += sx
            if doubled < dx:
                error += dx
                y0 += sy

    def direct_path_clear(self, pose, target_cell):
        if self.latest_traversable is None:
            return True
        start = self.world_to_cell(pose[0], pose[1])
        for cell in self.grid_line_cells(start, target_cell)[1:]:
            if not self.inside(*cell) or not self.latest_traversable[self.index(cell)]:
                return False
        return True

    def inside(self, gx, gy):
        return 0 <= gx < self.map_msg.info.width and 0 <= gy < self.map_msg.info.height

    def index(self, cell):
        return cell[1] * self.map_msg.info.width + cell[0]

    def distance_field(self, sources, max_distance_cells):
        width = self.map_msg.info.width
        height = self.map_msg.info.height
        distances = np.full((height, width), np.inf, dtype=np.float32)
        queue = []
        for x, y in sources:
            if 0 <= x < width and 0 <= y < height and distances[y, x] > 0.0:
                distances[y, x] = 0.0
                heapq.heappush(queue, (0.0, x, y))
        neighbors = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
        ]
        while queue:
            distance_cells, cx, cy = heapq.heappop(queue)
            if distance_cells > distances[cy, cx] + 1e-5:
                continue
            if distance_cells >= max_distance_cells:
                continue
            for dx, dy, step in neighbors:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < width and 0 <= ny < height):
                    continue
                candidate = distance_cells + step
                if candidate < distances[ny, nx] and candidate <= max_distance_cells:
                    distances[ny, nx] = candidate
                    heapq.heappush(queue, (candidate, nx, ny))
        return distances

    def build_navigation_grid(self, inflate_radius=None, costmap_radius=None):
        width = self.map_msg.info.width
        height = self.map_msg.info.height
        data = self.map_msg.data
        traversable = [False] * len(data)
        obstacles = []
        for index, value in enumerate(data):
            if 0 <= value <= self.free_threshold:
                traversable[index] = True
            if value >= self.occupied_threshold:
                obstacles.append((index % width, index // width))

        unknown_boundaries = []
        for y in range(height):
            for x in range(width):
                index = y * width + x
                if data[index] >= 0:
                    continue
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < width and 0 <= ny < height:
                        neighbor = data[ny * width + nx]
                        if 0 <= neighbor <= self.free_threshold:
                            unknown_boundaries.append((x, y))
                            break

        resolution = max(self.map_msg.info.resolution, 0.01)
        selected_inflate_radius = (
            self.inflate_radius if inflate_radius is None else inflate_radius
        )
        selected_costmap_radius = (
            self.costmap_radius if costmap_radius is None else costmap_radius
        )
        lethal_cells = selected_inflate_radius / resolution
        cost_cells = max(lethal_cells + 1.0, selected_costmap_radius / resolution)
        unknown_cost_cells = max(1.0, self.unknown_cost_radius / resolution)
        obstacle_distance = self.distance_field(obstacles, cost_cells)
        unknown_distance = self.distance_field(unknown_boundaries, unknown_cost_cells)

        costs = [0] * len(data)
        visualization = [-1] * len(data)
        span = max(1.0, cost_cells - lethal_cells)
        for index, value in enumerate(data):
            if value < 0:
                continue
            x, y = index % width, index // width
            distance_cells = float(obstacle_distance[y, x])
            if value >= self.occupied_threshold or distance_cells <= lethal_cells:
                traversable[index] = False
                costs[index] = 100
                visualization[index] = 100
            elif distance_cells < cost_cells:
                ratio = (cost_cells - distance_cells) / span
                costs[index] = int(clamp(99.0 * ratio * ratio, 1.0, 99.0))
                visualization[index] = costs[index]
            else:
                visualization[index] = 0
            boundary_distance = float(unknown_distance[y, x])
            if traversable[index] and boundary_distance < unknown_cost_cells:
                boundary_ratio = (unknown_cost_cells - boundary_distance) / unknown_cost_cells
                boundary_cost = int(clamp(75.0 * self.unknown_cost_weight * boundary_ratio, 1.0, 75.0))
                costs[index] = max(costs[index], boundary_cost)
                visualization[index] = max(visualization[index], boundary_cost)

        costmap = OccupancyGrid()
        costmap.header = self.map_msg.header
        costmap.header.stamp = rospy.Time.now()
        costmap.info = self.map_msg.info
        costmap.data = visualization
        self.costmap_pub.publish(costmap)
        self.latest_traversable = traversable
        return traversable, costs

    def choose_relaxed_recovery_goal(self, pose):
        """在正常膨胀封死门洞时，使用更保守范围内的降级栅格寻找下一目标。"""
        traversable, costs = self.build_navigation_grid(
            inflate_radius=self.relaxed_inflate_radius,
            costmap_radius=self.relaxed_costmap_radius,
        )
        start = self.nearest_traversable(
            self.world_to_cell(pose[0], pose[1]), traversable
        )
        if start is None:
            return None, [], None
        parent, distance, travel_distance = self.dijkstra(start, traversable, costs)

        goal, plan = self.choose_frontier(
            pose, parent, distance, travel_distance, traversable
        )
        if goal is not None and len(plan) >= 2:
            return goal, plan, "frontier"

        goal = self.choose_closure_goal(pose, distance, travel_distance)
        plan = self.reconstruct_path(goal, parent) if goal is not None else []
        if goal is not None and len(plan) >= 2:
            return goal, plan, "closure"

        goal = self.choose_patrol_goal(pose, parent, distance, travel_distance)
        plan = self.reconstruct_path(goal, parent) if goal is not None else []
        if goal is not None and len(plan) >= 2:
            return goal, plan, "patrol"
        return None, [], None

    def nearest_traversable(self, start, traversable, max_radius=12):
        sx, sy = start
        for radius in range(max_radius + 1):
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if max(abs(dx), abs(dy)) != radius:
                        continue
                    cell = sx + dx, sy + dy
                    if self.inside(*cell) and traversable[self.index(cell)]:
                        return cell
        return None

    def dijkstra(self, start, traversable, costs):
        width = self.map_msg.info.width
        parent = {}
        distance = {start: 0}
        travel_distance = {start: 0}
        queue = [(0, start)]
        neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        expansions = 0
        while queue and expansions < self.max_bfs_cells:
            current_cost, cell = heapq.heappop(queue)
            if current_cost != distance.get(cell):
                continue
            expansions += 1
            for dx, dy in neighbors:
                nxt = cell[0] + dx, cell[1] + dy
                if not self.inside(*nxt):
                    continue
                if not traversable[nxt[1] * width + nxt[0]]:
                    continue
                if dx and dy:
                    side_a = (cell[0] + dx, cell[1])
                    side_b = (cell[0], cell[1] + dy)
                    if not self.inside(*side_a) or not self.inside(*side_b):
                        continue
                    if not traversable[self.index(side_a)] or not traversable[self.index(side_b)]:
                        continue
                step = 14 if dx and dy else 10
                penalty = int(costs[nxt[1] * width + nxt[0]] * self.costmap_weight)
                candidate = current_cost + step + penalty
                if candidate >= distance.get(nxt, 10 ** 18):
                    continue
                parent[nxt] = cell
                distance[nxt] = candidate
                travel_distance[nxt] = travel_distance[cell] + step
                heapq.heappush(queue, (candidate, nxt))
        return parent, distance, travel_distance

    def is_frontier(self, cell, traversable):
        if not traversable[self.index(cell)]:
            return False
        data = self.coverage_data()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = cell[0] + dx, cell[1] + dy
                if self.inside(nx, ny) and data[ny * self.map_msg.info.width + nx] < 0:
                    return True
        return False

    def cluster_frontiers(self, frontier_cells):
        frontier_set = set(frontier_cells)
        clusters = []
        while frontier_set:
            seed = frontier_set.pop()
            cluster = [seed]
            queue = collections.deque([seed])
            while queue:
                cx, cy = queue.popleft()
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nxt = cx + dx, cy + dy
                        if nxt in frontier_set:
                            frontier_set.remove(nxt)
                            cluster.append(nxt)
                            queue.append(nxt)
            if len(cluster) >= self.min_frontier_cells:
                clusters.append(cluster)
        return clusters

    def reconstruct_path(self, goal, parent):
        path = [goal]
        while path[-1] in parent:
            path.append(parent[path[-1]])
        path.reverse()
        return path

    def cluster_target(self, cluster, distance):
        centroid_x = sum(cell[0] for cell in cluster) / float(len(cluster))
        centroid_y = sum(cell[1] for cell in cluster) / float(len(cluster))
        reachable = [cell for cell in cluster if cell in distance]
        if not reachable:
            return None
        return min(
            reachable,
            key=lambda cell: (
                (cell[0] - centroid_x) * (cell[0] - centroid_x) +
                (cell[1] - centroid_y) * (cell[1] - centroid_y)
            ),
        )

    def all_frontier_cells(self, traversable):
        """一次遍历提取全部前沿，之后再区分地面可达和需飞行桥接的簇。"""
        data = self.coverage_data()
        width = self.map_msg.info.width
        height = self.map_msg.info.height
        frontiers = []
        for cell_y in range(height):
            row = cell_y * width
            for cell_x in range(width):
                if not traversable[row + cell_x]:
                    continue
                found_unknown = False
                for offset_y in (-1, 0, 1):
                    for offset_x in (-1, 0, 1):
                        if offset_x == 0 and offset_y == 0:
                            continue
                        next_x = cell_x + offset_x
                        next_y = cell_y + offset_y
                        if (
                            0 <= next_x < width
                            and 0 <= next_y < height
                            and data[next_y * width + next_x] < 0
                        ):
                            found_unknown = True
                            break
                    if found_unknown:
                        break
                if found_unknown:
                    frontiers.append((cell_x, cell_y))
        return frontiers

    def refresh_unreachable_frontier_candidates(
        self, pose, unreachable_clusters
    ):
        """把地面连通域之外的真实前沿登记为低频飞行桥接候选。"""
        now = rospy.Time.now()
        self.unreachable_frontier_blacklist = {
            key: expiry
            for key, expiry in self.unreachable_frontier_blacklist.items()
            if now <= expiry
        }
        candidates = []
        for cluster in unreachable_clusters:
            centroid_x = sum(cell[0] for cell in cluster) / float(len(cluster))
            centroid_y = sum(cell[1] for cell in cluster) / float(len(cluster))
            target = min(
                cluster,
                key=lambda cell: (
                    (cell[0] - centroid_x) ** 2
                    + (cell[1] - centroid_y) ** 2
                ),
            )
            point = self.cell_to_world(target)
            distance = math.hypot(point[0] - pose[0], point[1] - pose[1])
            key = (round(point[0], 1), round(point[1], 1))
            if (
                distance < self.unreachable_frontier_min_distance
                or key in self.unreachable_frontier_blacklist
                or self.is_blacklisted(point[0], point[1])
            ):
                continue
            candidates.append(
                {
                    "cell": target,
                    "point": point,
                    "cells": len(cluster),
                    "distance": distance,
                    "score": (
                        self.frontier_gain_weight * math.sqrt(len(cluster))
                        - 0.18 * distance
                    ),
                }
            )
        self.unreachable_frontier_candidates = sorted(
            candidates,
            key=lambda item: (-item["score"], item["distance"]),
        )

    def choose_frontier(self, pose, parent, distance, travel_distance, traversable):
        now = rospy.Time.now()
        for key, expiry in list(self.blacklist.items()):
            if now > expiry:
                del self.blacklist[key]

        all_clusters = self.cluster_frontiers(
            self.all_frontier_cells(traversable)
        )
        reachable_cells = set(distance)
        clusters = [
            cluster
            for cluster in all_clusters
            if any(cell in reachable_cells for cell in cluster)
        ]
        unreachable_clusters = [
            cluster
            for cluster in all_clusters
            if not any(cell in reachable_cells for cell in cluster)
        ]
        self.last_frontier_cell_count = sum(len(cluster) for cluster in clusters)
        self.last_unreachable_frontier_cell_count = sum(
            len(cluster) for cluster in unreachable_clusters
        )
        self.refresh_unreachable_frontier_candidates(
            pose, unreachable_clusters
        )
        self.publish_frontiers(clusters, unreachable_clusters)
        if not clusters:
            return None, []

        rx, ry, yaw = pose
        best = None
        best_score = -float("inf")
        for cluster in clusters:
            target = self.cluster_target(cluster, distance)
            if target is None:
                continue
            wx, wy = self.cell_to_world(target)
            if self.is_blacklisted(wx, wy):
                continue
            path_cost = travel_distance.get(target, 10 ** 9) * self.map_msg.info.resolution / 10.0
            if path_cost < self.min_frontier_path_distance:
                continue
            heading = math.atan2(wy - ry, wx - rx)
            alignment = math.cos(angle_diff(heading, yaw))
            gain = math.sqrt(len(cluster))
            view_yaw = self.frontier_unknown_heading(target, heading)
            view_gain = self.visible_unknown_cells(
                target,
                max(3, self.frontier_probe_unknown_radius),
                None,
                center_angle=view_yaw,
                field_of_view=self.sensor_horizontal_fov,
            )
            score = (
                self.frontier_gain_weight * gain -
                self.frontier_distance_weight * path_cost +
                self.frontier_heading_weight * alignment +
                self.frontier_view_gain_weight * math.sqrt(view_gain) -
                self.frontier_view_yaw_cost_weight * abs(angle_diff(view_yaw, yaw)) +
                self.frontier_far_bonus * min(path_cost, 8.0)
            )
            if self.current_goal_cell is not None:
                goal_delta = math.hypot(
                    target[0] - self.current_goal_cell[0],
                    target[1] - self.current_goal_cell[1],
                ) * self.map_msg.info.resolution
                if goal_delta < 0.7:
                    score += self.frontier_goal_hysteresis
            if score > best_score:
                best_score = score
                best = target

        if best is None:
            return None, []
        return best, self.reconstruct_path(best, parent)

    def choose_patrol_goal(self, pose, parent, distance, travel_distance):
        """Pick a reachable free-space waypoint when frontier clusters are weak."""
        rx, ry, yaw = pose
        data = self.coverage_data()
        width = self.map_msg.info.width
        radius = max(2, self.patrol_unknown_radius)
        stride = max(2, self.patrol_cell_stride)
        best = None
        best_score = -float("inf")
        integral_width = width + 1
        unknown_integral = [0] * ((self.map_msg.info.height + 1) * integral_width)
        for y in range(self.map_msg.info.height):
            row_sum = 0
            source_row = y * width
            integral_row = (y + 1) * integral_width
            previous_row = y * integral_width
            for x in range(width):
                if data[source_row + x] < 0:
                    row_sum += 1
                unknown_integral[integral_row + x + 1] = (
                    unknown_integral[previous_row + x + 1] + row_sum
                )

        for cell in distance:
            if cell[0] % stride or cell[1] % stride:
                continue
            path_cost = travel_distance[cell] * self.map_msg.info.resolution / 10.0
            if path_cost < self.patrol_min_distance or path_cost > self.patrol_max_distance:
                continue

            x0 = max(0, cell[0] - radius)
            y0 = max(0, cell[1] - radius)
            x1 = min(width - 1, cell[0] + radius)
            y1 = min(self.map_msg.info.height - 1, cell[1] + radius)
            unknown_gain = (
                unknown_integral[(y1 + 1) * integral_width + x1 + 1] -
                unknown_integral[y0 * integral_width + x1 + 1] -
                unknown_integral[(y1 + 1) * integral_width + x0] +
                unknown_integral[y0 * integral_width + x0]
            )
            if unknown_gain < self.patrol_min_visible_unknown:
                continue

            visible_unknown = self.visible_unknown_gain(cell, radius)
            if visible_unknown < self.patrol_min_visible_unknown:
                continue

            wx, wy = self.cell_to_world(cell)
            if self.is_blacklisted(wx, wy):
                continue
            heading = math.atan2(wy - ry, wx - rx)
            alignment = math.cos(angle_diff(heading, yaw))
            repeat_penalty = 0.0
            for old_x, old_y in self.recent_patrol_goals:
                repeat_penalty = max(
                    repeat_penalty,
                    clamp(1.4 - math.hypot(wx - old_x, wy - old_y), 0.0, 1.4),
                )
            nearest_visit = 2.5
            for old_x, old_y in self.visited_positions:
                nearest_visit = min(nearest_visit, math.hypot(wx - old_x, wy - old_y))
            score = (
                0.72 * math.sqrt(visible_unknown) +
                0.38 * min(path_cost, 5.5) +
                0.40 * alignment -
                2.8 * repeat_penalty +
                0.85 * min(nearest_visit, 2.5)
            )
            if self.current_goal_cell is not None and self.current_goal_source == "patrol":
                goal_delta = math.hypot(
                    cell[0] - self.current_goal_cell[0],
                    cell[1] - self.current_goal_cell[1],
                ) * self.map_msg.info.resolution
                if goal_delta < 0.7:
                    score += self.frontier_goal_hysteresis
            if score > best_score:
                best_score = score
                best = cell
        return best

    def visible_unknown_gain(self, cell, radius):
        """Count unknown cells visible from a patrol cell without looking through walls."""
        return self.visible_unknown_cells(cell, radius, None)

    def visible_unknown_cells(
        self,
        cell,
        radius,
        bounds,
        center_angle=None,
        field_of_view=2.0 * math.pi,
    ):
        data = self.coverage_data()
        width = self.map_msg.info.width
        visible = set()
        field_of_view = min(2.0 * math.pi, max(0.05, field_of_view))
        ray_count = max(
            8,
            int(math.ceil(max(24, radius * 2) * field_of_view / (2.0 * math.pi))),
        )
        start_angle = (
            -math.pi
            if center_angle is None
            else center_angle - 0.5 * field_of_view
        )
        for ray in range(ray_count):
            angle = start_angle + field_of_view * (ray + 0.5) / ray_count
            last = None
            for step in range(1, radius + 1):
                sample = (
                    cell[0] + int(round(math.cos(angle) * step)),
                    cell[1] + int(round(math.sin(angle) * step)),
                )
                if sample == last:
                    continue
                last = sample
                if not self.inside(*sample):
                    break
                value = data[sample[1] * width + sample[0]]
                if value >= self.occupied_threshold:
                    break
                inside_bounds = (
                    bounds is None or
                    (bounds[0] <= sample[0] <= bounds[2] and
                     bounds[1] <= sample[1] <= bounds[3])
                )
                if value < 0 and inside_bounds:
                    visible.add(sample)
        return len(visible)

    def interior_unknown_region(self):
        data = self.coverage_data()
        width = self.map_msg.info.width
        if self.home_position is not None and all(math.isfinite(value) for value in self.closure_bounds):
            min_cell = self.world_to_cell(
                self.home_position[0] + self.closure_bounds[0],
                self.home_position[1] + self.closure_bounds[1],
            )
            max_cell = self.world_to_cell(
                self.home_position[0] + self.closure_bounds[2],
                self.home_position[1] + self.closure_bounds[3],
            )
            min_x = max(0, min(min_cell[0], max_cell[0]))
            max_x = min(width - 1, max(min_cell[0], max_cell[0]))
            min_y = max(0, min(min_cell[1], max_cell[1]))
            max_y = min(self.map_msg.info.height - 1, max(min_cell[1], max_cell[1]))
            if min_x < max_x and min_y < max_y:
                bounds = (min_x, min_y, max_x, max_y)
                self.last_interior_unknown_count = sum(
                    1
                    for y in range(min_y, max_y + 1)
                    for x in range(min_x, max_x + 1)
                    if data[y * width + x] < 0
                )
                return bounds

        occupied = [index for index, value in enumerate(data) if value >= self.occupied_threshold]
        if len(occupied) < 40:
            self.last_interior_unknown_count = 10 ** 9
            return None
        margin = max(1, self.closure_bbox_margin)
        min_x = min(index % width for index in occupied) + margin
        max_x = max(index % width for index in occupied) - margin
        min_y = min(index // width for index in occupied) + margin
        max_y = max(index // width for index in occupied) - margin
        if min_x >= max_x or min_y >= max_y:
            self.last_interior_unknown_count = 10 ** 9
            return None
        bounds = (min_x, min_y, max_x, max_y)
        self.last_interior_unknown_count = sum(
            1
            for y in range(min_y, max_y + 1)
            for x in range(min_x, max_x + 1)
            if data[y * width + x] < 0
        )
        return bounds

    def choose_closure_goal(self, pose, distance, travel_distance):
        """Choose a new free-space viewpoint for interior lidar shadow gaps."""
        if self.completion_min_known_cells <= 0:
            return None
        if (self.mapping_start_time is None or
                rospy.Time.now() - self.mapping_start_time < self.closure_min_runtime):
            return None
        if self.current_known_cell_count < self.completion_min_known_cells * self.closure_start_ratio:
            return None
        bounds = self.interior_unknown_region()
        if (
            bounds is None
            or self.last_interior_unknown_count
            <= self.maximum_interior_unknown_for_floor()
        ):
            return None

        rx, ry, yaw = pose
        radius = max(4, self.closure_unknown_radius)
        stride = max(2, self.closure_cell_stride)
        best = None
        best_score = -float("inf")
        for cell in distance:
            if cell[0] % stride or cell[1] % stride:
                continue
            path_cost = travel_distance[cell] * self.map_msg.info.resolution / 10.0
            if path_cost < self.closure_min_distance or path_cost > self.closure_max_distance:
                continue
            visible_unknown = self.visible_unknown_cells(cell, radius, bounds)
            if visible_unknown < self.closure_min_visible_unknown:
                continue
            wx, wy = self.cell_to_world(cell)
            if self.is_blacklisted(wx, wy):
                continue
            repeat_penalty = 0.0
            for old_x, old_y in self.recent_closure_goals:
                repeat_penalty = max(
                    repeat_penalty,
                    clamp(1.2 - math.hypot(wx - old_x, wy - old_y), 0.0, 1.2),
                )
            heading = math.atan2(wy - ry, wx - rx)
            alignment = math.cos(angle_diff(heading, yaw))
            score = (
                1.05 * math.sqrt(visible_unknown) +
                0.16 * min(path_cost, 6.0) +
                0.22 * alignment -
                3.4 * repeat_penalty
            )
            if score > best_score:
                best_score = score
                best = cell
        return best

    def choose_home_goal(self, parent, distance, traversable):
        if self.home_position is None:
            return None, []
        home = self.world_to_cell(self.home_position[0], self.home_position[1])
        home = self.nearest_traversable(home, traversable, max_radius=20)
        if home is None or home not in distance:
            return None, []
        return home, self.reconstruct_path(home, parent)

    def frontier_unknown_heading(self, cell, fallback_yaw):
        radius = max(2, self.frontier_probe_unknown_radius)
        vector_x = 0.0
        vector_y = 0.0
        width = self.map_msg.info.width
        data = self.coverage_data()
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = cell[0] + dx, cell[1] + dy
                if not self.inside(nx, ny) or data[ny * width + nx] >= 0:
                    continue
                weight = 1.0 / max(1.0, math.hypot(dx, dy))
                vector_x += dx * weight
                vector_y += dy * weight
        if math.hypot(vector_x, vector_y) < 0.5:
            return fallback_yaw
        return math.atan2(vector_y, vector_x)

    def unknown_cells_near(self, cell, radius=None):
        radius = radius or self.frontier_probe_unknown_radius
        count = 0
        width = self.map_msg.info.width
        coverage = self.coverage_data()
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                nx, ny = cell[0] + dx, cell[1] + dy
                if self.inside(nx, ny) and coverage[ny * width + nx] < 0:
                    count += 1
        return count

    def start_frontier_probe(self, pose, goal_cell):
        self.frontier_probe_active = True
        self.frontier_probe_start = self.motion_position(pose)
        self.frontier_probe_heading = self.frontier_unknown_heading(goal_cell, pose[2])
        self.frontier_probe_until = rospy.Time.now() + self.frontier_probe_seconds
        self.current_plan = []
        self.current_goal_cell = None
        self.current_goal_world = None
        self.current_goal_source = None
        self.goal_deadline = rospy.Time(0)
        self.committed_goal_unreachable_cycles = 0
        self.last_plan_time = rospy.Time.now()
        self.reset_spin_monitor()

    def frontier_probe_command(self, pose):
        if not self.frontier_probe_active:
            return None
        now = rospy.Time.now()
        current = self.motion_position(pose)
        moved = math.hypot(
            current[0] - self.frontier_probe_start[0],
            current[1] - self.frontier_probe_start[1],
        )
        desired_heading = angle_diff(self.frontier_probe_heading, pose[2])
        front = self.heading_clearance(0.0)
        if (moved >= self.frontier_probe_distance or now >= self.frontier_probe_until or
                (abs(desired_heading) < 0.45 and
                 front <= self.front_stop_distance + self.local_stop_margin + 0.04)):
            self.frontier_probe_active = False
            self.last_plan_time = rospy.Time(0)
            self.status_pub.publish("frontier deep probe complete: replanning")
            return None
        return self.local_avoidance_command(desired_heading, self.frontier_probe_speed)

    def finish_cartographer_trajectory(self):
        if FinishTrajectory is None:
            self.capture_map_to_odom()
            self.navigation_handoff_ready = True
            if self.finish_cartographer_on_complete:
                rospy.logwarn(
                    "cartographer_ros_msgs is unavailable; skipping trajectory finish"
                )
            return
        if not self.finish_cartographer_on_complete or self.finish_trajectory_started:
            self.capture_map_to_odom()
            self.navigation_handoff_ready = True
            return
        self.finish_trajectory_started = True
        self.capture_map_to_odom()

        def call_service():
            try:
                rospy.wait_for_service("/finish_trajectory", timeout=2.0)
                response = rospy.ServiceProxy("/finish_trajectory", FinishTrajectory)(0)
                rospy.loginfo("Cartographer trajectory finish: %s", response.status.message)
                rospy.sleep(1.0)
            except Exception as exc:
                rospy.logwarn("Could not finish Cartographer trajectory: %s", exc)
            finally:
                self.capture_map_to_odom()
                self.navigation_handoff_ready = True

        thread = threading.Thread(target=call_service)
        thread.daemon = True
        thread.start()

    def capture_map_to_odom(self):
        if not self.hold_map_to_odom_on_completion or self.map_frame == "odom":
            return
        try:
            self.held_map_to_odom = self.tf_buffer.lookup_transform(
                "map", "odom", rospy.Time(0), rospy.Duration(0.25)
            )
        except Exception as exc:
            rospy.logwarn("Could not capture map to odom handoff transform: %s", exc)

    def publish_held_map_to_odom(self):
        if self.held_map_to_odom is None:
            return
        self.held_map_to_odom.header.stamp = rospy.Time.now()
        self.tf_broadcaster.sendTransform(self.held_map_to_odom)

    def complete_mapping(self, status):
        self.current_plan = []
        self.current_goal_cell = None
        self.current_goal_world = None
        self.current_goal_source = None
        self.goal_deadline = rospy.Time(0)
        self.committed_goal_unreachable_cycles = 0
        self.local_target = None
        self.frontier_probe_active = False
        self.returning_home = False
        self.mapping_completed = True
        self.completed_pub.publish(True)
        self.publish_cmd(Twist(), immediate=True)
        self.status_pub.publish(status)
        self.finish_cartographer_trajectory()

    def completion_ready(self, now):
        if self.mapping_start_time is None:
            return False
        coverage_closed = (
            self.current_known_cell_count >= self.completion_min_known_cells and
            self.last_interior_unknown_count
            <= self.maximum_interior_unknown_for_floor()
        )
        return coverage_completion_ready(
            self.no_frontier_cycles,
            self.completion_no_frontier_cycles,
            self.last_frontier_cell_count,
            coverage_closed,
            now - self.mapping_start_time >= self.completion_min_runtime,
            now - self.last_map_growth_time >= self.completion_stable_seconds,
            self.total_travel_distance >= self.completion_min_travel_distance,
            self.completion_max_residual_frontier_cells,
        )

    def update_coverage_progress(self, pose):
        position = self.motion_position(pose)
        if self.travel_reference is not None:
            step = math.hypot(
                position[0] - self.travel_reference[0],
                position[1] - self.travel_reference[1],
            )
            if step < 0.8:
                self.total_travel_distance += step
        self.travel_reference = position
        if (self.last_visit_position is None or math.hypot(
                position[0] - self.last_visit_position[0],
                position[1] - self.last_visit_position[1]) >= self.visit_record_distance):
            self.visited_positions.append(position)
            self.last_visit_position = position

    def publish_frontiers(self, clusters, unreachable_clusters=None):
        msg = MarkerArray()
        clear = Marker()
        clear.header.frame_id = self.map_frame
        clear.header.stamp = rospy.Time.now()
        clear.action = Marker.DELETEALL
        msg.markers.append(clear)

        groups = (
            ("active_frontiers", clusters, (0.05, 0.85, 1.0)),
            (
                "flight_frontiers",
                unreachable_clusters or [],
                (1.0, 0.40, 0.05),
            ),
        )
        marker_id = 0
        for namespace, group_clusters, color in groups:
            for cluster in group_clusters[:40]:
                marker = Marker()
                marker.header.frame_id = self.map_frame
                marker.header.stamp = clear.header.stamp
                marker.ns = namespace
                marker.id = marker_id
                marker_id += 1
                marker.type = Marker.POINTS
                marker.action = Marker.ADD
                marker.scale.x = 0.10
                marker.scale.y = 0.10
                marker.color.r = color[0]
                marker.color.g = color[1]
                marker.color.b = color[2]
                marker.color.a = 0.95
                for cell in cluster[::max(1, len(cluster) // 120)]:
                    point = Point()
                    point.x, point.y = self.cell_to_world(cell)
                    point.z = 0.03
                    marker.points.append(point)
                msg.markers.append(marker)
        self.frontier_pub.publish(msg)

    def publish_path(self, cell_path):
        path = Path()
        path.header.frame_id = self.map_frame
        path.header.stamp = rospy.Time.now()
        for cell in cell_path:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x, pose.pose.position.y = self.cell_to_world(cell)
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)
        self.path_pub.publish(path)

    def publish_target(self, target):
        msg = PoseStamped()
        msg.header.frame_id = self.map_frame
        msg.header.stamp = rospy.Time.now()
        msg.pose.position.x = target[0]
        msg.pose.position.y = target[1]
        msg.pose.orientation.w = 1.0
        self.target_pub.publish(msg)

    def select_flight_escape_goal(self, pose):
        """从历史轨迹反向寻找进入死角前的已验证落点。"""
        if self.map_msg is None or not self.visited_positions:
            return None
        current = self.motion_position(pose)

        def is_safe(candidate):
            cell = self.world_to_cell(*candidate)
            if not self.inside(*cell):
                return False
            if (
                self.latest_traversable is not None
                and not self.latest_traversable[self.index(cell)]
            ):
                return False
            value = self.map_msg.data[self.index(cell)]
            if value < 0 or value >= self.occupied_threshold:
                return False
            return True

        candidate = choose_recent_escape_point(
            current,
            self.visited_positions,
            self.flight_escape_min_distance,
            self.flight_escape_max_distance,
            is_safe,
        )
        if candidate is None:
            return None
        return self.cell_to_world(self.world_to_cell(*candidate))

    def request_flight_escape(
        self, pose, goal_xy=None, reason="ground recovery exhausted"
    ):
        """请求一次同层起飞和落地。

        ``goal_xy`` 为空时仍按历史轨迹撤离死角；传入目标时则用于跨越轮式连通域
        到达地面不可达前沿。两种情况都必须由三维自由体素和上下 ToF 验证，不能
        把二维未知区直接当作可飞空间。
        """
        if not self.enable_flight_escape or self.flight_escape_pending:
            return False
        now = rospy.Time.now()
        if (
            self.flight_escape_last_request != rospy.Time(0)
            and now - self.flight_escape_last_request
            < self.flight_escape_cooldown
        ):
            return False
        if goal_xy is None:
            goal_xy = self.select_flight_escape_goal(pose)
        if goal_xy is None:
            return False

        current = self.motion_position(pose)
        floor_index = min(
            max(0, self.active_floor), len(self.ground_heights) - 1
        )
        goal = PoseStamped()
        goal.header.frame_id = self.map_frame
        goal.header.stamp = now
        goal.pose.position.x = goal_xy[0]
        goal.pose.position.y = goal_xy[1]
        goal.pose.position.z = self.ground_heights[floor_index]
        goal.pose.orientation.w = 1.0

        self.flight_escape_pending = True
        self.flight_escape_started = now
        self.flight_escape_last_request = now
        self.flight_escape_seen_activity = False
        self.flight_escape_inactive_since = rospy.Time(0)
        self.flight_escape_origin = current
        self.flight_escape_goal = goal_xy
        self.flight_escape_reason = reason
        self.recovery_mode = None
        self.current_plan = []
        self.current_goal_cell = None
        self.current_goal_world = None
        self.current_goal_source = None
        self.local_target = None
        self.last_plan_time = rospy.Time(0)
        self.reset_spin_monitor()
        self.publish_cmd(Twist(), immediate=True)
        self.flight_escape_pub.publish(goal)
        state = "%s; requesting forced same-floor flight to %.2f, %.2f" % (
            reason,
            goal_xy[0],
            goal_xy[1],
        )
        self.recovery_state_pub.publish(state)
        self.status_pub.publish(state)
        return True

    def request_unreachable_frontier_flight(self, pose):
        """地面目标耗尽后，用一次受控飞行桥接到另一自由连通域。"""
        if (
            not self.unreachable_frontier_flight_enabled
            or self.no_frontier_cycles < self.unreachable_frontier_min_cycles
            or not self.unreachable_frontier_candidates
        ):
            return False
        candidate = self.unreachable_frontier_candidates[0]
        point = candidate["point"]
        if not self.request_flight_escape(
            pose,
            goal_xy=point,
            reason=(
                "no reachable ground frontier; bridging to registered flight frontier"
            ),
        ):
            return False
        key = (round(point[0], 1), round(point[1], 1))
        self.unreachable_frontier_blacklist[key] = (
            rospy.Time.now() + self.unreachable_frontier_blacklist_seconds
        )
        return True

    def update_flight_escape_watchdog(self):
        """等待飞行规划/执行，并在明确失败后把控制权交还地面探索。"""
        if not self.flight_escape_pending:
            return
        now = rospy.Time.now()
        timed_out = (
            self.flight_escape_started != rospy.Time(0)
            and now - self.flight_escape_started >= self.flight_escape_timeout
        )
        inactive = (
            self.flight_escape_seen_activity
            and not self.bimodal_planning_active
            and not self.bimodal_control_active
        )
        if inactive:
            if self.flight_escape_inactive_since == rospy.Time(0):
                self.flight_escape_inactive_since = now
        else:
            self.flight_escape_inactive_since = rospy.Time(0)
        failed = (
            self.flight_escape_inactive_since != rospy.Time(0)
            and now - self.flight_escape_inactive_since >= rospy.Duration(2.0)
        )
        if not timed_out and not failed:
            self.status_pub.publish(
                "flight escape planning/execution active; ground commands paused"
            )
            return

        self.flight_escape_pending = False
        self.flight_escape_started = rospy.Time(0)
        self.flight_escape_seen_activity = False
        self.flight_escape_inactive_since = rospy.Time(0)
        self.flight_escape_origin = None
        self.flight_escape_goal = None
        reason = self.flight_escape_reason
        self.flight_escape_reason = "ground recovery"
        self.recovery_mode = None
        self.recovery_attempt = 0
        self.progress_pose = None
        self.progress_time = now
        self.stationary_pose = None
        self.stationary_time = now
        self.last_plan_time = rospy.Time(0)
        self.recovery_state_pub.publish("idle")
        self.status_pub.publish(
            "%s flight unavailable; resuming ground exploration without changing phase"
            % reason
        )

    def replan(self, pose):
        if self.map_msg is None:
            return False
        start = self.world_to_cell(pose[0], pose[1])
        traversable, costs = self.build_navigation_grid()
        start = self.nearest_traversable(start, traversable)
        if start is None:
            self.status_pub.publish("no traversable start cell")
            return False
        parent, distance, travel_distance = self.dijkstra(start, traversable, costs)
        now = rospy.Time.now()
        if self.returning_home:
            self.interior_unknown_region()
            if (self.current_known_cell_count < self.completion_min_known_cells or
                    self.last_interior_unknown_count
                    > self.maximum_interior_unknown_for_floor()):
                self.returning_home = False
                self.current_goal_cell = None
                self.current_goal_world = None
                self.current_goal_source = None
                self.status_pub.publish("map gap reopened: resuming closure scan")
        if self.returning_home:
            goal, plan = self.choose_home_goal(parent, distance, traversable)
            goal_source = "home"
        else:
            goal = None
            plan = []
            goal_source = self.current_goal_source
            closure_priority = (
                self.current_known_cell_count >= self.completion_min_known_cells and
                self.mapping_start_time is not None and
                now - self.mapping_start_time >= self.closure_min_runtime
            )
            if closure_priority:
                self.interior_unknown_region()
            committed_goal_active = (
                self.current_goal_world is not None
                and self.current_goal_source in (
                    "frontier", "closure", "patrol"
                )
                and (
                    self.hard_goal_commitment
                    or now - self.goal_started < self.goal_commitment
                )
            )
            if committed_goal_active:
                committed = self.world_to_cell(*self.current_goal_world)
                committed = self.nearest_traversable(committed, traversable, max_radius=5)
                if committed is not None and committed in distance:
                    goal = committed
                    plan = self.reconstruct_path(goal, parent)
                    goal_source = self.current_goal_source
                    self.committed_goal_unreachable_cycles = 0
                else:
                    self.committed_goal_unreachable_cycles += 1
                    if (
                        self.committed_goal_unreachable_cycles
                        < self.committed_goal_unreachable_limit
                    ):
                        # 新体素可能只让门角暂时收紧；先停下重试同一目标，不能立即
                        # 被另一侧刚出现的高收益前沿抢走。连续多次仍不可达才释放。
                        self.last_plan_time = now
                        self.current_plan = []
                        self.local_target = None
                        self.status_pub.publish(
                            "committed %s goal temporarily unreachable; retrying same target %d/%d"
                            % (
                                self.current_goal_source,
                                self.committed_goal_unreachable_cycles,
                                self.committed_goal_unreachable_limit,
                            )
                        )
                        return False
                    if self.current_goal_source == "frontier":
                        point = self.current_goal_world
                        key = (round(point[0], 1), round(point[1], 1))
                        if key not in self.unreachable_frontier_blacklist:
                            self.unreachable_frontier_candidates.insert(
                                0,
                                {
                                    "cell": self.world_to_cell(*point),
                                    "point": point,
                                    "cells": 1,
                                    "distance": math.hypot(
                                        point[0] - pose[0], point[1] - pose[1]
                                    ),
                                    "score": float("inf"),
                                },
                            )
                    self.current_goal_cell = None
                    self.current_goal_world = None
                    self.current_goal_source = None
                    self.goal_deadline = rospy.Time(0)
                    self.committed_goal_unreachable_cycles = 0
                    goal_source = None

            if (goal is None or len(plan) < 2) and closure_priority:
                # 即使统计阈值已经满足，也先尝试当前周期的闭环目标和前沿目标。
                # 完成判断统一放在所有正常/降级目标都失败之后，避免再次提前交棒。
                goal = self.choose_closure_goal(pose, distance, travel_distance)
                plan = self.reconstruct_path(goal, parent) if goal is not None else []
                goal_source = "closure"

            if goal is None or len(plan) < 2:
                goal, plan = self.choose_frontier(pose, parent, distance, travel_distance, traversable)
                goal_source = "frontier"
                if goal is not None and len(plan) >= 2:
                    self.no_frontier_cycles = 0
                else:
                    self.no_frontier_cycles += 1

            if (goal is None or len(plan) < 2) and not closure_priority:
                goal = self.choose_closure_goal(pose, distance, travel_distance)
                plan = self.reconstruct_path(goal, parent) if goal is not None else []
                goal_source = "closure"

            if goal is None or len(plan) < 2:
                relaxed_goal, relaxed_plan, relaxed_source = (
                    self.choose_relaxed_recovery_goal(pose)
                )
                if relaxed_goal is not None and len(relaxed_plan) >= 2:
                    goal, plan, goal_source = (
                        relaxed_goal,
                        relaxed_plan,
                        relaxed_source,
                    )
                    self.no_frontier_cycles = 0
                    self.status_pub.publish(
                        "doorway recovery: using reduced obstacle inflation"
                    )

            if (
                (goal is None or len(plan) < 2)
                and self.request_unreachable_frontier_flight(pose)
            ):
                self.last_plan_time = now
                return True

            if goal is None or len(plan) < 2:
                goal = self.choose_patrol_goal(pose, parent, distance, travel_distance)
                plan = self.reconstruct_path(goal, parent) if goal is not None else []
                goal_source = "patrol"

            if (goal is None or len(plan) < 2) and self.completion_ready(now):
                if self.return_home_on_complete:
                    self.returning_home = True
                    goal, plan = self.choose_home_goal(parent, distance, traversable)
                    goal_source = "home"
                    self.status_pub.publish("exploration complete: returning home")
                else:
                    self.complete_mapping("mapping completed: coverage stable")
                    return True
        self.last_plan_time = rospy.Time.now()
        if goal is None or len(plan) < 2:
            self.current_plan = []
            self.local_target = None
            if self.returning_home:
                self.status_pub.publish("returning home: waiting for a reachable path")
            else:
                self.status_pub.publish("no reachable frontier or patrol waypoint")
            return False
        same_goal = (
            self.current_goal_world is not None and
            self.current_goal_source == goal_source and
            math.hypot(
                self.cell_to_world(goal)[0] - self.current_goal_world[0],
                self.cell_to_world(goal)[1] - self.current_goal_world[1],
            ) < 0.65
        )
        self.current_goal_cell = goal
        self.current_goal_world = self.cell_to_world(goal)
        self.current_goal_source = goal_source
        self.current_plan = plan
        if not same_goal:
            self.goal_started = rospy.Time.now()
            path_length_m = max(
                0.0,
                (len(plan) - 1) * self.map_msg.info.resolution,
            )
            timeout_seconds = committed_goal_timeout_seconds(
                path_length_m,
                max(self.min_drive_speed, 0.65 * self.cruise_speed),
                self.goal_timeout.to_sec(),
                self.goal_timeout_time_factor,
                self.goal_timeout_overhead,
                self.goal_timeout_maximum,
            )
            self.goal_deadline = self.goal_started + rospy.Duration(
                timeout_seconds
            )
            self.committed_goal_unreachable_cycles = 0
            self.progress_pose = self.motion_position(pose)
            self.progress_time = rospy.Time.now()
            self.stationary_pose = self.motion_position(pose)
            self.stationary_time = rospy.Time.now()
        self.publish_path(plan)
        status = "%s goal, cells=%d" % (goal_source, len(plan))
        if self.goal_deadline != rospy.Time(0):
            status += ", commitment_remaining=%.1fs" % max(
                0.0, (self.goal_deadline - rospy.Time.now()).to_sec()
            )
        if goal_source == "closure":
            status += ", interior_unknown=%d" % self.last_interior_unknown_count
        self.status_pub.publish(status)
        return True

    def select_local_target(self, pose):
        if not self.current_plan:
            return None
        rx, ry = pose[0], pose[1]
        best_index = 0
        best_distance = float("inf")
        for index, cell in enumerate(self.current_plan[:80]):
            wx, wy = self.cell_to_world(cell)
            dist = math.hypot(wx - rx, wy - ry)
            if dist < best_distance:
                best_distance = dist
                best_index = index
        self.current_plan = self.current_plan[best_index:]

        accumulated = 0.0
        last = (rx, ry)
        farthest_clear = None
        # 低速/拐角使用短前视，高速直行才逐渐拉长，避免看向墙后的远点造成过冲。
        adaptive_lookahead = clamp(
            self.min_lookahead_distance
            + abs(self.last_command.linear.x) * self.lookahead_time,
            self.min_lookahead_distance,
            self.lookahead_distance,
        )
        for cell in self.current_plan:
            point = self.cell_to_world(cell)
            accumulated += math.hypot(point[0] - last[0], point[1] - last[1])
            direct = math.hypot(point[0] - rx, point[1] - ry)
            if direct >= self.min_local_target_distance:
                if not self.direct_path_clear(pose, cell):
                    break
                farthest_clear = point
            if accumulated >= adaptive_lookahead and farthest_clear is not None:
                return farthest_clear
            last = point
        if farthest_clear is not None:
            return farthest_clear
        final = self.cell_to_world(self.current_plan[-1])
        if math.hypot(final[0] - rx, final[1] - ry) < self.min_local_target_distance:
            self.current_plan = []
            self.last_plan_time = rospy.Time(0)
            return None
        self.current_plan = []
        self.last_plan_time = rospy.Time(0)
        return None

    def start_recovery(self, reason):
        if self.recovery_mode is not None:
            return
        now = rospy.Time.now()
        if now - self.last_recovery_time > self.recovery_reset_seconds:
            self.recovery_attempt = 0
        self.recovery_attempt += 1
        self.recovery_reason = reason
        self.frontier_probe_active = False
        self.last_recovery_time = now
        pose = self.pose()
        self.recovery_start_position = self.motion_position(pose) if pose is not None else None
        self.recovery_max_displacement = 0.0
        self.survey_active = False
        self.survey_start_yaw = None
        self.survey_heading_index = 0
        self.survey_heading_indices = []
        self.survey_heading_cursor = 0
        self.survey_hold_since = rospy.Time(0)
        self.last_survey_position = self.recovery_start_position
        self.maybe_blacklist_goal()
        self.remember_patrol_goal()
        self.remember_closure_goal()
        if (self.recovery_attempt >= self.strong_recovery_attempt and
                self.recovery_start_position is not None):
            self.add_blacklist_zone(
                self.recovery_start_position[0],
                self.recovery_start_position[1],
                self.strong_blacklist_radius,
                self.strong_blacklist_seconds,
            )
        left = self.side_clearance(1.0)
        right = self.side_clearance(-1.0)
        self.recovery_turn_sign = 1.0 if left >= right else -1.0
        if self.recovery_attempt % 3 == 0:
            self.recovery_turn_sign *= -1.0
        self.recovery_mode = "brake"
        self.recovery_until = now + self.brake_seconds
        self.blocked_since = None
        self.local_clear_since = rospy.Time(0)
        self.local_block_replan_requested = False
        self.local_heading_valid = False
        self.reset_spin_monitor()
        state = "%s: recovery attempt %d" % (reason, self.recovery_attempt)
        self.status_pub.publish(state)
        self.recovery_state_pub.publish(state)

    def best_escape_turn(self):
        best_heading = None
        best_score = -float("inf")
        for index in range(24):
            heading = -math.pi + index * (2.0 * math.pi / 24.0)
            clearance = self.map_direction_clearance(heading, max_distance=1.35)
            if clearance <= self.robot_front_radius + self.local_stop_margin:
                continue
            score = clearance - 0.06 * abs(heading)
            if abs(heading) < math.radians(35.0):
                score -= 0.18
            if score > best_score:
                best_score = score
                best_heading = heading
        return best_heading

    def begin_recovery_turn(self, now):
        left = self.side_clearance(1.0)
        right = self.side_clearance(-1.0)
        preferred = 1.0 if left >= right else -1.0
        if self.recovery_attempt % 3 != 0:
            self.recovery_turn_sign = preferred
        escape_heading = None
        if self.recovery_attempt >= self.strong_recovery_attempt:
            escape_heading = self.best_escape_turn()
        if escape_heading is not None and abs(escape_heading) > 0.18:
            self.recovery_turn_sign = 1.0 if escape_heading > 0.0 else -1.0
            self.recovery_turn_target = abs(escape_heading)
        else:
            self.recovery_turn_target = min(
                2.65,
                self.recovery_turn_target_angle + 0.35 * min(self.recovery_attempt - 1, 3),
            )
        pose = self.pose()
        self.recovery_turn_last_yaw = self.motion_yaw(pose) if pose is not None else None
        self.recovery_turn_accumulated = 0.0
        duration_scale = 1.8 * self.recovery_turn_target / max(0.2, self.recovery_turn_speed)
        self.recovery_mode = "turn"
        self.recovery_until = now + rospy.Duration(max(self.turn_seconds.to_sec(), duration_scale))

    def recovery_cmd(self):
        now = rospy.Time.now()
        cmd = Twist()
        if self.recovery_mode is not None:
            state = "recovery %s, attempt=%d" % (self.recovery_mode, self.recovery_attempt)
            self.status_pub.publish(state)
            self.recovery_state_pub.publish(state)
        pose = self.pose()
        if pose is not None and self.recovery_start_position is not None:
            current = self.motion_position(pose)
            self.recovery_max_displacement = max(
                self.recovery_max_displacement,
                math.hypot(
                    current[0] - self.recovery_start_position[0],
                    current[1] - self.recovery_start_position[1],
                ),
            )
        if self.recovery_mode == "brake":
            if now < self.recovery_until:
                return cmd
            rear_clearance = self.safe_rear_clearance()
            if rear_clearance > self.rear_stop_distance + 0.10:
                self.recovery_mode = "backup"
                backup_scale = 1.0 + 0.28 * min(self.recovery_attempt - 1, 3)
                backup_duration = self.backup_seconds.to_sec() * backup_scale
                if "dead end" in self.recovery_reason:
                    backup_duration += self.dead_end_backup_extra.to_sec()
                if self.recovery_attempt >= self.strong_recovery_attempt:
                    backup_duration = max(
                        backup_duration,
                        self.strong_backup_seconds.to_sec(),
                    )
                self.recovery_until = now + rospy.Duration(backup_duration)
            else:
                self.begin_recovery_turn(now)
        if self.recovery_mode == "backup":
            if now < self.recovery_until:
                if self.safe_rear_clearance() <= self.rear_stop_distance:
                    self.begin_recovery_turn(now)
                else:
                    cmd.linear.x = -self.backup_speed
                    if self.recovery_attempt < self.strong_recovery_attempt:
                        cmd.angular.z = -0.22 * self.recovery_turn_sign
                    return cmd
            else:
                self.begin_recovery_turn(now)
        if self.recovery_mode == "turn":
            pose = self.pose()
            if pose is not None:
                yaw = self.motion_yaw(pose)
                if self.recovery_turn_last_yaw is not None:
                    self.recovery_turn_accumulated += abs(angle_diff(yaw, self.recovery_turn_last_yaw))
                self.recovery_turn_last_yaw = yaw
            turn_side = self.side_clearance(self.recovery_turn_sign)
            other_side = self.side_clearance(-self.recovery_turn_sign)
            if (self.recovery_attempt < self.strong_recovery_attempt and
                    turn_side < self.side_stop_distance + 0.05 and
                    other_side > turn_side + 0.08):
                self.recovery_turn_sign *= -1.0
            if now < self.recovery_until and self.recovery_turn_accumulated < self.recovery_turn_target:
                cmd.angular.z = self.recovery_turn_sign * self.recovery_turn_speed
                return cmd
            self.recovery_mode = "probe"
            self.recovery_until = now + self.probe_seconds
        if self.recovery_mode == "probe":
            if now < self.recovery_until:
                front = self.heading_clearance(0.0)
                if front > self.front_stop_distance + self.local_stop_margin + 0.12:
                    cmd.linear.x = min(0.24, max(self.min_drive_speed, 0.18))
                    cmd.angular.z = 0.10 * self.recovery_turn_sign
                else:
                    cmd.angular.z = self.recovery_turn_sign * self.recovery_turn_speed
                return cmd
            pose = self.pose()
            clear_path = self.heading_clearance(0.0) >= self.recovery_clear_path_distance
            escaped = self.recovery_max_displacement >= self.recovery_min_escape_distance or clear_path
            self.recovery_mode = None
            self.current_plan = []
            self.current_goal_cell = None
            self.current_goal_world = None
            self.current_goal_source = None
            self.goal_deadline = rospy.Time(0)
            self.committed_goal_unreachable_cycles = 0
            self.last_plan_time = rospy.Time(0)
            self.progress_pose = None
            self.progress_time = now
            self.stationary_pose = None
            self.stationary_time = now
            self.reset_spin_monitor()
            if pose is not None:
                self.last_survey_position = self.motion_position(pose)
            self.survey_active = False
            self.survey_start_yaw = None
            self.survey_heading_index = 0
            self.survey_heading_indices = []
            self.survey_heading_cursor = 0
            self.survey_hold_since = rospy.Time(0)
            self.survey_suppressed_until = now + self.recovery_survey_suppression_seconds
            if self.recovery_attempt >= self.strong_recovery_attempt:
                self.dead_end_suppressed_until = now + self.post_recovery_grace
            self.recovery_state_pub.publish("idle")
            if (
                not escaped
                and self.recovery_attempt >= self.flight_escape_after_attempts
                and pose is not None
                and self.request_flight_escape(pose)
            ):
                return Twist()
            if not escaped and self.recovery_attempt < max(
                4, self.flight_escape_after_attempts + 1
            ):
                self.start_recovery("recovery made no progress")
                return Twist()
        return None

    def maybe_blacklist_goal(self):
        if self.current_goal_cell is None or self.current_goal_source == "home":
            return
        wx, wy = self.current_goal_world or self.cell_to_world(self.current_goal_cell)
        self.blacklist[(round(wx, 1), round(wy, 1))] = rospy.Time.now() + self.blacklist_seconds

    def add_blacklist_zone(self, x, y, radius, duration):
        self.blacklist_zones.append((x, y, radius, rospy.Time.now() + duration))

    def is_blacklisted(self, x, y):
        now = rospy.Time.now()
        blocked = False
        for point, expiry in list(self.blacklist.items()):
            if now > expiry:
                del self.blacklist[point]
                continue
            if math.hypot(x - point[0], y - point[1]) <= self.blacklist_radius:
                blocked = True
        active_zones = []
        for zx, zy, radius, expiry in self.blacklist_zones:
            if now > expiry:
                continue
            active_zones.append((zx, zy, radius, expiry))
            if math.hypot(x - zx, y - zy) <= radius:
                blocked = True
        self.blacklist_zones = active_zones
        return blocked

    def remember_patrol_goal(self):
        if self.current_goal_cell is None or self.current_goal_source != "patrol":
            return
        point = self.current_goal_world or self.cell_to_world(self.current_goal_cell)
        if not self.recent_patrol_goals or math.hypot(
                point[0] - self.recent_patrol_goals[-1][0],
                point[1] - self.recent_patrol_goals[-1][1]) > 0.3:
            self.recent_patrol_goals.append(point)

    def remember_closure_goal(self):
        if self.current_goal_cell is None or self.current_goal_source != "closure":
            return
        point = self.current_goal_world or self.cell_to_world(self.current_goal_cell)
        if not self.recent_closure_goals or math.hypot(
                point[0] - self.recent_closure_goals[-1][0],
                point[1] - self.recent_closure_goals[-1][1]) > 0.25:
            self.recent_closure_goals.append(point)

    def goal_reached(self, pose):
        if self.current_goal_cell is None:
            return False
        gx, gy = self.current_goal_world or self.cell_to_world(self.current_goal_cell)
        threshold = self.home_reached_distance if self.current_goal_source == "home" else self.goal_reached_distance
        return math.hypot(gx - pose[0], gy - pose[1]) < threshold

    def progress_failed(self, pose):
        now = rospy.Time.now()
        if self.last_command.linear.x < 0.16:
            self.progress_pose = self.motion_position(pose)
            self.progress_time = now
            return False
        if self.progress_pose is None:
            self.progress_pose = self.motion_position(pose)
            self.progress_time = now
            return False
        current = self.motion_position(pose)
        moved = math.hypot(current[0] - self.progress_pose[0], current[1] - self.progress_pose[1])
        if moved > self.stuck_distance:
            self.progress_pose = current
            self.progress_time = now
            return False
        return now - self.progress_time > self.stuck_timeout

    def stationary_failed(self, pose):
        now = rospy.Time.now()
        current = self.motion_position(pose)
        if self.stationary_pose is None:
            self.stationary_pose = current
            self.stationary_time = now
            return False
        moved = math.hypot(
            current[0] - self.stationary_pose[0],
            current[1] - self.stationary_pose[1],
        )
        if moved >= self.stationary_distance:
            self.stationary_pose = current
            self.stationary_time = now
            return False
        return now - self.stationary_time > self.stationary_timeout

    def begin_local_block(self, now, preferred_sign):
        """锁定一次局部绕障方向；持续阻塞时立即让旧路径失效。"""
        self.local_clear_since = rospy.Time(0)
        if self.blocked_since is None:
            self.blocked_since = now
            self.blocked_turn_sign = 1.0 if preferred_sign >= 0.0 else -1.0
            self.local_block_replan_requested = False
        if (
            not self.local_block_replan_requested
            and now - self.blocked_since >= self.local_block_replan_delay
        ):
            # 保留全局目标，仅要求规划器从最新地图重新找路。
            self.invalidate_local_path(preserve_goal=True)
            self.local_block_replan_requested = True

    def clear_local_block_if_stable(self, now):
        """净空持续稳定一小段时间后才解除方向锁，抑制左右振荡。"""
        if self.blocked_since is None:
            self.local_clear_since = rospy.Time(0)
            return
        if self.local_clear_since == rospy.Time(0):
            self.local_clear_since = now
            return
        if now - self.local_clear_since < self.local_clear_hold:
            return
        self.blocked_since = None
        self.local_clear_since = rospy.Time(0)
        self.local_block_replan_requested = False
        self.local_heading_valid = False

    def drive_command(self, pose, target):
        rx, ry, yaw = pose
        tx, ty = target
        dx, dy = tx - rx, ty - ry
        distance = math.hypot(dx, dy)
        bearing = angle_diff(math.atan2(dy, dx), yaw)
        turn_abs = abs(bearing)
        turn_factor = clamp(1.0 - turn_abs / 1.85, 0.28, 1.0)
        curvature_scale = clamp(
            1.0 - turn_abs / self.curvature_slow_angle,
            self.curvature_min_speed_scale,
            1.0,
        )
        turn_factor *= curvature_scale
        desired_speed = clamp(self.cruise_speed * turn_factor, self.min_drive_speed, self.cruise_speed)
        if distance < self.min_local_target_distance:
            desired_speed = min(desired_speed, max(0.12, distance))
        if (self.enable_dead_end_turn_recovery and turn_abs > 2.15 and
                rospy.Time.now() >= self.dead_end_suppressed_until):
            front = self.heading_clearance(0.0)
            left = self.side_clearance(1.0)
            right = self.side_clearance(-1.0)
            if front < self.dead_end_front_distance or min(left, right) < self.dead_end_side_distance:
                self.start_recovery("dead end turn-around")
                return Twist()
        if turn_abs > 2.25:
            desired_speed = 0.0
        return self.local_avoidance_command(bearing, desired_speed)

    def local_avoidance_command(self, desired_heading, desired_speed):
        cmd = Twist()
        front_clearance = self.heading_clearance(0.0)
        left = self.side_clearance(1.0)
        right = self.side_clearance(-1.0)
        if abs(desired_heading) >= self.in_place_turn_threshold:
            turn_speed = clamp(
                abs(self.turn_gain * desired_heading),
                self.in_place_turn_min_speed,
                self.max_angular_speed,
            )
            cmd.angular.z = turn_speed if desired_heading > 0.0 else -turn_speed
            self.clear_local_block_if_stable(rospy.Time.now())
            return cmd

        heading, clearance, safe = self.choose_local_heading(desired_heading)
        if (self.enable_dead_end_turn_recovery and
                rospy.Time.now() >= self.dead_end_suppressed_until and
                front_clearance < self.dead_end_front_distance and
                left < self.dead_end_side_distance and right < self.dead_end_side_distance):
            self.start_recovery("dead end blocked")
            return cmd
        if front_clearance < self.emergency_distance:
            now = rospy.Time.now()
            self.begin_local_block(now, 1.0 if left >= right else -1.0)
            if now - self.blocked_since > self.blocked_timeout:
                self.start_recovery("emergency path blocked")
            cmd.angular.z = min(1.15, self.max_angular_speed) * self.blocked_turn_sign
            return cmd
        if not safe:
            now = rospy.Time.now()
            self.begin_local_block(now, heading)
            if now - self.blocked_since > self.blocked_timeout:
                self.start_recovery("local path blocked")
            minimum_turn = min(0.55, self.max_angular_speed)
            turn_speed = clamp(abs(self.turn_gain * heading), minimum_turn, self.max_angular_speed)
            cmd.angular.z = self.blocked_turn_sign * turn_speed
            return cmd

        braking_clearance = (
            self.robot_front_radius + self.local_stop_margin +
            desired_speed * desired_speed / max(0.2, 2.0 * self.max_linear_deceleration)
        )
        if clearance <= braking_clearance:
            now = rospy.Time.now()
            self.begin_local_block(now, heading)
            cmd.angular.z = self.blocked_turn_sign * clamp(
                abs(self.turn_gain * heading), 0.65, self.max_angular_speed
            )
            if now - self.blocked_since > self.blocked_timeout:
                self.start_recovery("braking path blocked")
            return cmd

        self.clear_local_block_if_stable(rospy.Time.now())

        clearance_scale = clamp(
            (clearance - self.front_stop_distance) /
            max(0.05, self.front_slow_distance - self.front_stop_distance),
            0.20,
            1.0,
        )
        heading_scale = clamp(math.cos(abs(heading)), 0.0, 1.0)
        cmd.linear.x = clamp(desired_speed * clearance_scale * heading_scale, 0.0, self.cruise_speed)
        if abs(heading) > 0.62:
            cmd.linear.x = 0.0
        if (desired_speed > 0.01 and clearance > self.front_stop_distance + 0.22 and
                cmd.linear.x < self.min_drive_speed * 0.75 and abs(heading) < 1.2):
            cmd.linear.x = self.min_drive_speed * 0.75
        cmd.angular.z = clamp(self.turn_gain * heading, -self.max_angular_speed, self.max_angular_speed)
        if left < self.side_stop_distance and left < right and cmd.angular.z > -0.55:
            cmd.angular.z = min(-0.55, cmd.angular.z)
            cmd.linear.x = min(cmd.linear.x, self.min_drive_speed * 0.65)
        elif right < self.side_stop_distance and right < left and cmd.angular.z < 0.55:
            cmd.angular.z = max(0.55, cmd.angular.z)
            cmd.linear.x = min(cmd.linear.x, self.min_drive_speed * 0.65)
        return cmd

    def open_space_command(self):
        front = self.heading_clearance(0.0)
        left = self.finite_sector_clearance(0.20, self.scan_angle_max)
        right = self.finite_sector_clearance(self.scan_angle_min, -0.20)
        openness_turn = clamp((left - right) * 0.45, -0.75, 0.75)
        if front < self.front_slow_distance:
            desired_speed = 0.34
        else:
            desired_speed = self.cruise_speed
        return self.local_avoidance_command(openness_turn, desired_speed)

    def update(self, event):
        try:
            self.update_control(event)
        except Exception as exc:
            rospy.logerr_throttle(1.0, "active slam control error: %s", exc)
            self.current_plan = []
            self.current_goal_cell = None
            self.current_goal_world = None
            self.current_goal_source = None
            self.goal_deadline = rospy.Time(0)
            self.committed_goal_unreachable_cycles = 0
            self.last_plan_time = rospy.Time(0)
            self.reset_spin_monitor()
            self.publish_cmd(Twist())
            self.status_pub.publish("control error: stopped and retrying")

    def update_control(self, _event):
        if self.mapping_completed:
            self.publish_held_map_to_odom()
            if self.release_cmd_on_completion and self.navigation_handoff_ready:
                self.status_pub.publish("mapping completed: navigation control released")
            else:
                self.publish_cmd(Twist(), immediate=True)
                if self.release_cmd_on_completion:
                    self.status_pub.publish("mapping completed: finalizing navigation handoff")
                else:
                    self.status_pub.publish("mapping completed")
            return

        if self.flight_escape_pending:
            self.update_flight_escape_watchdog()
            self.publish_cmd(Twist(), immediate=True)
            return

        if not self.ground_control_enabled:
            self.publish_cmd(Twist(), immediate=True)
            self.status_pub.publish(
                "ground control authority withheld; exploration paused"
            )
            return

        if self.bimodal_planning_active or self.bimodal_control_active:
            # 跨层/飞行控制是唯一权威控制源；地面探索暂停并丢弃旧局部路径。
            self.publish_cmd(Twist(), immediate=True)
            self.status_pub.publish(
                "bimodal planning active; ground exploration paused"
                if self.bimodal_planning_active
                else "bimodal navigation active; ground exploration paused"
            )
            return

        recovery = self.recovery_cmd()
        if recovery is not None:
            self.publish_cmd(recovery)
            return

        pose = self.pose()
        if pose is None or self.scan is None or self.map_msg is None:
            self.status_pub.publish("waiting for map, scan, and tf")
            self.publish_cmd(Twist())
            return

        with self.map_lock:
            self.update_navigation(pose)

    def update_navigation(self, pose):

        self.update_coverage_progress(pose)

        if self.home_position is None:
            self.home_position = pose[:2]
            self.home_yaw = pose[2]
            self.mapping_start_time = rospy.Time.now()
            self.last_map_growth_time = rospy.Time.now()

        if self.mapping_completed:
            self.publish_cmd(Twist(), immediate=True)
            self.status_pub.publish("mapping completed")
            return

        if not self.return_home_on_complete:
            self.interior_unknown_region()
            if self.completion_ready(rospy.Time.now()):
                self.complete_mapping("mapping completed: coverage stable")
                return

        if rospy.Time.now() - self.last_contact_time < self.contact_hold:
            self.start_recovery("physical contact")
            self.publish_cmd(Twist(), immediate=True)
            return

        survey = self.survey_command(pose)
        if survey is not None:
            self.publish_cmd(survey)
            self.status_pub.publish(
                "narrow-FOV survey heading %d/%d"
                % (
                    min(
                        self.survey_heading_cursor + 1,
                        len(self.survey_heading_indices),
                    ),
                    len(self.survey_heading_indices),
                )
            )
            return

        if self.rotation_loop_detected(pose):
            self.start_recovery("rotation loop")
            self.publish_cmd(Twist())
            return

        probe_cmd = self.frontier_probe_command(pose)
        if probe_cmd is not None:
            self.publish_cmd(probe_cmd)
            self.status_pub.publish(
                "frontier deep probe %.2f %.2f" % (probe_cmd.linear.x, probe_cmd.angular.z)
            )
            return

        now = rospy.Time.now()
        if self.goal_reached(pose):
            reached_source = self.current_goal_source or "exploration"
            if reached_source == "home":
                self.complete_mapping("mapping completed: home reached")
                return
            should_probe = (
                reached_source == "frontier" or
                (reached_source == "patrol" and self.current_goal_cell is not None and
                 self.unknown_cells_near(self.current_goal_cell) >= 5)
            )
            if should_probe and self.current_goal_cell is not None:
                goal_cell = self.current_goal_cell
                self.start_frontier_probe(pose, goal_cell)
                self.publish_cmd(Twist())
                self.status_pub.publish("%s reached: starting deep probe" % reached_source)
                return
            self.remember_patrol_goal()
            self.remember_closure_goal()
            self.current_plan = []
            self.current_goal_cell = None
            self.current_goal_world = None
            self.current_goal_source = None
            self.goal_deadline = rospy.Time(0)
            self.committed_goal_unreachable_cycles = 0
            self.last_plan_time = rospy.Time(0)
            self.status_pub.publish("%s goal reached" % reached_source)

        if self.current_goal_source == "home":
            goal_timed_out = now - self.goal_started > self.home_timeout
        else:
            deadline = self.goal_deadline
            if deadline == rospy.Time(0):
                deadline = self.goal_started + self.goal_timeout
            goal_timed_out = now > deadline
        if self.current_goal_cell is not None and goal_timed_out:
            timed_out_source = self.current_goal_source or "exploration"
            self.maybe_blacklist_goal()
            self.remember_patrol_goal()
            self.remember_closure_goal()
            self.current_plan = []
            self.current_goal_cell = None
            self.current_goal_world = None
            self.current_goal_source = None
            self.goal_deadline = rospy.Time(0)
            self.committed_goal_unreachable_cycles = 0
            self.last_plan_time = rospy.Time(0)
            self.status_pub.publish(
                "%s goal reached its safety timeout: selecting a new target"
                % timed_out_source
            )

        if self.current_goal_cell is not None and self.stationary_failed(pose):
            self.maybe_blacklist_goal()
            self.start_recovery("stationary watchdog")
            self.publish_cmd(Twist())
            return

        if self.current_goal_cell is not None and self.progress_failed(pose):
            self.maybe_blacklist_goal()
            self.start_recovery("stuck")
            self.publish_cmd(Twist())
            return

        if now - self.last_plan_time > self.replan_interval:
            self.replan(pose)
            if self.mapping_completed:
                return

        target = self.select_local_target(pose)
        if target is None:
            if self.returning_home:
                self.publish_cmd(Twist())
                self.status_pub.publish("returning home: replanning")
                return
            cmd = self.open_space_command()
            self.publish_cmd(cmd)
            if self.recovery_mode is None:
                self.status_pub.publish("active slam fallback %.2f %.2f" % (cmd.linear.x, cmd.angular.z))
            return

        self.publish_target(target)
        cmd = self.drive_command(pose, target)
        self.publish_cmd(cmd)
        if self.recovery_mode is None:
            self.status_pub.publish("active slam driving %.2f %.2f" % (cmd.linear.x, cmd.angular.z))

    def publish_cmd(self, cmd, immediate=False):
        now = rospy.Time.now()
        if self.cmd_smoothing_enabled and not immediate and not now.is_zero():
            if self.last_cmd_time != rospy.Time(0):
                dt = clamp((now - self.last_cmd_time).to_sec(), 0.0, 0.25)
                if dt > 0.0:
                    smoothed = Twist()
                    max_up = self.max_linear_accel * dt
                    max_down = self.max_linear_decel * dt
                    lower = self.last_command.linear.x - max_down
                    upper = self.last_command.linear.x + max_up
                    smoothed.linear.x = clamp(cmd.linear.x, lower, upper)
                    angular_delta = self.max_angular_accel * dt
                    smoothed.angular.z = clamp(
                        cmd.angular.z,
                        self.last_command.angular.z - angular_delta,
                        self.last_command.angular.z + angular_delta,
                    )
                    cmd = smoothed
            self.last_cmd_time = now
        elif not now.is_zero():
            self.last_cmd_time = now
        self.last_command = cmd
        self.cmd_pub.publish(cmd)


if __name__ == "__main__":
    rospy.init_node("ground_frontier_explorer")
    ActiveSlamExplorer()
    rospy.spin()
