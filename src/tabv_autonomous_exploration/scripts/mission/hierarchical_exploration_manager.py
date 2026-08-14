#!/usr/bin/env python3
import json
import math
import threading

import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Int32, String
from visualization_msgs.msg import Marker, MarkerArray


def merge_registered_stair_hint(clusters, hint, merge_radius, maximum_clusters):
    """把同一楼梯的多帧视觉位置合并成稳定登记点。

    登记点只是“稍后去这里做视觉+ToF复核”的线索，不会直接生成上楼路线。
    """
    retained = [dict(item) for item in (clusters or [])]
    candidate = dict(hint)
    candidate["observations"] = max(1, int(candidate.get("observations", 1)))
    matching_index = None
    for index, item in enumerate(retained):
        if math.hypot(
            float(candidate["x"]) - float(item["x"]),
            float(candidate["y"]) - float(item["y"]),
        ) <= max(0.0, float(merge_radius)):
            matching_index = index
            break
    if matching_index is None:
        retained.append(candidate)
    else:
        previous = retained[matching_index]
        previous_count = max(1, int(previous.get("observations", 1)))
        new_count = candidate["observations"]
        total = previous_count + new_count
        merged = dict(previous)
        for name in ("x", "y", "z"):
            if name in previous and name in candidate:
                merged[name] = (
                    float(previous[name]) * previous_count
                    + float(candidate[name]) * new_count
                ) / total
        merged["confidence"] = max(
            float(previous.get("confidence", 0.0)),
            float(candidate.get("confidence", 0.0)),
        )
        merged["support_points"] = max(
            int(previous.get("support_points", 0)),
            int(candidate.get("support_points", 0)),
        )
        merged["observations"] = total
        merged["stamp"] = candidate.get("stamp", previous.get("stamp", 0.0))
        merged["label"] = candidate.get("label", previous.get("label", "stair"))
        # 角度不能直接做算术平均（例如 +179° 与 -179° 的平均不应变成 0°）。
        # 用单位向量加权融合，使长期登记点同时保留稳定的楼梯接近/上升方向。
        direction_x = 0.0
        direction_y = 0.0
        direction_weight = 0
        for item, weight in (
            (previous, previous_count),
            (candidate, new_count),
        ):
            try:
                item_x = float(item["approach_direction_x"])
                item_y = float(item["approach_direction_y"])
            except (KeyError, TypeError, ValueError):
                continue
            item_norm = math.hypot(item_x, item_y)
            if item_norm <= 1e-6:
                continue
            direction_x += weight * item_x / item_norm
            direction_y += weight * item_y / item_norm
            direction_weight += weight
        direction_norm = math.hypot(direction_x, direction_y)
        if direction_weight > 0 and direction_norm > 1e-6:
            merged["approach_direction_x"] = direction_x / direction_norm
            merged["approach_direction_y"] = direction_y / direction_norm
            merged["approach_yaw"] = math.atan2(direction_y, direction_x)
        retained[matching_index] = merged
    retained.sort(
        key=lambda item: (
            -int(item.get("observations", 1)),
            -float(item.get("confidence", 0.0)),
        )
    )
    return retained[: max(1, int(maximum_clusters))]


def ground_phase_after_aerial_failure(phase):
    """空中航线失败时回到对应楼层的地面补图阶段。"""
    return {
        "floor0_aerial": "floor0_ground",
        "floor1_aerial": "floor1_ground",
    }.get(phase)


def online_transition_ready(
    metrics,
    minimum_runtime,
    minimum_known_cells,
    minimum_stable_seconds,
    unknown_relaxation_ratio,
    unknown_relaxation_cells,
    minimum_known_area=0.0,
    minimum_survey_sites=0,
):
    """判断一楼地图是否已经足够完整，可以在线尝试寻找楼梯。

    active_slam 的正式完成条件还要求连续多轮无前沿；在家具边缘残留少量未知格时，
    这个条件可能长时间不成立。这里仍要求运行时间、已知面积和地图稳定性达标，仅对
    室内未知格阈值做有限放宽，避免因为几个桌脚或楼梯缝隙永远不触发跨层检测。
    """
    if not isinstance(metrics, dict):
        return False
    try:
        runtime = float(metrics.get("runtime_s", 0.0))
        known_cells = int(metrics.get("known_cells", 0))
        known_area = float(metrics.get("known_area_m2", 0.0))
        survey_sites = int(metrics.get("survey_sites", 0))
        stable_seconds = float(metrics.get("stable_s", 0.0))
        interior_unknown = int(metrics.get("interior_unknown", 10 ** 9))
        unknown_target = int(metrics.get("interior_unknown_target", 0))
    except (TypeError, ValueError):
        return False
    if (
        runtime < minimum_runtime
        or stable_seconds < minimum_stable_seconds
        or survey_sites < minimum_survey_sites
    ):
        return False
    if minimum_known_area > 0.0:
        if known_area < minimum_known_area:
            return False
    elif known_cells < minimum_known_cells:
        return False
    if bool(metrics.get("coverage_closed", False)):
        return True
    relaxed_unknown = max(
        unknown_target + int(unknown_relaxation_cells),
        int(round(unknown_target * float(unknown_relaxation_ratio))),
    )
    return unknown_target > 0 and interior_unknown <= relaxed_unknown


def ground_control_authorized(
    phase,
    online_transition_pending,
    planning_active,
    navigation_active,
    transition_committed=False,
):
    """只有明确处于地面建图阶段且没有跨层任务时才授权前沿控制。"""
    return (
        phase in ("floor0_ground", "floor1_ground")
        and not online_transition_pending
        and not transition_committed
        and not planning_active
        and not navigation_active
    )


def is_cross_floor_failure_status(status):
    """识别规划失败和安全返航完成消息，供状态机统一恢复地面探索。"""
    status = (status or "").strip()
    return status.startswith(
        (
            "planning failed:",
            "planning error:",
            "planning timed out",
            "stair approach stalled on ground",
            "stair transition stalled on ground",
            "stair probe rejected",
            "no further supported ascent",
            "staged ascent reached its safety stage limit",
            "cross-floor planning exceeded",
        )
    ) or "returned along the fully verified ascent route" in status


def cross_floor_route_ready_status(status):
    """识别所有能够进入执行阶段的跨层路线，包括视觉方向承诺续爬。"""
    status = (status or "").strip()
    return status.startswith(
        (
            "supported staged-ascent probe path ready:",
            "vision-directed committed ascent path ready:",
            "turn-aware committed ascent path ready:",
            "terminal staged-ascent continuation path ready:",
            "verified staged-ascent continuation path ready:",
            "observed terminal landing corridor path ready:",
            "observed free-space stair corridor path ready:",
            "detected-shaft hybrid path ready:",
        )
    )


def transition_execution_in_progress(
    navigation_active,
    planning_active,
    odom_z,
    lower_floor_z,
    airborne_height,
    transition_committed=False,
):
    """判断跨层任务是否仍在执行，而不是已经安全回到一楼。

    规划器在楼梯中段会交替进入飞行、悬停扫描和续段规划状态，因此不能只用某个
    ``planning failed`` 文本判断任务结束。只要控制器/规划线程仍活跃，或真实高度
    已明显离开一楼地面，就必须继续保留跨层控制权。
    """
    if transition_committed or navigation_active or planning_active:
        return True
    if odom_z is None:
        return False
    try:
        height = float(odom_z)
    except (TypeError, ValueError):
        return False
    return math.isfinite(height) and height > (
        float(lower_floor_z) + max(0.0, float(airborne_height))
    )


def transition_failure_action(
    phase,
    online_transition_pending,
    failed,
    candidate_waiting,
    navigation_active,
    planning_active,
    odom_z,
    lower_floor_z,
    airborne_height,
    transition_committed=False,
):
    """把跨层失败消息转换为状态机动作，避免文本回调抢走空中控制权。"""
    if not failed:
        return "ignore"
    if online_transition_pending:
        if candidate_waiting:
            return "online_confirmation_retry"
        # 在线检测一旦已经下发路线或离地，就和正式跨层阶段使用同一事务语义。
        # 临时失败文本不能先把 online_pending 清掉再恢复一楼 cmd_vel。
        if transition_committed or navigation_active or planning_active:
            return "continue_transition"
        try:
            airborne = (
                odom_z is not None
                and math.isfinite(float(odom_z))
                and float(odom_z)
                > float(lower_floor_z) + max(0.0, float(airborne_height))
            )
        except (TypeError, ValueError):
            airborne = False
        return "airborne_retry" if airborne else "online_failed"
    if phase != "transition_to_floor1":
        return "ignore"
    if candidate_waiting:
        return "confirmation_retry"
    if transition_committed or navigation_active or planning_active:
        return "continue_transition"
    try:
        airborne = (
            odom_z is not None
            and math.isfinite(float(odom_z))
            and float(odom_z)
            > float(lower_floor_z) + max(0.0, float(airborne_height))
        )
    except (TypeError, ValueError):
        airborne = False
    return "airborne_retry" if airborne else "landing_check"


def upper_floor_landing_observed(
    odom_z,
    vertical_speed,
    upper_floor_z,
    down_ranges,
    height_tolerance,
    expected_down_range,
    down_range_tolerance,
    maximum_vertical_speed,
):
    """用实际高度、垂直速度和下视 ToF 判断机器人是否已落在二楼。

    仅有 ``z≈upper_floor_z`` 可能只是悬停，单独的下视距离也可能命中楼梯踏步；
    三者同时满足才视为落地。该判断只用于修正跨层任务结束时的状态一致性，
    不参与寻找楼梯或生成路线，因此不会引入楼梯固定坐标先验。
    """
    if odom_z is None or vertical_speed is None:
        return False
    if abs(float(odom_z) - float(upper_floor_z)) > max(
        0.0, float(height_tolerance)
    ):
        return False
    if abs(float(vertical_speed)) > max(0.0, float(maximum_vertical_speed)):
        return False
    valid_ranges = sorted(
        float(value)
        for value in (down_ranges or ())
        if math.isfinite(float(value)) and float(value) > 0.0
    )
    if not valid_ranges:
        return False
    middle = len(valid_ranges) // 2
    if len(valid_ranges) % 2:
        median_range = valid_ranges[middle]
    else:
        median_range = 0.5 * (
            valid_ranges[middle - 1] + valid_ranges[middle]
        )
    return abs(median_range - float(expected_down_range)) <= max(
        0.0, float(down_range_tolerance)
    )


class DuplexExplorationManager:
    def __init__(self):
        self.lock = threading.RLock()
        self.phase = "floor0_ground"
        self.active_floor = 0
        self.floor_maps = {}
        self.floor_coverage_maps = {}
        self.transition_goal_sent = False
        self.transition_started = rospy.Time(0)
        self.transition_ready_time = rospy.Time(0)
        self.navigation_active = False
        self.planning_active = False
        self.transition_execution_committed = False
        self.ground_metrics = {}
        self.online_transition_attempt_pending = False
        self.online_transition_last_attempt = rospy.Time(0)
        self.online_transition_confirmation_retry_until = rospy.Time(0)
        self.transition_after_floor_completion = False
        self.transition_landing_check_until = rospy.Time(0)
        self.transition_landing_confirmation_count = 0
        self.transition_candidate_retry_count = 0
        self.latest_odom_z = None
        self.latest_vertical_speed = None
        self.latest_odom_received = rospy.Time(0)
        self.latest_down_ranges = ()
        self.latest_down_received = rospy.Time(0)
        self.registered_stair_hints = {}

        self.upper_z = float(rospy.get_param("~upper_floor_z", 3.0))
        self.lower_z = float(rospy.get_param("~lower_floor_z", 0.0))
        self.transition_airborne_height = max(
            0.10,
            float(rospy.get_param("~transition_airborne_height", 0.30)),
        )
        self.transition_retry = rospy.Duration(
            rospy.get_param("~transition_retry_seconds", 120.0)
        )
        self.transition_start_delay = rospy.Duration(
            rospy.get_param("~transition_start_delay", 2.0)
        )
        self.transition_candidate_retry_limit = max(
            0, int(rospy.get_param("~transition_candidate_retry_limit", 4))
        )
        self.transition_candidate_retry_delay = rospy.Duration(
            max(
                0.5,
                float(
                    rospy.get_param(
                        "~transition_candidate_retry_delay_seconds", 2.5
                    )
                ),
            )
        )
        self.online_transition_enabled = bool(
            rospy.get_param("~online_transition_enabled", True)
        )
        self.defer_stair_validation_until_aerial_complete = bool(
            rospy.get_param(
                "~defer_stair_validation_until_aerial_complete", True
            )
        )
        self.stair_hint_min_confidence = min(
            1.0,
            max(
                0.0,
                float(rospy.get_param("~stair_hint_min_confidence", 0.47)),
            ),
        )
        self.stair_hint_merge_radius = max(
            0.20, float(rospy.get_param("~stair_hint_merge_radius", 0.80))
        )
        self.stair_hint_maximum_clusters = max(
            1, int(rospy.get_param("~stair_hint_maximum_clusters", 6))
        )
        self.stair_hint_minimum_observations = max(
            1, int(rospy.get_param("~stair_hint_minimum_observations", 1))
        )
        self.online_transition_min_runtime = float(
            rospy.get_param("~online_transition_min_runtime", 75.0)
        )
        self.online_transition_min_known_cells = int(
            rospy.get_param("~online_transition_min_known_cells", 2800)
        )
        self.online_transition_min_known_area = float(
            rospy.get_param("~online_transition_min_known_area", 0.0)
        )
        self.online_transition_min_survey_sites = max(
            0, int(rospy.get_param("~online_transition_min_survey_sites", 0))
        )
        self.online_transition_min_stable_seconds = float(
            rospy.get_param("~online_transition_min_stable_seconds", 6.0)
        )
        self.online_transition_unknown_relaxation_ratio = float(
            rospy.get_param(
                "~online_transition_unknown_relaxation_ratio", 1.5
            )
        )
        self.online_transition_unknown_relaxation_cells = int(
            rospy.get_param(
                "~online_transition_unknown_relaxation_cells", 180
            )
        )
        self.online_transition_retry = rospy.Duration(
            rospy.get_param("~online_transition_retry_seconds", 25.0)
        )
        self.online_transition_confirmation_retry = rospy.Duration(
            max(
                1.0,
                float(
                    rospy.get_param(
                        "~online_transition_confirmation_retry_seconds", 2.5
                    )
                ),
            )
        )
        self.online_transition_confirmation_window = rospy.Duration(
            max(
                self.online_transition_confirmation_retry.to_sec(),
                float(
                    rospy.get_param(
                        "~online_transition_confirmation_window_seconds", 20.0
                    )
                ),
            )
        )
        self.transition_landing_confirmation_window = rospy.Duration(
            max(
                2.0,
                float(
                    rospy.get_param(
                        "~transition_landing_confirmation_window_seconds",
                        6.0,
                    )
                ),
            )
        )
        self.transition_landing_confirmation_samples = max(
            2,
            int(
                rospy.get_param(
                    "~transition_landing_confirmation_samples", 2
                )
            ),
        )
        self.transition_landing_height_tolerance = max(
            0.04,
            float(
                rospy.get_param(
                    "~transition_landing_height_tolerance", 0.15
                )
            ),
        )
        self.transition_landing_expected_down_range = max(
            0.01,
            float(
                rospy.get_param(
                    "~transition_landing_expected_down_range", 0.20
                )
            ),
        )
        self.transition_landing_down_range_tolerance = max(
            0.01,
            float(
                rospy.get_param(
                    "~transition_landing_down_range_tolerance", 0.10
                )
            ),
        )
        self.transition_landing_max_vertical_speed = max(
            0.01,
            float(
                rospy.get_param(
                    "~transition_landing_max_vertical_speed", 0.08
                )
            ),
        )
        self.transition_landing_sensor_timeout = rospy.Duration(
            max(
                0.2,
                float(
                    rospy.get_param(
                        "~transition_landing_sensor_timeout", 0.75
                    )
                ),
            )
        )

        self.goal_pub = rospy.Publisher(
            rospy.get_param(
                "~transition_goal_topic", "/bimodal/internal_transition_goal"
            ),
            PoseStamped,
            queue_size=1,
        )
        self.explorer_reset_pub = rospy.Publisher(
            "/active_slam/reset", Bool, queue_size=1
        )
        self.aerial_reset_pub = rospy.Publisher(
            "/hybrid_mapping/reset", Bool, queue_size=1
        )
        self.active_floor_pub = rospy.Publisher(
            "/hybrid_mapping/active_floor", Int32, queue_size=1, latch=True
        )
        self.active_map_pub = rospy.Publisher(
            "/self_map/projected_map", OccupancyGrid, queue_size=1, latch=True
        )
        self.active_coverage_map_pub = rospy.Publisher(
            "/self_map/coverage_map", OccupancyGrid, queue_size=1, latch=True
        )
        self.status_pub = rospy.Publisher(
            "/duplex_mapping/status", String, queue_size=1, latch=True
        )
        self.completed_pub = rospy.Publisher(
            "/duplex_mapping/completed", Bool, queue_size=1, latch=True
        )
        self.ground_control_pub = rospy.Publisher(
            rospy.get_param(
                "~ground_control_authority_topic",
                "/active_slam/control_enabled",
            ),
            Bool,
            queue_size=1,
            latch=True,
        )
        self.registered_stair_hint_pub = rospy.Publisher(
            rospy.get_param(
                "~registered_stair_hint_topic",
                "/duplex_mapping/registered_stair_hint",
            ),
            String,
            queue_size=1,
            latch=True,
        )
        self.registered_stair_marker_pub = rospy.Publisher(
            "/duplex_mapping/registered_stair_markers",
            MarkerArray,
            queue_size=1,
            latch=True,
        )

        rospy.Subscriber(
            "/self_map/projected_map_floor0",
            OccupancyGrid,
            lambda message: self.floor_map_callback(message, 0),
            queue_size=1,
        )
        rospy.Subscriber(
            "/self_map/projected_map_floor1",
            OccupancyGrid,
            lambda message: self.floor_map_callback(message, 1),
            queue_size=1,
        )
        rospy.Subscriber(
            "/self_map/coverage_map_floor0",
            OccupancyGrid,
            lambda message: self.floor_coverage_map_callback(message, 0),
            queue_size=1,
        )
        rospy.Subscriber(
            "/self_map/coverage_map_floor1",
            OccupancyGrid,
            lambda message: self.floor_coverage_map_callback(message, 1),
            queue_size=1,
        )
        rospy.Subscriber(
            "/active_slam/completed",
            Bool,
            self.ground_completed_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            "/hybrid_mapping/completed",
            Bool,
            self.aerial_completed_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            "/bimodal/navigation_succeeded",
            Bool,
            self.navigation_succeeded_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            "/bimodal/control_active",
            Bool,
            self.navigation_active_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            "/bimodal/planning_active",
            Bool,
            self.planning_active_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            "/bimodal/transition_execution_committed",
            Bool,
            self.transition_committed_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            "/active_slam/metrics",
            String,
            self.ground_metrics_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param("~raw_stair_hint_topic", "/semantic/stair_hint"),
            String,
            self.stair_hint_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            "/bimodal/status",
            String,
            self.bimodal_status_callback,
            queue_size=1,
        )
        rospy.Subscriber("/odom", Odometry, self.odom_callback, queue_size=1)
        rospy.Subscriber(
            "/tof/down", LaserScan, self.down_scan_callback, queue_size=1
        )

        self.active_floor_pub.publish(Int32(data=0))
        self.completed_pub.publish(False)
        self.publish_status("exploring the first floor")
        self.timer = rospy.Timer(rospy.Duration(1.0), self.timer_callback)

    def publish_status(self, detail):
        rospy.loginfo("Duplex phase %s: %s", self.phase, detail)
        with self.lock:
            stair_hint_count = len(
                self.registered_stair_hints.get(self.active_floor, [])
            )
        self.status_pub.publish(
            json.dumps(
                {
                    "phase": self.phase,
                    "active_floor": self.active_floor,
                    "registered_stair_candidates": stair_hint_count,
                    "detail": detail,
                },
                separators=(",", ":"),
            )
        )
        self.publish_ground_control_authority()

    def publish_ground_control_authority(self):
        with self.lock:
            enabled = ground_control_authorized(
                self.phase,
                self.online_transition_attempt_pending,
                self.planning_active,
                self.navigation_active,
                self.transition_execution_committed,
            )
        self.ground_control_pub.publish(Bool(data=enabled))

    def floor_map_callback(self, message, floor_index):
        with self.lock:
            self.floor_maps[floor_index] = message
            active = floor_index == self.active_floor
        if active:
            self.active_map_pub.publish(message)

    def floor_coverage_map_callback(self, message, floor_index):
        with self.lock:
            self.floor_coverage_maps[floor_index] = message
            active = floor_index == self.active_floor
        if active:
            self.active_coverage_map_pub.publish(message)

    def odom_callback(self, message):
        with self.lock:
            self.latest_odom_z = float(message.pose.pose.position.z)
            self.latest_vertical_speed = float(message.twist.twist.linear.z)
            self.latest_odom_received = rospy.Time.now()

    def down_scan_callback(self, message):
        with self.lock:
            self.latest_down_ranges = tuple(message.ranges)
            self.latest_down_received = rospy.Time.now()

    def current_upper_floor_landing_observed(self, now=None):
        """读取新鲜的里程计和下视 ToF，避免用启动前或断流后的旧落地证据。"""
        now = now or rospy.Time.now()
        with self.lock:
            odom_z = self.latest_odom_z
            vertical_speed = self.latest_vertical_speed
            odom_received = self.latest_odom_received
            down_ranges = self.latest_down_ranges
            down_received = self.latest_down_received
        if (
            odom_received == rospy.Time(0)
            or down_received == rospy.Time(0)
            or now - odom_received > self.transition_landing_sensor_timeout
            or now - down_received > self.transition_landing_sensor_timeout
        ):
            return False
        return upper_floor_landing_observed(
            odom_z,
            vertical_speed,
            self.upper_z,
            down_ranges,
            self.transition_landing_height_tolerance,
            self.transition_landing_expected_down_range,
            self.transition_landing_down_range_tolerance,
            self.transition_landing_max_vertical_speed,
        )

    def current_transition_odom_z(self, now=None):
        """只返回新鲜高度，防止传感器断流后用旧悬停高度永久锁住状态机。"""
        now = now or rospy.Time.now()
        with self.lock:
            odom_z = self.latest_odom_z
            odom_received = self.latest_odom_received
        if (
            odom_received == rospy.Time(0)
            or now - odom_received > self.transition_landing_sensor_timeout
        ):
            return None
        return odom_z

    def enter_floor1_ground(self, detail):
        """统一正常成功与传感器落地复核后的二楼状态切换。"""
        with self.lock:
            if self.phase != "transition_to_floor1":
                return False
            self.phase = "floor1_ground"
            self.active_floor = 1
            self.transition_after_floor_completion = False
            self.transition_landing_check_until = rospy.Time(0)
            self.transition_landing_confirmation_count = 0
            self.transition_candidate_retry_count = 0
            upper_map = self.floor_maps.get(1)
        self.active_floor_pub.publish(Int32(data=1))
        if upper_map is not None:
            self.active_map_pub.publish(upper_map)
        self.aerial_reset_pub.publish(Bool(data=True))
        self.explorer_reset_pub.publish(Bool(data=True))
        self.publish_status(detail)
        return True

    def finish_failed_transition(self):
        """落地复核超时后才回到一楼补图，避免抢占已落在二楼的机器人。"""
        with self.lock:
            if self.phase != "transition_to_floor1":
                return False
            reset_completed_ground = self.transition_after_floor_completion
            self.phase = "floor0_ground"
            self.transition_goal_sent = False
            self.transition_started = rospy.Time(0)
            self.transition_ready_time = rospy.Time(0)
            self.online_transition_last_attempt = rospy.Time.now()
            self.transition_after_floor_completion = False
            self.transition_landing_check_until = rospy.Time(0)
            self.transition_landing_confirmation_count = 0
            self.transition_candidate_retry_count = 0
        if reset_completed_ground:
            self.explorer_reset_pub.publish(Bool(data=True))
        self.publish_status(
            "cross-floor route was not completed; resuming first-floor mapping for new evidence"
        )
        return True

    def ground_completed_callback(self, message):
        if not message.data:
            return
        with self.lock:
            if self.phase == "floor0_ground":
                self.phase = "floor0_aerial"
                detail = "first-floor frontier gain saturated; starting aerial completion"
            elif self.phase == "floor1_ground":
                self.phase = "floor1_aerial"
                detail = "second-floor frontier gain saturated; starting aerial completion"
            else:
                return
        self.publish_status(detail)

    def aerial_completed_callback(self, message):
        if not message.data:
            with self.lock:
                recovery_phase = ground_phase_after_aerial_failure(self.phase)
                if recovery_phase == "floor0_ground":
                    self.phase = recovery_phase
                    detail = (
                        "first-floor aerial route unavailable; resuming ground exploration"
                    )
                elif recovery_phase == "floor1_ground":
                    self.phase = recovery_phase
                    detail = (
                        "second-floor aerial route unavailable; resuming ground exploration"
                    )
                else:
                    return
            # 空中规划失败不能永久 hold；保留已建地图，仅重置两个探索控制器继续补图。
            self.aerial_reset_pub.publish(Bool(data=True))
            self.explorer_reset_pub.publish(Bool(data=True))
            self.publish_status(detail)
            return
        with self.lock:
            if self.phase == "floor0_aerial":
                self.phase = "transition_to_floor1"
                self.transition_goal_sent = False
                self.transition_after_floor_completion = True
                self.transition_candidate_retry_count = 0
                self.transition_ready_time = (
                    rospy.Time.now() + self.transition_start_delay
                )
                detail = (
                    "first floor complete; detecting an observed stair ascent corridor"
                )
            elif self.phase == "floor1_aerial":
                self.phase = "duplex_complete"
                detail = "both floors mapped; self-built map handed to navigation"
            else:
                return
        if self.phase == "duplex_complete":
            self.completed_pub.publish(True)
        self.publish_status(detail)

    def publish_transition_goal(self, online=False):
        # 先刷新地面阶段登记的楼梯点，再请求规划。规划器仍会用实时 ToF 几何、
        # 独立视角和上下平台净空复核，不会把这个视觉点当成固定场景先验。
        registered = self.publish_registered_stair_hint(0)
        goal = PoseStamped()
        goal.header.stamp = rospy.Time.now()
        goal.header.frame_id = "map"
        goal.pose.position.x = 0.0
        goal.pose.position.y = 0.0
        goal.pose.position.z = self.upper_z
        goal.pose.orientation.w = 1.0
        self.transition_goal_sent = True
        self.transition_started = rospy.Time.now()
        if online:
            self.online_transition_attempt_pending = True
            self.online_transition_last_attempt = self.transition_started
        # 先写入 pending 状态再发布，避免本机回环通信很快时漏掉 planning/control 回调。
        self.goal_pub.publish(goal)
        if online:
            self.publish_status(
                "first-floor coverage is stable; running online stair detection"
            )
        else:
            self.publish_status(
                (
                    "aerial room sweep complete; validating the registered stair candidate"
                    if registered
                    else "aerial room sweep complete; searching for a visually confirmed stair candidate"
                )
            )

    def navigation_succeeded_callback(self, message):
        if not message.data:
            return
        self.enter_floor1_ground(
            "landed on the upper platform; exploring the second floor"
        )

    def navigation_active_callback(self, message):
        with self.lock:
            self.navigation_active = bool(message.data)
        self.publish_ground_control_authority()

    def planning_active_callback(self, message):
        with self.lock:
            self.planning_active = bool(message.data)
        self.publish_ground_control_authority()

    def transition_committed_callback(self, message):
        """跨层航点暂时为空时仍保留上楼事务，避免误恢复一楼控制。"""
        with self.lock:
            self.transition_execution_committed = bool(message.data)
        self.publish_ground_control_authority()

    def ground_metrics_callback(self, message):
        try:
            metrics = json.loads(message.data)
        except (TypeError, ValueError):
            return
        if isinstance(metrics, dict):
            with self.lock:
                self.ground_metrics = metrics

    def best_registered_stair_hint(self, floor_index=0):
        with self.lock:
            candidates = list(
                self.registered_stair_hints.get(int(floor_index), [])
            )
        for candidate in candidates:
            if int(candidate.get("observations", 1)) >= (
                self.stair_hint_minimum_observations
            ):
                return candidate
        return None

    def publish_registered_stair_hint(self, floor_index=0):
        """发布稳定登记点和 RViz 标记，供补扫结束后的跨层规划复核。"""
        candidate = self.best_registered_stair_hint(floor_index)
        markers = MarkerArray()
        clear = Marker()
        clear.header.frame_id = "odom"
        clear.header.stamp = rospy.Time.now()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        if candidate is None:
            self.registered_stair_marker_pub.publish(markers)
            return False

        payload = dict(candidate)
        payload["frame_id"] = payload.get("frame_id", "odom")
        payload["registered_floor"] = int(floor_index)
        payload["registered_observations"] = int(
            payload.get("observations", 1)
        )
        self.registered_stair_hint_pub.publish(
            json.dumps(payload, separators=(",", ":"))
        )

        sphere = Marker()
        sphere.header.frame_id = payload["frame_id"]
        sphere.header.stamp = clear.header.stamp
        sphere.ns = "registered_stair"
        sphere.id = 0
        sphere.type = Marker.SPHERE
        sphere.action = Marker.ADD
        sphere.pose.position.x = float(payload["x"])
        sphere.pose.position.y = float(payload["y"])
        sphere.pose.position.z = float(payload.get("z", 0.35)) + 0.20
        sphere.pose.orientation.w = 1.0
        sphere.scale.x = 0.42
        sphere.scale.y = 0.42
        sphere.scale.z = 0.42
        sphere.color.r = 1.0
        sphere.color.g = 0.72
        sphere.color.b = 0.05
        sphere.color.a = 0.95
        markers.markers.append(sphere)

        label = Marker()
        label.header = sphere.header
        label.ns = "registered_stair"
        label.id = 1
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x = sphere.pose.position.x
        label.pose.position.y = sphere.pose.position.y
        label.pose.position.z = sphere.pose.position.z + 0.45
        label.pose.orientation.w = 1.0
        label.scale.z = 0.28
        label.color.r = 1.0
        label.color.g = 0.85
        label.color.b = 0.15
        label.color.a = 1.0
        label.text = "stair %.0f%% x%d" % (
            100.0 * float(payload.get("confidence", 0.0)),
            int(payload.get("observations", 1)),
        )
        markers.markers.append(label)
        self.registered_stair_marker_pub.publish(markers)
        return True

    def stair_hint_callback(self, message):
        """地面/补扫阶段只登记楼梯，不在这里抢占当前探索目标。"""
        try:
            hint = json.loads(message.data)
            values = [float(hint[name]) for name in ("x", "y", "confidence")]
            if not all(math.isfinite(value) for value in values):
                return
            if values[2] < self.stair_hint_min_confidence:
                return
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return
        with self.lock:
            floor_index = self.active_floor
            current = self.registered_stair_hints.get(floor_index, [])
            self.registered_stair_hints[floor_index] = (
                merge_registered_stair_hint(
                    current,
                    hint,
                    self.stair_hint_merge_radius,
                    self.stair_hint_maximum_clusters,
                )
            )
        self.publish_registered_stair_hint(floor_index)

    def bimodal_status_callback(self, message):
        """根据规划/执行结果切换阶段，跨层失败后必须交还地面探索。"""
        status = (message.data or "").strip()
        candidate_waiting = "reason=candidate_waiting_for_confirmation" in status
        route_ready = cross_floor_route_ready_status(status)
        failed = is_cross_floor_failure_status(status)
        landing_check_started = False
        confirmation_retry_scheduled = False
        airborne_retry_scheduled = False
        candidate_retry_scheduled = False
        online_execution_committed = False
        now = rospy.Time.now()
        with self.lock:
            phase = self.phase
            online_pending = self.online_transition_attempt_pending
            transition_committed = self.transition_execution_committed
            odom_z = (
                self.latest_odom_z
                if self.latest_odom_received != rospy.Time(0)
                and now - self.latest_odom_received
                <= self.transition_landing_sensor_timeout
                else None
            )
            failure_action = transition_failure_action(
                phase,
                online_pending,
                failed,
                candidate_waiting,
                self.navigation_active,
                self.planning_active,
                odom_z,
                self.lower_z,
                self.transition_airborne_height,
                transition_committed,
            )
            if (
                route_ready
                and online_pending
                and phase in ("floor0_ground", "floor0_aerial")
            ):
                self.phase = "transition_to_floor1"
                self.online_transition_attempt_pending = False
                self.transition_after_floor_completion = False
                self.transition_landing_check_until = rospy.Time(0)
                self.transition_landing_confirmation_count = 0
            elif failure_action in (
                "online_failed",
                "online_confirmation_retry",
            ):
                self.online_transition_attempt_pending = False
                if failure_action == "online_confirmation_retry":
                    # 严格几何剖面已经通过时，稀疏 ToF 支撑点通常只在当前视角附近
                    # 保留数秒。进入短确认窗口，趁地图证据仍在完成独立视角复核；
                    # 普通“无候选”失败仍使用低频重试，避免持续抢占地面控制权。
                    self.online_transition_confirmation_retry_until = (
                        now
                        + self.online_transition_confirmation_window
                    )
            elif failure_action == "confirmation_retry":
                # 高空补扫后的正式跨层阶段也可能只差一个独立视角确认。这个状态不是
                # 轨迹失败，更不应进入“是否已落地”的终止检查；短延时后继续复核。
                self.transition_goal_sent = False
                self.transition_started = rospy.Time(0)
                self.transition_ready_time = (
                    now + self.online_transition_confirmation_retry
                )
                self.transition_landing_check_until = rospy.Time(0)
                self.transition_landing_confirmation_count = 0
                confirmation_retry_scheduled = True
            elif failure_action == "airborne_retry":
                # 极端情况下规划线程可能在悬停点返回终止文本。机器人尚未回到地面，
                # 所以不能恢复前沿控制；请求一次短延时续段规划来安全继续或原路返航。
                if online_pending:
                    self.phase = "transition_to_floor1"
                    phase = self.phase
                    self.online_transition_attempt_pending = False
                    self.transition_after_floor_completion = False
                    online_execution_committed = True
                self.transition_goal_sent = False
                self.transition_started = rospy.Time(0)
                self.transition_ready_time = (
                    now + self.online_transition_confirmation_retry
                )
                self.transition_landing_check_until = rospy.Time(0)
                self.transition_landing_confirmation_count = 0
                airborne_retry_scheduled = True
            elif failure_action == "continue_transition":
                # 分段飞行、悬停扫描和返航过程中出现的临时失败文本只属于当前续段，
                # 控制器或规划器仍持有控制权时不触发任何阶段切换。
                if online_pending:
                    self.phase = "transition_to_floor1"
                    phase = self.phase
                    self.online_transition_attempt_pending = False
                    self.transition_after_floor_completion = False
                    online_execution_committed = True
                self.transition_landing_check_until = rospy.Time(0)
                self.transition_landing_confirmation_count = 0
            elif failure_action == "landing_check":
                ground_failure = bool(
                    odom_z is not None
                    and float(odom_z)
                    <= self.lower_z + self.transition_airborne_height
                )
                if (
                    self.transition_after_floor_completion
                    and ground_failure
                    and self.transition_candidate_retry_count
                    < self.transition_candidate_retry_limit
                ):
                    # 一楼和房间 TSP 已经完成时，地面上的楼梯候选失败只说明当前
                    # 候选被视觉/几何复核否决。规划器会保留该位置黑名单，因此直接
                    # 重发同一个跨层目标即可验证下一个候选，无需回到地面建图并重跑 TSP。
                    self.transition_candidate_retry_count += 1
                    self.transition_goal_sent = False
                    self.transition_started = rospy.Time(0)
                    self.transition_ready_time = (
                        now + self.transition_candidate_retry_delay
                    )
                    self.transition_landing_check_until = rospy.Time(0)
                    self.transition_landing_confirmation_count = 0
                    candidate_retry_scheduled = True
                else:
                    # 终端轨迹可能因为二楼楼板边缘的保守碰撞检查而返回失败，但此时
                    # 机器人已经由真实接触落在二楼。先短暂保持跨层控制权，等待里程计
                    # 与下视 ToF 连续确认；只有确认超时才回一楼补图。
                    self.transition_landing_check_until = (
                        now
                        + self.transition_landing_confirmation_window
                    )
                    self.transition_landing_confirmation_count = 0
                    landing_check_started = True
            else:
                return
        if route_ready and online_pending:
            self.publish_status(
                "online stair route accepted; pausing first-floor frontier exploration"
            )
        elif landing_check_started:
            self.publish_status(
                "cross-floor planner stopped; verifying upper-floor ground contact"
            )
        elif confirmation_retry_scheduled:
            self.publish_status(
                "stair geometry needs another independent view; keeping the cross-floor goal committed"
            )
        elif airborne_retry_scheduled:
            self.publish_status(
                "cross-floor route paused while airborne; keeping control and replanning from the current stair viewpoint"
            )
        elif candidate_retry_scheduled:
            self.publish_status(
                "rejected one ground stair candidate; validating the next candidate without repeating first-floor TSP"
            )
        elif online_execution_committed:
            self.publish_status(
                "online stair execution is already committed; preserving cross-floor control through local replanning"
            )
        elif failed and phase in ("floor0_ground", "floor0_aerial"):
            self.publish_status(
                "online stair evidence is not sufficient yet; continuing first-floor mapping"
            )

    def timer_callback(self, _event):
        with self.lock:
            phase = self.phase
            sent = self.transition_goal_sent
            started = self.transition_started
            navigation_active = self.navigation_active
            planning_active = self.planning_active
            transition_committed = self.transition_execution_committed
            active_map = self.floor_maps.get(self.active_floor)
            active_coverage_map = self.floor_coverage_maps.get(self.active_floor)
            ready_time = self.transition_ready_time
            metrics = dict(self.ground_metrics)
            online_pending = self.online_transition_attempt_pending
            online_last_attempt = self.online_transition_last_attempt
            confirmation_retry_until = (
                self.online_transition_confirmation_retry_until
            )
            landing_check_until = self.transition_landing_check_until
        if active_map is not None:
            self.active_map_pub.publish(active_map)
        if active_coverage_map is not None:
            self.active_coverage_map_pub.publish(active_coverage_map)
        if phase in ("floor0_ground", "floor0_aerial", "transition_to_floor1"):
            self.publish_registered_stair_hint(0)
        # 周期重发可覆盖节点重启或短暂断连，避免旧的 True 授权残留。
        self.publish_ground_control_authority()
        if landing_check_until != rospy.Time(0):
            now = rospy.Time.now()
            observed = self.current_upper_floor_landing_observed(now)
            odom_z = self.current_transition_odom_z(now)
            transition_in_progress = transition_execution_in_progress(
                navigation_active,
                planning_active,
                odom_z,
                self.lower_z,
                self.transition_airborne_height,
                transition_committed,
            )
            with self.lock:
                if self.transition_landing_check_until != landing_check_until:
                    return
                if observed:
                    self.transition_landing_confirmation_count += 1
                else:
                    self.transition_landing_confirmation_count = 0
                landing_confirmed = (
                    self.transition_landing_confirmation_count
                    >= self.transition_landing_confirmation_samples
                )
                if transition_in_progress and not landing_confirmed:
                    # 每次只延长一个有限窗口。真正落回一楼且控制结束后，高度条件
                    # 会立即解除，随后仍能按原逻辑恢复地面探索。
                    self.transition_landing_check_until = (
                        now + self.transition_landing_confirmation_window
                    )
            if landing_confirmed:
                self.enter_floor1_ground(
                    "upper-floor landing confirmed by odometry and down-facing ToF; exploring the second floor"
                )
                return
            if transition_in_progress or now <= landing_check_until:
                return
            self.finish_failed_transition()
            return
        if (
            self.online_transition_enabled
            and not self.defer_stair_validation_until_aerial_complete
            and phase in ("floor0_ground", "floor0_aerial")
            and not navigation_active
            and not planning_active
            and not online_pending
            and online_transition_ready(
                metrics,
                self.online_transition_min_runtime,
                self.online_transition_min_known_cells,
                self.online_transition_min_stable_seconds,
                self.online_transition_unknown_relaxation_ratio,
                self.online_transition_unknown_relaxation_cells,
                self.online_transition_min_known_area,
                self.online_transition_min_survey_sites,
            )
            and (
                online_last_attempt == rospy.Time(0)
                or rospy.Time.now() - online_last_attempt
                >= (
                    self.online_transition_confirmation_retry
                    if rospy.Time.now() < confirmation_retry_until
                    else self.online_transition_retry
                )
            )
        ):
            self.publish_transition_goal(online=True)
            return
        if phase != "transition_to_floor1":
            return
        # 规划阶段尚未发布控制激活信号，必须单独等待，否则定时重试会反复打断楼梯规划。
        if navigation_active or planning_active:
            return
        if ready_time != rospy.Time(0) and rospy.Time.now() < ready_time:
            return
        if not sent or (
            started != rospy.Time(0)
            and rospy.Time.now() - started >= self.transition_retry
        ):
            self.publish_transition_goal()


def main():
    rospy.init_node("hierarchical_exploration_manager")
    DuplexExplorationManager()
    rospy.spin()


if __name__ == "__main__":
    main()
