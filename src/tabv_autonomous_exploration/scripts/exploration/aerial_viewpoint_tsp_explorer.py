#!/usr/bin/env python3

import heapq
import math
import threading

import cv2
import numpy as np
import rospy
from gazebo_msgs.msg import ContactsState
from geometry_msgs.msg import PoseStamped, Quaternion
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from sensor_msgs import point_cloud2
from sensor_msgs.msg import LaserScan
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool, Float32, Int32, String


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def quaternion_from_yaw(yaw):
    return Quaternion(z=math.sin(0.5 * yaw), w=math.cos(0.5 * yaw))


def yaw_from_quaternion(quaternion):
    return math.atan2(
        2.0 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y),
        1.0 - 2.0 * (quaternion.y * quaternion.y + quaternion.z * quaternion.z),
    )


def pending_altitude_indices(anchor_key, completed_scan_anchors, altitude_count):
    """返回该水平视点尚未完成的高度，重规划时不重复已完成扫描。"""
    return [
        altitude_index
        for altitude_index in range(altitude_count)
        if anchor_key not in completed_scan_anchors.get(altitude_index, set())
    ]


def pending_heading_indices(
    anchor_key,
    altitude_index,
    completed_scan_headings,
    heading_count,
    required_headings=None,
):
    """重规划时只补同一视点尚未观测的必要方向。

    ``required_headings`` 为空时兼容旧的全周扫描；方向性收益规划启用后，该集合
    通常只包含一到三个真正朝向未知区域的方向。
    """
    completed = completed_scan_headings.get(altitude_index, {}).get(
        anchor_key, set()
    )
    required = (
        set(range(heading_count))
        if required_headings is None
        else set(int(index) for index in required_headings)
    )
    return sorted(index for index in required if index not in completed)


def select_directional_headings(
    heading_unknown_cells,
    minimum_new_gain,
    maximum_heading_count,
    maximum_overlap_ratio,
    claimed_unknown_cells=None,
):
    """用贪心最大覆盖选择少量高收益朝向。

    输入中的每一项代表一个离散朝向预计能看到的未知栅格集合。选择时只计算尚未
    被其他任务覆盖的增量，并拒绝与已选任务重叠过高的方向。这样仍保留简单、可
    解释且适合 A76 的集合运算，不需要在机载端求解复杂 GTSP/MILP。
    """
    claimed = set(claimed_unknown_cells or ())
    selected = []
    remaining = set(range(len(heading_unknown_cells)))
    minimum_gain = max(1, int(minimum_new_gain))
    maximum_count = max(1, int(maximum_heading_count))
    maximum_overlap = min(1.0, max(0.0, float(maximum_overlap_ratio)))

    while remaining and len(selected) < maximum_count:
        best = None
        for heading_index in remaining:
            visible = set(heading_unknown_cells[heading_index])
            raw_gain = len(visible)
            new_cells = visible - claimed
            new_gain = len(new_cells)
            overlap = 1.0 - float(new_gain) / max(1, raw_gain)
            if raw_gain < minimum_gain or new_gain < minimum_gain:
                continue
            if overlap > maximum_overlap + 1e-9:
                continue
            score = new_gain, raw_gain, -heading_index
            if best is None or score > best[0]:
                best = score, heading_index, new_cells
        if best is None:
            break
        _score, heading_index, new_cells = best
        selected.append(heading_index)
        claimed.update(new_cells)
        remaining.remove(heading_index)
    return selected, claimed


def adaptive_altitude_task_required(
    directional_gain,
    strong_gain_threshold,
    obstacle_point_count,
    obstacle_height_span,
    minimum_gain,
    minimum_obstacle_points,
    minimum_obstacle_height_span,
):
    """判断某个方向是否值得增加第二扫描高度。

    大量未知区域可以直接触发高处观察；中等收益则必须同时看到足够多、且具有
    明显高度跨度的遮挡结构，避免普通空房间机械升降。
    """
    gain = max(0, int(directional_gain))
    if gain < max(1, int(minimum_gain)):
        return False
    if gain >= max(int(minimum_gain), int(strong_gain_threshold)):
        return True
    return bool(
        int(obstacle_point_count) >= max(1, int(minimum_obstacle_points))
        and float(obstacle_height_span)
        >= max(0.0, float(minimum_obstacle_height_span))
    )


def committed_anchor_allows_candidate(committed_anchor_key, candidate_anchor_key):
    """目标承诺期间只允许跳转到同一逻辑观察点的后续航点。"""
    return committed_anchor_key is None or candidate_anchor_key == committed_anchor_key


def physical_area_cell_count(area_square_metres, resolution):
    """把物理面积门槛换算成当前地图栅格数。"""
    cell_area = max(1e-9, float(resolution) ** 2)
    return max(1, int(math.ceil(max(0.0, float(area_square_metres)) / cell_area)))


def missing_scan_anchor_tasks(
    required_scan_anchor_positions,
    completed_scan_anchors,
    altitude_count,
    maximum_anchor_count,
):
    """合并各高度缺失任务，同一水平视点最多进入补扫路线一次。"""
    tasks_by_anchor = {}
    for altitude_index in range(altitude_count):
        completed = completed_scan_anchors.get(altitude_index, set())
        for anchor_key, position in required_scan_anchor_positions.get(
            altitude_index, {}
        ).items():
            if anchor_key in completed:
                continue
            if anchor_key not in tasks_by_anchor:
                tasks_by_anchor[anchor_key] = {
                    "anchor_key": anchor_key,
                    "position": position,
                    "altitude_indices": [],
                }
            tasks_by_anchor[anchor_key]["altitude_indices"].append(altitude_index)
    return list(tasks_by_anchor.values())[:maximum_anchor_count]


def aerial_return_should_wait(
    coverage_complete,
    coverage_ready,
    retry_count,
    retry_limit,
):
    """判断航线暂时不可用时是否应先悬停重规划，而不是立即降落。

    高空补扫刚起飞时，地图会因为新视角快速增加体素；如果每次安全栅格变化都
    直接触发返航，就会出现“起飞后马上落下”。只有尚未完成最低覆盖要求且仍有
    有限重试预算时才等待，覆盖已完成或预算耗尽后仍按原安全返航逻辑处理。
    """
    return (
        not bool(coverage_complete)
        and not bool(coverage_ready)
        and int(retry_count) < max(0, int(retry_limit))
    )


def required_distinct_tsp_anchors(configured_minimum, coverage_pass):
    """首轮要求多房间 TSP，后续局部补扫允许只剩一个未完成观察点。

    首轮少于三个锚点时起飞价值很低，应回地面补图；但第一轮已经完成大部分房间
    后，局部补扫常常只剩一两个锚点。如果继续套用首轮门槛，会在真正补完之前把
    航线判失败，造成“补扫后又回地面重新探索”的循环。
    """
    return max(1, int(configured_minimum)) if int(coverage_pass) <= 0 else 1


class AerialMappingManager:
    def __init__(self):
        self.map_topic = rospy.get_param("~map_topic", "/refined_map")
        self.odom_topic = rospy.get_param("~odom_topic", "/odom")
        self.ground_completion_topic = rospy.get_param(
            "~ground_completion_topic", "/active_slam/completed"
        )
        self.obstacle_cloud_topic = rospy.get_param(
            "~obstacle_cloud_topic", "/layered_map/confirmed_points"
        )
        self.flight_altitudes_relative = sorted(
            float(value) for value in rospy.get_param(
                "~flight_altitudes", [0.78, 1.48]
            )
        )
        self.ground_heights = [
            float(value) for value in rospy.get_param("~ground_heights", [0.0])
        ]
        self.current_floor = 0
        self.flight_altitudes = []
        self.update_floor_altitudes()
        self.free_threshold = int(rospy.get_param("~free_threshold", 35))
        self.obstacle_clearance = float(
            rospy.get_param("~obstacle_clearance", 0.32)
        )
        self.row_spacing = float(rospy.get_param("~row_spacing", 0.72))
        self.anchor_spacing = float(rospy.get_param("~anchor_spacing", 0.85))
        self.path_spacing = float(rospy.get_param("~path_spacing", 0.42))
        self.scan_anchor_stride = max(
            1, int(rospy.get_param("~scan_anchor_stride", 3))
        )
        # 有限视场 ToF 需要多个离散朝向；每个逻辑视点分别记录已完成方向。
        self.scan_headings = max(1, int(rospy.get_param("~scan_headings", 1)))
        self.directional_gain_enabled = bool(
            rospy.get_param("~directional_gain_enabled", True)
        )
        self.directional_horizontal_fov = min(
            2.0 * math.pi,
            max(
                0.20,
                float(
                    rospy.get_param(
                        "~directional_horizontal_fov", math.radians(60.0)
                    )
                ),
            ),
        )
        self.directional_gain_range = max(
            0.80, float(rospy.get_param("~directional_gain_range", 4.50))
        )
        self.directional_gain_ray_count = max(
            5, int(rospy.get_param("~directional_gain_ray_count", 31))
        )
        self.directional_maximum_candidates = max(
            32, int(rospy.get_param("~directional_maximum_candidates", 320))
        )
        self.directional_occupied_threshold = max(
            self.free_threshold + 1,
            int(rospy.get_param("~directional_occupied_threshold", 65)),
        )
        self.directional_minimum_new_area = max(
            0.01,
            float(rospy.get_param("~directional_minimum_new_area", 0.18)),
        )
        self.directional_maximum_headings_per_anchor = min(
            self.scan_headings,
            max(
                1,
                int(
                    rospy.get_param(
                        "~directional_maximum_headings_per_anchor", 3
                    )
                ),
            ),
        )
        self.directional_maximum_overlap_ratio = min(
            0.95,
            max(
                0.0,
                float(
                    rospy.get_param(
                        "~directional_maximum_overlap_ratio", 0.70
                    )
                ),
            ),
        )
        self.directional_minimum_route_area = max(
            self.directional_minimum_new_area,
            float(rospy.get_param("~directional_minimum_route_area", 1.20)),
        )
        self.adaptive_altitude_enabled = bool(
            rospy.get_param("~adaptive_altitude_enabled", True)
        )
        self.adaptive_altitude_minimum_gain_area = max(
            0.01,
            float(
                rospy.get_param("~adaptive_altitude_minimum_gain_area", 0.30)
            ),
        )
        self.adaptive_altitude_strong_gain_area = max(
            self.adaptive_altitude_minimum_gain_area,
            float(
                rospy.get_param("~adaptive_altitude_strong_gain_area", 1.80)
            ),
        )
        self.adaptive_altitude_obstacle_radius = max(
            0.50,
            float(rospy.get_param("~adaptive_altitude_obstacle_radius", 2.50)),
        )
        self.adaptive_altitude_minimum_obstacle_points = max(
            1,
            int(
                rospy.get_param(
                    "~adaptive_altitude_minimum_obstacle_points", 8
                )
            ),
        )
        self.adaptive_altitude_minimum_obstacle_height_span = max(
            0.05,
            float(
                rospy.get_param(
                    "~adaptive_altitude_minimum_obstacle_height_span", 0.30
                )
            ),
        )
        self.maximum_coverage_anchors = max(
            3, int(rospy.get_param("~maximum_coverage_anchors", 10))
        )
        self.viewpoint_candidate_spacing = max(
            0.30, float(rospy.get_param("~viewpoint_candidate_spacing", 0.65))
        )
        self.viewpoint_coverage_radius = max(
            0.80, float(rospy.get_param("~viewpoint_coverage_radius", 2.30))
        )
        self.viewpoint_coverage_efficiency = min(
            1.0,
            max(
                0.20,
                float(rospy.get_param("~viewpoint_coverage_efficiency", 0.58)),
            ),
        )
        self.viewpoint_min_separation = max(
            0.40, float(rospy.get_param("~viewpoint_min_separation", 1.30))
        )
        self.viewpoint_coverage_target = min(
            0.99,
            max(0.70, float(rospy.get_param("~viewpoint_coverage_target", 0.92))),
        )
        self.room_separation_clearance = max(
            0.20, float(rospy.get_param("~room_separation_clearance", 0.40))
        )
        self.minimum_room_core_area = max(
            0.05, float(rospy.get_param("~minimum_room_core_area", 0.20))
        )
        self.tsp_exact_limit = max(
            3, int(rospy.get_param("~tsp_exact_limit", 10))
        )
        self.start_delay = rospy.Duration(rospy.get_param("~start_delay", 2.5))
        self.dwell_time = rospy.Duration(rospy.get_param("~dwell_time", 0.28))
        self.scan_rotation_timeout = rospy.Duration(
            rospy.get_param("~scan_rotation_timeout", 3.0)
        )
        self.position_tolerance = float(
            rospy.get_param("~position_tolerance", 0.13)
        )
        self.altitude_tolerance = float(
            rospy.get_param("~altitude_tolerance", 0.07)
        )
        self.yaw_tolerance = float(rospy.get_param("~yaw_tolerance", 0.16))
        self.waypoint_timeout = rospy.Duration(
            rospy.get_param("~waypoint_timeout", 18.0)
        )
        self.waypoint_progress_distance = max(
            0.01, float(rospy.get_param("~waypoint_progress_distance", 0.04))
        )
        self.waypoint_progress_yaw = max(
            0.02, float(rospy.get_param("~waypoint_progress_yaw", 0.08))
        )
        self.minimum_ceiling_clearance = float(
            rospy.get_param("~minimum_ceiling_clearance", 0.34)
        )
        self.clearance_risk_weight = max(
            0.0, float(rospy.get_param("~clearance_risk_weight", 2.2))
        )
        self.flight_obstacle_clearance = max(
            0.20, float(rospy.get_param("~flight_obstacle_clearance", 0.34))
        )
        self.flight_vertical_margin = max(
            0.08, float(rospy.get_param("~flight_vertical_margin", 0.18))
        )
        self.landing_column_clearance = max(
            0.18,
            float(
                rospy.get_param(
                    "~landing_column_clearance", self.flight_obstacle_clearance
                )
            ),
        )
        self.landing_surface_tolerance = max(
            0.10,
            float(rospy.get_param("~landing_surface_tolerance", 0.18)),
        )
        self.local_landing_search_radius = max(
            0.5,
            float(rospy.get_param("~local_landing_search_radius", 2.5)),
        )
        self.information_gain_voxels = max(
            1, int(rospy.get_param("~information_gain_voxels", 45))
        )
        self.low_gain_scan_limit = max(
            2, int(rospy.get_param("~low_gain_scan_limit", 5))
        )
        self.minimum_scan_waypoints = max(
            2, int(rospy.get_param("~minimum_scan_waypoints", 8))
        )
        self.minimum_scan_anchors_per_altitude = max(
            1,
            int(rospy.get_param("~minimum_scan_anchors_per_altitude", 4)),
        )
        configured_anchor_targets = rospy.get_param(
            "~minimum_scan_anchors_by_altitude", []
        )
        self.minimum_scan_anchors_by_altitude = [
            max(1, int(value)) for value in configured_anchor_targets
        ]
        self.minimum_ready_scan_waypoints = max(
            2, int(rospy.get_param("~minimum_ready_scan_waypoints", 6))
        )
        self.minimum_ready_anchors_per_altitude = max(
            1,
            int(rospy.get_param("~minimum_ready_anchors_per_altitude", 2)),
        )
        configured_ready_targets = rospy.get_param(
            "~minimum_ready_anchors_by_altitude", []
        )
        self.minimum_ready_anchors_by_altitude = [
            max(1, int(value)) for value in configured_ready_targets
        ]
        self.maximum_segment_replans = max(
            0, int(rospy.get_param("~maximum_segment_replans", 2))
        )
        self.maximum_total_replans = max(
            self.maximum_segment_replans,
            int(rospy.get_param("~maximum_total_replans", 12)),
        )
        self.maximum_route_rebuilds = max(
            0, int(rospy.get_param("~maximum_route_rebuilds", 4))
        )
        self.route_rebuild_retry_limit = max(
            0, int(rospy.get_param("~route_rebuild_retry_limit", 3))
        )
        self.route_rebuild_retry_delay = rospy.Duration(
            max(0.2, float(rospy.get_param("~route_rebuild_retry_delay", 1.2)))
        )
        self.minimum_tsp_scan_anchors = max(
            1, int(rospy.get_param("~minimum_tsp_scan_anchors", 3))
        )
        self.blocked_waypoint_lookahead = max(
            1, int(rospy.get_param("~blocked_waypoint_lookahead", 12))
        )
        self.landing_xy_tolerance = max(
            self.position_tolerance,
            float(rospy.get_param("~landing_xy_tolerance", 0.20)),
        )
        self.maximum_coverage_passes = max(
            1, int(rospy.get_param("~maximum_coverage_passes", 2))
        )
        self.maximum_local_rescan_anchors = max(
            1, int(rospy.get_param("~maximum_local_rescan_anchors", 3))
        )
        self.task_commitment_blocked_limit = max(
            1, int(rospy.get_param("~task_commitment_blocked_limit", 3))
        )
        self.mapping_flight_speed = max(
            0.1, float(rospy.get_param("~mapping_flight_speed", 1.20))
        )
        self.maximum_contact_recoveries = max(
            1, int(rospy.get_param("~maximum_contact_recoveries", 2))
        )

        self.lock = threading.RLock()
        self.map_message = None
        self.odom = None
        self.ceiling_scan = None
        self.ground_completed = False
        self.ground_completion_time = rospy.Time(0)
        self.started = False
        self.completed = False
        self.aborted = False
        self.emergency_returning = False
        self.information_returning = False
        self.completion_status = "hybrid ground-air mapping completed"
        self.waypoints = []
        self.waypoint_index = 0
        self.waypoint_started = rospy.Time(0)
        self.waypoint_progress_signature = None
        self.waypoint_last_progress = rospy.Time(0)
        self.waypoint_best_position_error = float("inf")
        self.waypoint_best_yaw_error = float("inf")
        self.reached_since = None
        self.home = None
        self.clearance_field = None
        self.confirmed_voxel_count = 0
        self.clearance_columns = {}
        self.last_gain_voxel_count = 0
        self.last_information_gain = 0
        self.low_gain_scans = 0
        self.completed_scan_waypoints = 0
        self.reached_maximum_altitude = False
        self.required_scan_anchors = {}
        self.required_scan_anchor_keys = {}
        self.required_scan_anchor_positions = {}
        self.required_scan_headings = {}
        self.completed_scan_anchors = {}
        self.completed_scan_headings = {}
        self.predicted_scan_gains = {}
        self.committed_anchor_key = None
        self.committed_anchor_failures = 0
        self.skipped_scan_waypoints = 0
        self.replanned_segments = 0
        self.route_rebuilds = 0
        self.route_rebuild_failures = 0
        self.route_rebuild_waiting = False
        self.route_rebuild_wait_until = rospy.Time(0)
        self.route_rebuild_reason = ""
        self.coverage_pass = 0
        self.contact_recoveries = 0
        self.last_selected_viewpoints_by_altitude = {}
        self.last_tsp_route_cost_by_altitude = {}
        self.last_tsp_route_cost = 0.0
        self.last_room_count = 0
        self.last_viewpoint_coverage = 0.0
        self.last_route_repeated_edges = 0
        self.last_route_failure_reason = ""

        self.setpoint_pub = rospy.Publisher(
            "/bimodal/setpoint", PoseStamped, queue_size=1, latch=True
        )
        self.active_pub = rospy.Publisher(
            "/bimodal/control_active", Bool, queue_size=1, latch=True
        )
        self.mode_pub = rospy.Publisher(
            "/bimodal/mode_command", String, queue_size=1, latch=True
        )
        self.status_pub = rospy.Publisher(
            "/hybrid_mapping/status", String, queue_size=1, latch=True
        )
        self.completed_pub = rospy.Publisher(
            "/hybrid_mapping/completed", Bool, queue_size=1, latch=True
        )
        self.path_pub = rospy.Publisher(
            "/hybrid_mapping/aerial_path", Path, queue_size=1, latch=True
        )
        self.speed_limit_pub = rospy.Publisher(
            "/bimodal/speed_limit", Float32, queue_size=1, latch=True
        )

        rospy.Subscriber(
            self.map_topic, OccupancyGrid, self.map_callback, queue_size=1
        )
        rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback, queue_size=1)
        rospy.Subscriber(
            self.ground_completion_topic,
            Bool,
            self.ground_completion_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param("~active_floor_topic", "/hybrid_mapping/active_floor"),
            Int32,
            self.active_floor_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param("~reset_topic", "/hybrid_mapping/reset"),
            Bool,
            self.reset_callback,
            queue_size=1,
        )
        rospy.Subscriber("/tof/up", LaserScan, self.ceiling_callback, queue_size=1)
        rospy.Subscriber("/bumper", ContactsState, self.contact_callback, queue_size=1)
        rospy.Subscriber(
            self.obstacle_cloud_topic,
            PointCloud2,
            self.layered_cloud_callback,
            queue_size=1,
        )
        self.completed_pub.publish(False)
        self.active_pub.publish(False)
        self.speed_limit_pub.publish(Float32(data=0.0))
        self.status_pub.publish("waiting for ground exploration")
        self.timer = rospy.Timer(rospy.Duration(0.1), self.update)

    def update_floor_altitudes(self):
        floor_index = min(max(0, self.current_floor), len(self.ground_heights) - 1)
        floor_height = self.ground_heights[floor_index]
        self.flight_altitudes = [
            floor_height + relative_height
            for relative_height in self.flight_altitudes_relative
        ]

    def active_floor_callback(self, message):
        with self.lock:
            self.current_floor = min(
                max(0, int(message.data)), len(self.ground_heights) - 1
            )
            self.update_floor_altitudes()

    def reset_callback(self, message):
        if not message.data:
            return
        with self.lock:
            self.ground_completed = False
            self.ground_completion_time = rospy.Time(0)
            self.started = False
            self.completed = False
            self.aborted = False
            self.emergency_returning = False
            self.information_returning = False
            self.completion_status = "hybrid ground-air mapping completed"
            self.waypoints = []
            self.waypoint_index = 0
            self.waypoint_started = rospy.Time(0)
            self.waypoint_progress_signature = None
            self.waypoint_last_progress = rospy.Time(0)
            self.waypoint_best_position_error = float("inf")
            self.waypoint_best_yaw_error = float("inf")
            self.reached_since = None
            self.home = None
            self.last_gain_voxel_count = self.confirmed_voxel_count
            self.last_information_gain = 0
            self.low_gain_scans = 0
            self.completed_scan_waypoints = 0
            self.reached_maximum_altitude = False
            self.required_scan_anchors = {}
            self.required_scan_anchor_keys = {}
            self.required_scan_anchor_positions = {}
            self.required_scan_headings = {}
            self.completed_scan_anchors = {}
            self.completed_scan_headings = {}
            self.predicted_scan_gains = {}
            self.committed_anchor_key = None
            self.committed_anchor_failures = 0
            self.skipped_scan_waypoints = 0
            self.replanned_segments = 0
            self.route_rebuilds = 0
            self.route_rebuild_failures = 0
            self.route_rebuild_waiting = False
            self.route_rebuild_wait_until = rospy.Time(0)
            self.route_rebuild_reason = ""
            self.coverage_pass = 0
            self.contact_recoveries = 0
            self.last_selected_viewpoints_by_altitude = {}
            self.last_tsp_route_cost_by_altitude = {}
            self.last_tsp_route_cost = 0.0
            self.last_room_count = 0
            self.last_viewpoint_coverage = 0.0
            self.last_route_repeated_edges = 0
            self.last_route_failure_reason = ""
            self.update_floor_altitudes()
        self.mode_pub.publish("mapping")
        self.active_pub.publish(False)
        self.speed_limit_pub.publish(Float32(data=0.0))
        self.completed_pub.publish(False)
        self.status_pub.publish(
            "waiting for floor %d ground exploration" % (self.current_floor + 1)
        )

    def map_callback(self, message):
        with self.lock:
            self.map_message = message

    def odom_callback(self, message):
        with self.lock:
            self.odom = message

    def ceiling_callback(self, message):
        with self.lock:
            self.ceiling_scan = message

    def layered_cloud_callback(self, message):
        columns = {}
        count = 0
        cell_size = self.flight_obstacle_clearance
        for point in point_cloud2.read_points(
            message, field_names=("x", "y", "z"), skip_nans=True
        ):
            key = (
                int(math.floor(point[0] / cell_size)),
                int(math.floor(point[1] / cell_size)),
            )
            columns.setdefault(key, []).append(
                (float(point[0]), float(point[1]), float(point[2]))
            )
            count += 1
        with self.lock:
            self.clearance_columns = columns
            self.confirmed_voxel_count = count

    def ground_completion_callback(self, message):
        if not message.data:
            return
        with self.lock:
            if not self.ground_completed:
                self.ground_completed = True
                self.ground_completion_time = rospy.Time.now()
                self.status_pub.publish("ground map complete; preparing aerial coverage")

    def contact_callback(self, message):
        if (
            not self.started
            or self.completed
            or self.emergency_returning
            or self.aborted
        ):
            return
        for state in message.states:
            names = (state.collision1_name + " " + state.collision2_name).lower()
            position = self.odom.pose.pose.position if self.odom is not None else None
            support_contact = any(
                label in names
                for label in ("floor", "ground_plane", "slab", "landing")
            )
            floor_height = self.ground_heights[self.current_floor]
            if (
                support_contact
                and position is not None
                and abs(position.z - floor_height) <= 0.16
            ):
                continue
            self.aborted = True
            self.contact_recoveries += 1
            location = (
                " at %.2f,%.2f,%.2f" % (position.x, position.y, position.z)
                if position is not None
                else ""
            )
            self.status_pub.publish(
                "aerial contact%s with %s; returning to land"
                % (location, names[:120])
            )
            rospy.logwarn("Aerial mapping contact%s with %s", location, names[:240])
            return

    @staticmethod
    def map_yaw(map_message):
        return yaw_from_quaternion(map_message.info.origin.orientation)

    def world_to_cell(self, x, y, map_message):
        origin = map_message.info.origin.position
        yaw = self.map_yaw(map_message)
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        delta_x = x - origin.x
        delta_y = y - origin.y
        local_x = cosine * delta_x + sine * delta_y
        local_y = -sine * delta_x + cosine * delta_y
        resolution = map_message.info.resolution
        return int(math.floor(local_x / resolution)), int(math.floor(local_y / resolution))

    def cell_to_world(self, cell, map_message):
        cell_x, cell_y = cell
        resolution = map_message.info.resolution
        local_x = (cell_x + 0.5) * resolution
        local_y = (cell_y + 0.5) * resolution
        origin = map_message.info.origin.position
        yaw = self.map_yaw(map_message)
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        return (
            origin.x + cosine * local_x - sine * local_y,
            origin.y + sine * local_x + cosine * local_y,
        )

    def build_safe_mask(self, map_message, start_cell, altitude=None):
        values = np.asarray(map_message.data, dtype=np.int16).reshape(
            map_message.info.height, map_message.info.width
        )
        known_free = ((values >= 0) & (values <= self.free_threshold)).astype(np.uint8)
        distance = cv2.distanceTransform(known_free, cv2.DIST_L2, 5)
        self.clearance_field = distance
        clearance_cells = self.obstacle_clearance / map_message.info.resolution
        safe = (known_free != 0) & (distance >= clearance_cells)
        if altitude is not None:
            with self.lock:
                columns = self.clearance_columns
            cells_y, cells_x = np.where(safe)
            for cell_x, cell_y in zip(cells_x, cells_y):
                world_x, world_y = self.cell_to_world(
                    (int(cell_x), int(cell_y)), map_message
                )
                if not self.point_has_3d_clearance(
                    world_x, world_y, altitude, columns
                ):
                    safe[cell_y, cell_x] = False
        nearest = self.nearest_safe(start_cell, safe)
        if nearest is None:
            return safe, None
        component_count, labels = cv2.connectedComponents(
            safe.astype(np.uint8), connectivity=8
        )
        del component_count
        component = labels[nearest[1], nearest[0]]
        if component <= 0:
            return safe, None
        safe &= labels == component
        return safe, nearest

    @staticmethod
    def nearest_safe(start, safe):
        width = safe.shape[1]
        height = safe.shape[0]
        start_x = min(width - 1, max(0, start[0]))
        start_y = min(height - 1, max(0, start[1]))
        if safe[start_y, start_x]:
            return start_x, start_y
        queue = [(start_x, start_y)]
        visited = {(start_x, start_y)}
        for cell_x, cell_y in queue:
            for offset_x, offset_y in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                next_cell = cell_x + offset_x, cell_y + offset_y
                if next_cell in visited:
                    continue
                if not (0 <= next_cell[0] < width and 0 <= next_cell[1] < height):
                    continue
                if safe[next_cell[1], next_cell[0]]:
                    return next_cell
                visited.add(next_cell)
                queue.append(next_cell)
        return None

    def nearest_vertical_staging(
        self, reference, common_safe, map_message, start_altitude, goal_altitude
    ):
        cells_y, cells_x = np.where(common_safe)
        if not len(cells_x):
            return None
        candidates = sorted(
            zip(cells_x.tolist(), cells_y.tolist()),
            key=lambda cell: math.hypot(
                cell[0] - reference[0], cell[1] - reference[1]
            ),
        )
        with self.lock:
            columns = self.clearance_columns
        steps = max(
            1,
            int(
                math.ceil(
                    abs(goal_altitude - start_altitude)
                    / max(0.06, self.flight_vertical_margin)
                )
            ),
        )
        for cell in candidates:
            point_x, point_y = self.cell_to_world(cell, map_message)
            if all(
                self.point_has_3d_clearance(
                    point_x,
                    point_y,
                    start_altitude
                    + float(step) / steps * (goal_altitude - start_altitude),
                    columns,
                )
                for step in range(steps + 1)
            ):
                return cell
        return None

    def nearest_takeoff_staging(
        self, reference, safe, map_message, floor_z, takeoff_z
    ):
        cells_y, cells_x = np.where(safe)
        candidates = sorted(
            zip(cells_x.tolist(), cells_y.tolist()),
            key=lambda cell: math.hypot(
                cell[0] - reference[0], cell[1] - reference[1]
            ),
        )
        with self.lock:
            columns = self.clearance_columns
        for cell in candidates:
            point_x, point_y = self.cell_to_world(cell, map_message)
            if self.landing_column_has_clearance(
                point_x, point_y, takeoff_z, floor_z, columns
            ):
                return cell
        return None

    @staticmethod
    def neighbors(cell, safe):
        cell_x, cell_y = cell
        height, width = safe.shape
        for offset_x, offset_y, cost in (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0)),
            (-1, 1, math.sqrt(2.0)), (-1, -1, math.sqrt(2.0)),
        ):
            next_x = cell_x + offset_x
            next_y = cell_y + offset_y
            if not (0 <= next_x < width and 0 <= next_y < height):
                continue
            if not safe[next_y, next_x]:
                continue
            if offset_x and offset_y:
                if not safe[cell_y, next_x] or not safe[next_y, cell_x]:
                    continue
            yield (next_x, next_y), cost

    def astar(self, start, goal, safe):
        if start == goal:
            return [start]
        queue = [(0.0, 0.0, start)]
        costs = {start: 0.0}
        parents = {}
        while queue:
            _, current_cost, cell = heapq.heappop(queue)
            if current_cost > costs.get(cell, float("inf")) + 1e-9:
                continue
            if cell == goal:
                path = [cell]
                while path[-1] != start:
                    path.append(parents[path[-1]])
                path.reverse()
                return path
            for next_cell, edge_cost in self.neighbors(cell, safe):
                clearance = 1.0
                if self.clearance_field is not None:
                    clearance = max(
                        1.0, float(self.clearance_field[next_cell[1], next_cell[0]])
                    )
                risk_multiplier = 1.0 + self.clearance_risk_weight / clearance
                next_cost = current_cost + edge_cost * risk_multiplier
                if next_cost >= costs.get(next_cell, float("inf")):
                    continue
                costs[next_cell] = next_cost
                parents[next_cell] = cell
                heuristic = math.hypot(goal[0] - next_cell[0], goal[1] - next_cell[1])
                heapq.heappush(queue, (next_cost + heuristic, next_cost, next_cell))
        return []

    @staticmethod
    def line_is_safe(start, end, safe):
        delta_x = end[0] - start[0]
        delta_y = end[1] - start[1]
        steps = max(abs(delta_x), abs(delta_y), 1)
        for step in range(1, steps + 1):
            ratio = float(step) / steps
            cell_x = int(round(start[0] + ratio * delta_x))
            cell_y = int(round(start[1] + ratio * delta_y))
            if not safe[cell_y, cell_x]:
                return False
        return True

    def compress_path(self, path, safe):
        if len(path) <= 2:
            return path
        compressed = [path[0]]
        anchor = 0
        while anchor < len(path) - 1:
            candidate = len(path) - 1
            while candidate > anchor + 1:
                if self.line_is_safe(path[anchor], path[candidate], safe):
                    break
                candidate -= 1
            compressed.append(path[candidate])
            anchor = candidate
        return compressed

    def viewpoint_coverage_mask(self, safe, start_cell, radius_cells):
        """用旋转扫描的视线范围估算覆盖区域，墙后栅格不能被隔墙计入。"""
        covered = np.zeros_like(safe, dtype=np.bool_)
        radius = int(math.ceil(radius_cells))
        start_x, start_y = start_cell
        minimum_x = max(0, start_x - radius)
        maximum_x = min(safe.shape[1] - 1, start_x + radius)
        minimum_y = max(0, start_y - radius)
        maximum_y = min(safe.shape[0] - 1, start_y + radius)
        for cell_y in range(minimum_y, maximum_y + 1):
            for cell_x in range(minimum_x, maximum_x + 1):
                if not safe[cell_y, cell_x]:
                    continue
                if math.hypot(cell_x - start_x, cell_y - start_y) > radius_cells:
                    continue
                if self.line_is_safe(start_cell, (cell_x, cell_y), safe):
                    covered[cell_y, cell_x] = True
        return covered

    @staticmethod
    def occupancy_values(map_message):
        return np.asarray(map_message.data, dtype=np.int16).reshape(
            map_message.info.height, map_message.info.width
        )

    def directional_unknown_mask(self, map_message, start_cell, world_yaw):
        """估算一个 60° 朝向能首次看到的二维未知区域。

        这里只承担低算力的任务收益排序，不替代真实三维碰撞检查。射线遇到已经
        确认的占据栅格即停止；未知栅格计入潜在收益，因为到达视点后 ToF 才能
        判断它究竟是自由空间还是实体表面。
        """
        values = self.occupancy_values(map_message)
        visible = np.zeros_like(values, dtype=np.bool_)
        resolution = max(1e-6, float(map_message.info.resolution))
        range_cells = self.directional_gain_range / resolution
        grid_yaw = wrap_angle(float(world_yaw) - self.map_yaw(map_message))
        half_fov = 0.5 * self.directional_horizontal_fov
        ray_count = max(2, self.directional_gain_ray_count)
        radial_steps = max(1, int(math.ceil(2.0 * range_cells)))
        for ray_index in range(ray_count):
            ratio = float(ray_index) / max(1, ray_count - 1)
            ray_yaw = grid_yaw - half_fov + ratio * 2.0 * half_fov
            cosine = math.cos(ray_yaw)
            sine = math.sin(ray_yaw)
            for radial_step in range(1, radial_steps + 1):
                distance = 0.5 * radial_step
                cell_x = int(round(start_cell[0] + cosine * distance))
                cell_y = int(round(start_cell[1] + sine * distance))
                if not (
                    0 <= cell_x < values.shape[1]
                    and 0 <= cell_y < values.shape[0]
                ):
                    break
                value = int(values[cell_y, cell_x])
                if value >= self.directional_occupied_threshold:
                    break
                if value < 0:
                    visible[cell_y, cell_x] = True
        return visible

    def directional_heading_masks(self, map_message, anchor):
        masks = []
        for heading_index in range(self.scan_headings):
            world_yaw = heading_index * 2.0 * math.pi / self.scan_headings
            mask = self.directional_unknown_mask(
                map_message, anchor, world_yaw
            )
            masks.append(
                set(zip(*np.where(mask)))
            )
        return masks

    def directional_obstacle_profile(
        self, point_x, point_y, world_yaw, floor_height, maximum_height
    ):
        """统计某个朝向内会遮挡低高度视线的三维结构。"""
        half_fov = 0.5 * self.directional_horizontal_fov
        minimum_z = floor_height + 0.15
        maximum_overfly_height = maximum_height - self.flight_vertical_margin
        with self.lock:
            columns = list(self.clearance_columns.values())
        obstacle_heights = []
        for column_points in columns:
            if not column_points:
                continue
            obstacle_x = sum(point[0] for point in column_points) / len(
                column_points
            )
            obstacle_y = sum(point[1] for point in column_points) / len(
                column_points
            )
            delta_x = obstacle_x - point_x
            delta_y = obstacle_y - point_y
            distance = math.hypot(delta_x, delta_y)
            if distance > self.adaptive_altitude_obstacle_radius:
                continue
            angle_error = abs(
                wrap_angle(math.atan2(delta_y, delta_x) - world_yaw)
            )
            if angle_error > half_fov + 1e-9:
                continue
            column_heights = [
                float(point[2])
                for point in column_points
                if float(point[2]) >= minimum_z
            ]
            if not column_heights:
                continue
            column_top = max(column_heights)
            # 墙体延伸到第二高度以上，升高也看不穿；只把能够飞越的柜体、桌面
            # 等中低矮遮挡作为增加第二高度的理由。
            if column_top > maximum_overfly_height:
                continue
            obstacle_heights.append(column_top - floor_height)
        maximum_obstacle_height = max(obstacle_heights, default=0.0)
        return len(obstacle_heights), maximum_obstacle_height

    def directional_tasks_for_anchors(
        self, map_message, anchors, floor_height
    ):
        """为每个水平视点选择必要方向，并按遮挡情况追加第二高度。"""
        if not anchors:
            return {}, {}
        if not self.directional_gain_enabled:
            all_headings = list(range(self.scan_headings))
            tasks = {
                anchor: {
                    altitude_index: list(all_headings)
                    for altitude_index in range(len(self.flight_altitudes))
                }
                for anchor in anchors
            }
            gains = {
                (anchor, altitude_index, heading_index): 0
                for anchor in anchors
                for altitude_index in range(len(self.flight_altitudes))
                for heading_index in all_headings
            }
            return tasks, gains

        masks_by_anchor = {
            anchor: self.directional_heading_masks(map_message, anchor)
            for anchor in anchors
        }
        # 先处理潜在收益最大的视点，使全局重叠裁剪把任务留给更有价值的位置。
        ordered_anchors = sorted(
            anchors,
            key=lambda anchor: max(
                (len(mask) for mask in masks_by_anchor[anchor]), default=0
            ),
            reverse=True,
        )
        claimed_unknown = set()
        minimum_new_cells = physical_area_cell_count(
            self.directional_minimum_new_area,
            map_message.info.resolution,
        )
        adaptive_minimum_gain = physical_area_cell_count(
            self.adaptive_altitude_minimum_gain_area,
            map_message.info.resolution,
        )
        adaptive_strong_gain = max(
            adaptive_minimum_gain,
            physical_area_cell_count(
                self.adaptive_altitude_strong_gain_area,
                map_message.info.resolution,
            ),
        )
        tasks = {}
        gains = {}
        for anchor in ordered_anchors:
            heading_masks = masks_by_anchor[anchor]
            selected, claimed_unknown = select_directional_headings(
                heading_masks,
                minimum_new_cells,
                self.directional_maximum_headings_per_anchor,
                self.directional_maximum_overlap_ratio,
                claimed_unknown,
            )
            if not selected:
                continue
            tasks[anchor] = {0: selected}
            for heading_index in selected:
                gains[(anchor, 0, heading_index)] = len(
                    heading_masks[heading_index]
                )

            if (
                not self.adaptive_altitude_enabled
                or len(self.flight_altitudes) < 2
                or not self.vertical_cell_has_clearance(anchor, map_message)
            ):
                continue
            high_altitude_index = len(self.flight_altitudes) - 1
            point_x, point_y = self.cell_to_world(anchor, map_message)
            high_headings = []
            for heading_index in selected:
                gain = len(heading_masks[heading_index])
                world_yaw = (
                    heading_index * 2.0 * math.pi / self.scan_headings
                )
                obstacle_count, obstacle_span = (
                    self.directional_obstacle_profile(
                        point_x,
                        point_y,
                        world_yaw,
                        floor_height,
                        self.flight_altitudes[high_altitude_index],
                    )
                )
                if adaptive_altitude_task_required(
                    gain,
                    adaptive_strong_gain,
                    obstacle_count,
                    obstacle_span,
                    adaptive_minimum_gain,
                    self.adaptive_altitude_minimum_obstacle_points,
                    self.adaptive_altitude_minimum_obstacle_height_span,
                ):
                    high_headings.append(heading_index)
                    gains[(anchor, high_altitude_index, heading_index)] = gain
            if high_headings:
                tasks[anchor][high_altitude_index] = high_headings
        return tasks, gains

    def room_core_masks(self, safe, resolution):
        """先收紧门洞分房间，再把各房间核心膨胀回安全自由区。

        直接对整张自由栅格连通域撒点会把多个房间当成一个大区域。这里先腐蚀
        （等价于扩大墙和门框）切断门洞，再分别膨胀各核心；因此每个房间至少能
        获得一个观察点，同时观察点仍严格落在已经做过障碍膨胀的安全区域内。
        """
        room_separation_clearance = getattr(
            self, "room_separation_clearance", 0.40
        )
        minimum_room_core_area = getattr(
            self, "minimum_room_core_area", 0.20
        )
        erosion_cells = max(
            1, int(round(room_separation_clearance / resolution))
        )
        kernel_size = 2 * erosion_cells + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        cores = cv2.erode(safe.astype(np.uint8), kernel)
        component_count, labels, statistics, _centroids = (
            cv2.connectedComponentsWithStats(cores, connectivity=8)
        )
        minimum_cells = max(
            1, int(round(minimum_room_core_area / (resolution * resolution)))
        )
        rooms = []
        for component in range(1, component_count):
            area = int(statistics[component, cv2.CC_STAT_AREA])
            if area < minimum_cells:
                continue
            core = (labels == component).astype(np.uint8)
            expanded = cv2.dilate(core, kernel).astype(np.bool_)
            rooms.append(expanded & safe)
        return rooms

    def coverage_anchors(
        self,
        safe,
        start_cell,
        resolution,
        minimum_count=1,
        map_message=None,
    ):
        """根据有效覆盖面积选择少量高价值视点，而不是生成蛇形密集航点。"""
        cells_y, cells_x = np.where(safe)
        if not len(cells_x):
            return []
        coverage_radius = getattr(self, "viewpoint_coverage_radius", 2.30)
        coverage_efficiency = getattr(
            self, "viewpoint_coverage_efficiency", 0.58
        )
        candidate_spacing = getattr(
            self, "viewpoint_candidate_spacing", 0.65
        )
        minimum_separation = getattr(
            self, "viewpoint_min_separation", 1.30
        )
        coverage_target = getattr(self, "viewpoint_coverage_target", 0.92)
        free_area = float(len(cells_x)) * resolution * resolution
        effective_footprint = (
            math.pi
            * coverage_radius
            * coverage_radius
            * coverage_efficiency
        )
        estimated_count = int(
            math.ceil(free_area / max(0.5, effective_footprint))
        )
        target_count = min(
            self.maximum_coverage_anchors,
            max(int(minimum_count), estimated_count),
        )

        candidate_stride = max(
            1, int(round(candidate_spacing / resolution))
        )
        minimum_y = int(cells_y.min())
        maximum_y = int(cells_y.max())
        minimum_x = int(cells_x.min())
        maximum_x = int(cells_x.max())
        candidates = [
            (cell_x, cell_y)
            for cell_y in range(minimum_y, maximum_y + 1, candidate_stride)
            for cell_x in range(minimum_x, maximum_x + 1, candidate_stride)
            if safe[cell_y, cell_x]
        ]
        if start_cell not in candidates:
            candidates.append(start_cell)
        if (
            self.directional_gain_enabled
            and len(candidates) > self.directional_maximum_candidates
        ):
            # 大地图只保留均匀分布的候选子集，避免 Python 射线评估随地图面积
            # 无上限增长；最终观察点数量本来就受 maximum_coverage_anchors 限制。
            stride = int(
                math.ceil(
                    float(len(candidates))
                    / self.directional_maximum_candidates
                )
            )
            candidates = candidates[::stride]
            if start_cell not in candidates:
                candidates.append(start_cell)
        if len(candidates) < target_count:
            candidates = list(
                dict.fromkeys(
                    candidates
                    + list(zip(cells_x.tolist(), cells_y.tolist()))
                )
            )

        radius_cells = coverage_radius / resolution
        minimum_separation_cells = minimum_separation / resolution
        coverage_cache = {}
        directional_unknown_cache = {}
        claimed_directional_unknown = set()

        def directional_unknown(candidate):
            if map_message is None or not self.directional_gain_enabled:
                return set()
            cached = directional_unknown_cache.get(candidate)
            if cached is None:
                masks = self.directional_heading_masks(map_message, candidate)
                cached = set().union(*masks) if masks else set()
                directional_unknown_cache[candidate] = cached
            return cached

        uncovered = safe.copy()
        selected = []
        remaining = list(dict.fromkeys(candidates))
        room_masks = self.room_core_masks(safe, resolution)
        self.last_room_count = len(room_masks)

        # 每个房间核心先强制分配一个视点，再用全局覆盖增益补齐走廊和大房间盲区。
        for room_mask in room_masks:
            room_candidates = [
                candidate
                for candidate in remaining
                if (
                    room_mask[candidate[1], candidate[0]]
                    and candidate not in selected
                )
            ]
            if not room_candidates:
                room_y, room_x = np.where(room_mask)
                if len(room_x):
                    room_candidates = [
                        max(
                            zip(room_x.tolist(), room_y.tolist()),
                            key=lambda cell: (
                                float(self.clearance_field[cell[1], cell[0]])
                                if self.clearance_field is not None
                                else 0.0
                            ),
                        )
                    ]
            best_cell = None
            best_score = None
            for candidate in room_candidates:
                coverage = coverage_cache.get(candidate)
                if coverage is None:
                    coverage = self.viewpoint_coverage_mask(
                        safe, candidate, radius_cells
                    )
                    coverage_cache[candidate] = coverage
                score = (
                    len(
                        directional_unknown(candidate)
                        - claimed_directional_unknown
                    ),
                    int(np.count_nonzero(coverage)),
                    float(self.clearance_field[candidate[1], candidate[0]])
                    if self.clearance_field is not None
                    else 0.0,
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_cell = candidate
            if best_cell is None or best_cell in selected:
                continue
            selected.append(best_cell)
            uncovered[coverage_cache[best_cell]] = False
            claimed_directional_unknown.update(
                directional_unknown(best_cell)
            )
            if best_cell in remaining:
                remaining.remove(best_cell)

        def coverage_ratio():
            return 1.0 - float(np.count_nonzero(uncovered)) / max(
                1, int(np.count_nonzero(safe))
            )

        while (
            remaining
            and len(selected) < self.maximum_coverage_anchors
            and (len(selected) < target_count or coverage_ratio() < coverage_target)
        ):
            best_cell = None
            best_score = None
            for candidate in remaining:
                if selected and min(
                    math.hypot(
                        candidate[0] - selected_cell[0],
                        candidate[1] - selected_cell[1],
                    )
                    for selected_cell in selected
                ) < minimum_separation_cells:
                    continue
                coverage = coverage_cache.get(candidate)
                if coverage is None:
                    coverage = self.viewpoint_coverage_mask(
                        safe, candidate, radius_cells
                    )
                    coverage_cache[candidate] = coverage
                new_gain = int(np.count_nonzero(coverage & uncovered))
                directional_new_gain = len(
                    directional_unknown(candidate)
                    - claimed_directional_unknown
                )
                total_gain = int(np.count_nonzero(coverage))
                clearance = (
                    float(self.clearance_field[candidate[1], candidate[0]])
                    if self.clearance_field is not None
                    else 0.0
                )
                score = directional_new_gain, new_gain, total_gain, clearance
                if best_score is None or score > best_score:
                    best_score = score
                    best_cell = candidate
            if best_cell is None:
                # 小房间可能无法满足最小间距；仅在缺少必要视点时放宽间距。
                minimum_separation_cells *= 0.70
                if minimum_separation_cells < 1.0:
                    break
                continue
            selected.append(best_cell)
            uncovered[coverage_cache[best_cell]] = False
            claimed_directional_unknown.update(
                directional_unknown(best_cell)
            )
            remaining.remove(best_cell)
        self.last_viewpoint_coverage = coverage_ratio()
        return selected

    @staticmethod
    def path_distance(path):
        return sum(
            math.hypot(
                path[index][0] - path[index - 1][0],
                path[index][1] - path[index - 1][1],
            )
            for index in range(1, len(path))
        )

    def tsp_exact_orders_by_endpoint(self, distances):
        anchor_count = distances.shape[0] - 1
        dynamic = {}
        for anchor in range(anchor_count):
            dynamic[(1 << anchor, anchor)] = (
                float(distances[0, anchor + 1]),
                -1,
            )
        for mask in range(1, 1 << anchor_count):
            for last in range(anchor_count):
                if not mask & (1 << last):
                    continue
                previous_mask = mask ^ (1 << last)
                if previous_mask == 0:
                    continue
                best = None
                for previous in range(anchor_count):
                    if not previous_mask & (1 << previous):
                        continue
                    previous_state = dynamic.get((previous_mask, previous))
                    if previous_state is None:
                        continue
                    candidate_cost = (
                        previous_state[0]
                        + float(distances[previous + 1, last + 1])
                    )
                    if best is None or candidate_cost < best[0]:
                        best = candidate_cost, previous
                if best is not None:
                    dynamic[(mask, last)] = best
        full_mask = (1 << anchor_count) - 1
        orders = []
        for final_anchor in range(anchor_count):
            if (full_mask, final_anchor) not in dynamic:
                continue
            order = []
            mask = full_mask
            last = final_anchor
            while last >= 0:
                order.append(last)
                _cost, previous = dynamic[(mask, last)]
                mask ^= 1 << last
                last = previous
            order.reverse()
            orders.append(order)
        return orders

    def tsp_anchor_order(self, distances, return_to_start=False):
        """返回从起点出发的开放视点顺序；可选闭环仅用于兼容对比测试。"""
        anchor_count = distances.shape[0] - 1
        if anchor_count <= 0:
            return []
        exact_limit = getattr(self, "tsp_exact_limit", 10)
        if anchor_count <= exact_limit:
            orders = self.tsp_exact_orders_by_endpoint(distances)
            return min(
                orders,
                key=lambda order: self.tsp_path_cost(
                    order, distances, return_to_start
                ),
            )

        # 超过精确求解规模时采用最近邻加 2-opt，保证计算量在机载端可控。
        remaining = set(range(anchor_count))
        order = []
        current_node = 0
        while remaining:
            next_anchor = min(
                remaining,
                key=lambda anchor: distances[current_node, anchor + 1],
            )
            order.append(next_anchor)
            remaining.remove(next_anchor)
            current_node = next_anchor + 1
        improved = True
        while improved:
            improved = False
            for left in range(len(order) - 1):
                for right in range(left + 1, len(order)):
                    candidate = order[:left] + list(
                        reversed(order[left : right + 1])
                    ) + order[right + 1 :]
                    if self.tsp_path_cost(
                        candidate, distances, return_to_start
                    ) + 1e-9 < self.tsp_path_cost(
                        order, distances, return_to_start
                    ):
                        order = candidate
                        improved = True
        return order

    @staticmethod
    def tsp_path_cost(order, distances, return_to_start=False):
        if not order:
            return 0.0
        nodes = [0] + [anchor + 1 for anchor in order]
        if return_to_start:
            nodes.append(0)
        return sum(
            float(distances[nodes[index - 1], nodes[index]])
            for index in range(1, len(nodes))
        )

    @staticmethod
    def repeated_route_edges(order, paths, return_to_start=False):
        if not order:
            return 0
        route = [paths[(0, 0)][0]]
        current_node = 0
        for anchor in order:
            target_node = anchor + 1
            route.extend(paths[(current_node, target_node)][1:])
            current_node = target_node
        if return_to_start:
            route.extend(paths[(current_node, 0)][1:])
        edges = []
        for start, end in zip(route, route[1:]):
            steps = max(abs(end[0] - start[0]), abs(end[1] - start[1]), 1)
            previous = start
            for step in range(1, steps + 1):
                ratio = float(step) / steps
                cell = (
                    int(round(start[0] + ratio * (end[0] - start[0]))),
                    int(round(start[1] + ratio * (end[1] - start[1]))),
                )
                edges.append(tuple(sorted((previous, cell))))
                previous = cell
        return len(edges) - len(set(edges))

    def build_route(
        self,
        safe,
        start_cell,
        anchors,
        return_to_start=False,
        preferred_first_anchor=None,
    ):
        scan_at_start = start_cell in anchors
        anchors = list(dict.fromkeys(anchor for anchor in anchors if anchor != start_cell))
        if not anchors:
            self.last_tsp_route_cost = 0.0
            return [start_cell], ({0} if scan_at_start else set())
        nodes = [start_cell] + anchors
        distances = np.full((len(nodes), len(nodes)), float("inf"), dtype=np.float64)
        paths = {}
        for source_index, source in enumerate(nodes):
            distances[source_index, source_index] = 0.0
            paths[(source_index, source_index)] = [source]
            for target_index in range(source_index + 1, len(nodes)):
                path = self.astar(source, nodes[target_index], safe)
                if not path:
                    continue
                path = self.compress_path(path, safe)
                distance = self.path_distance(path)
                distances[source_index, target_index] = distance
                distances[target_index, source_index] = distance
                paths[(source_index, target_index)] = path
                paths[(target_index, source_index)] = list(reversed(path))
        if not np.all(np.isfinite(distances)):
            return [start_cell], set()

        exact_limit = getattr(self, "tsp_exact_limit", 10)
        if not return_to_start and len(anchors) <= exact_limit:
            candidate_orders = self.tsp_exact_orders_by_endpoint(distances)
            if preferred_first_anchor in anchors:
                preferred_index = anchors.index(preferred_first_anchor)
                committed_orders = [
                    candidate
                    for candidate in candidate_orders
                    if candidate and candidate[0] == preferred_index
                ]
                if committed_orders:
                    candidate_orders = committed_orders
            order = min(
                candidate_orders,
                key=lambda candidate: (
                    self.repeated_route_edges(candidate, paths, False),
                    self.tsp_path_cost(candidate, distances, False),
                ),
            )
        else:
            order = self.tsp_anchor_order(distances, return_to_start)
            if preferred_first_anchor in anchors:
                preferred_index = anchors.index(preferred_first_anchor)
                if preferred_index in order:
                    order.remove(preferred_index)
                    order.insert(0, preferred_index)
        self.last_route_repeated_edges = self.repeated_route_edges(
            order, paths, return_to_start
        )
        self.last_tsp_route_cost = self.tsp_path_cost(
            order, distances, return_to_start
        )
        route = [start_cell]
        anchor_indices = {0} if scan_at_start else set()
        current_node = 0
        for anchor_index in order:
            target_node = anchor_index + 1
            path = paths[(current_node, target_node)]
            route.extend(path[1:])
            anchor_indices.add(len(route) - 1)
            current_node = target_node
        if return_to_start:
            route.extend(paths[(current_node, 0)][1:])
        return route, anchor_indices

    def append_pose(
        self,
        waypoints,
        x,
        y,
        z,
        yaw,
        mode,
        scan=False,
        replan_attempts=0,
        target_anchor_key=None,
        task_id=None,
        predicted_gain=0,
    ):
        waypoints.append(
            {
                "x": x,
                "y": y,
                "z": z,
                "yaw": wrap_angle(yaw),
                "mode": mode,
                "scan": scan,
                "replan_attempts": replan_attempts,
                "target_anchor_key": target_anchor_key,
                "task_id": task_id,
                "predicted_gain": int(predicted_gain),
            }
        )

    def altitude_index(self, altitude):
        return min(
            range(len(self.flight_altitudes)),
            key=lambda index: abs(self.flight_altitudes[index] - altitude),
        )

    def minimum_anchors_for_altitude(self, altitude_index):
        if altitude_index < len(self.minimum_scan_anchors_by_altitude):
            return self.minimum_scan_anchors_by_altitude[altitude_index]
        return self.minimum_scan_anchors_per_altitude

    def minimum_ready_anchors_for_altitude(self, altitude_index):
        if altitude_index < len(self.minimum_ready_anchors_by_altitude):
            return self.minimum_ready_anchors_by_altitude[altitude_index]
        return self.minimum_ready_anchors_per_altitude

    def scan_anchor_key(self, waypoint):
        quantization = max(0.12, 0.25 * self.anchor_spacing)
        return (
            int(round(waypoint["x"] / quantization)),
            int(round(waypoint["y"] / quantization)),
        )

    def route_failure(self, reason):
        """记录航线构建失败的具体阶段，便于状态机决定恢复方式。"""
        self.last_route_failure_reason = reason
        return []

    def vertical_cell_has_clearance(self, cell, map_message):
        if len(self.flight_altitudes) <= 1:
            return True
        point_x, point_y = self.cell_to_world(cell, map_message)
        minimum_altitude = self.flight_altitudes[0]
        maximum_altitude = self.flight_altitudes[-1]
        steps = max(
            1,
            int(
                math.ceil(
                    (maximum_altitude - minimum_altitude)
                    / max(0.06, self.flight_vertical_margin)
                )
            ),
        )
        with self.lock:
            columns = self.clearance_columns
        return all(
            self.point_has_3d_clearance(
                point_x,
                point_y,
                minimum_altitude
                + float(step) / steps * (maximum_altitude - minimum_altitude),
                columns,
            )
            for step in range(steps + 1)
        )

    def build_waypoints(self, map_message, odom):
        # 水平移动固定使用最低巡航高度；每到一个视点再垂直完成多高度扫描并回到巡航高度。
        # 这样不必把所有高度的安全栅格求交集，避免高处局部障碍封死整条水平航线。
        self.last_route_failure_reason = ""
        self.last_selected_viewpoints_by_altitude = {}
        self.last_tsp_route_cost_by_altitude = {}
        position = odom.pose.pose.position
        requested_start = self.world_to_cell(position.x, position.y, map_message)
        floor_height = self.ground_heights[self.current_floor]
        airborne_start = position.z > floor_height + 0.25

        safe_masks = []
        for altitude in self.flight_altitudes:
            safe, _nearest = self.build_safe_mask(
                map_message, requested_start, altitude
            )
            safe_masks.append(safe)
        if not safe_masks:
            return self.route_failure("no altitude safety mask was generated")
        transit_safe = safe_masks[0]
        route_start = self.nearest_safe(requested_start, transit_safe)
        if route_start is None:
            return self.route_failure("no safe low-altitude cell near the robot")
        home_cell = self.nearest_takeoff_staging(
            route_start,
            transit_safe,
            map_message,
            floor_height,
            self.flight_altitudes[0],
        )
        if home_cell is None:
            return self.route_failure("no vertically clear takeoff column")
        home_x, home_y = self.cell_to_world(home_cell, map_message)
        if self.home is None or not airborne_start:
            self.home = home_x, home_y

        viewpoint_safe = transit_safe.copy()
        if not self.adaptive_altitude_enabled:
            cells_y, cells_x = np.where(viewpoint_safe)
            for cell_x, cell_y in zip(cells_x.tolist(), cells_y.tolist()):
                if not self.vertical_cell_has_clearance(
                    (cell_x, cell_y), map_message
                ):
                    viewpoint_safe[cell_y, cell_x] = False
        viewpoint_start = self.nearest_safe(home_cell, viewpoint_safe)
        if viewpoint_start is None:
            return self.route_failure("no viewpoint is clear at all scan heights")

        previous_completed_anchors = {
            index: set(values)
            for index, values in self.completed_scan_anchors.items()
        }
        minimum_viewpoints = max(
            self.minimum_anchors_for_altitude(index)
            for index in range(len(self.flight_altitudes))
        )
        logical_anchor_keys = {}
        pending_altitudes_by_anchor = {}
        task_headings_by_anchor = {}
        predicted_gains_by_cell = {}
        if self.coverage_pass > 0 and self.required_scan_anchor_positions:
            # 航中恢复和第二轮补扫都只处理首次航线真正遗漏的逻辑视点。
            # 保存的逻辑 key 可抵抗地图更新带来的栅格坐标轻微漂移。
            missing_tasks = missing_scan_anchor_tasks(
                self.required_scan_anchor_positions,
                previous_completed_anchors,
                len(self.flight_altitudes),
                self.maximum_coverage_anchors,
            )
            if self.committed_anchor_key is not None:
                missing_tasks.sort(
                    key=lambda task: task["anchor_key"]
                    != self.committed_anchor_key
                )
            missing_tasks = missing_tasks[: self.maximum_local_rescan_anchors]
            anchors = []
            for task in missing_tasks:
                requested_cell = self.world_to_cell(
                    task["position"][0], task["position"][1], map_message
                )
                cell = self.nearest_safe(requested_cell, viewpoint_safe)
                if cell is None or cell in pending_altitudes_by_anchor:
                    continue
                anchors.append(cell)
                pending_altitudes_by_anchor[cell] = task["altitude_indices"]
                logical_anchor_keys[cell] = {
                    altitude_index: task["anchor_key"]
                    for altitude_index in task["altitude_indices"]
                }
                task_headings_by_anchor[cell] = {}
                for altitude_index in task["altitude_indices"]:
                    required_headings = self.required_scan_headings.get(
                        altitude_index, {}
                    ).get(task["anchor_key"], set(range(self.scan_headings)))
                    task_headings_by_anchor[cell][altitude_index] = sorted(
                        required_headings
                    )
                    for heading_index in required_headings:
                        predicted_gains_by_cell[
                            (cell, altitude_index, heading_index)
                        ] = self.predicted_scan_gains.get(
                            (
                                altitude_index,
                                task["anchor_key"],
                                heading_index,
                            ),
                            0,
                        )
        else:
            anchors = self.coverage_anchors(
                viewpoint_safe,
                viewpoint_start,
                map_message.info.resolution,
                minimum_viewpoints,
                map_message,
            )
            task_headings_by_anchor, predicted_gains_by_cell = (
                self.directional_tasks_for_anchors(
                    map_message, anchors, floor_height
                )
            )
            unvisited_anchors = []
            for cell in anchors:
                altitude_tasks = task_headings_by_anchor.get(cell, {})
                if not altitude_tasks:
                    continue
                anchor_x, anchor_y = self.cell_to_world(cell, map_message)
                anchor_key = self.scan_anchor_key({"x": anchor_x, "y": anchor_y})
                pending_altitudes = sorted(altitude_tasks)
                if not pending_altitudes:
                    continue
                unvisited_anchors.append(cell)
                pending_altitudes_by_anchor[cell] = pending_altitudes
                logical_anchor_keys[cell] = {
                    altitude_index: anchor_key
                    for altitude_index in pending_altitudes
                }
            anchors = unvisited_anchors
        if not anchors:
            return self.route_failure(
                "no worthwhile directional scan task is safely reachable"
            )

        preferred_first_anchor = None
        if self.committed_anchor_key is not None:
            for cell in anchors:
                if self.committed_anchor_key in logical_anchor_keys.get(
                    cell, {}
                ).values():
                    preferred_first_anchor = cell
                    break
            if preferred_first_anchor is None:
                return self.route_failure(
                    "committed aerial observation task is temporarily unreachable"
                )

        route_origin = home_cell
        if airborne_start:
            route_origin = self.nearest_safe(requested_start, viewpoint_safe)
            if route_origin is None:
                return self.route_failure(
                    "current airborne position cannot join the remaining route"
                )

        route, anchor_indices = self.build_route(
            transit_safe,
            route_origin,
            anchors,
            return_to_start=False,
            preferred_first_anchor=preferred_first_anchor,
        )
        if not route or not anchor_indices:
            return self.route_failure("selected viewpoints are not mutually reachable")
        route_length = self.last_tsp_route_cost * map_message.info.resolution
        for altitude_index in range(len(self.flight_altitudes)):
            self.last_selected_viewpoints_by_altitude[altitude_index] = [
                cell
                for cell in anchors
                if altitude_index in pending_altitudes_by_anchor[cell]
            ]
            self.last_tsp_route_cost_by_altitude[altitude_index] = route_length

        waypoints = []
        planned_scan_anchors = {
            index: set() for index in range(len(self.flight_altitudes))
        }
        planned_scan_anchor_positions = {
            index: {} for index in range(len(self.flight_altitudes))
        }
        planned_scan_headings = {
            index: {} for index in range(len(self.flight_altitudes))
        }
        planned_scan_gains = {}
        start_yaw = yaw_from_quaternion(odom.pose.pose.orientation)
        anchor_route_targets = []
        for route_index in sorted(anchor_indices):
            anchor_cell = route[route_index]
            anchor_keys = logical_anchor_keys.get(anchor_cell, {})
            if not anchor_keys:
                continue
            anchor_route_targets.append(
                (route_index, next(iter(anchor_keys.values())))
            )
        first_target_anchor_key = (
            anchor_route_targets[0][1] if anchor_route_targets else None
        )

        if not airborne_start:
            ground_route = self.astar(route_start, home_cell, safe_masks[0])
            ground_route = (
                self.compress_path(ground_route, safe_masks[0])
                if ground_route
                else []
            )
            if not ground_route:
                return self.route_failure(
                    "robot cannot reach the selected takeoff point"
                )
            previous_x = position.x
            previous_y = position.y
            for cell in ground_route:
                point_x, point_y = self.cell_to_world(cell, map_message)
                if math.hypot(point_x - previous_x, point_y - previous_y) <= 0.05:
                    continue
                target_yaw = math.atan2(
                    point_y - previous_y, point_x - previous_x
                )
                self.append_pose(
                    waypoints,
                    point_x,
                    point_y,
                    floor_height,
                    target_yaw,
                    "ground",
                )
                previous_x, previous_y = point_x, point_y
            self.append_pose(
                waypoints,
                home_x,
                home_y,
                self.flight_altitudes[0],
                start_yaw,
                "takeoff",
                target_anchor_key=first_target_anchor_key,
            )
        elif abs(position.z - self.flight_altitudes[0]) > self.altitude_tolerance:
            route_origin_x, route_origin_y = self.cell_to_world(
                route_origin, map_message
            )
            self.append_pose(
                waypoints,
                route_origin_x,
                route_origin_y,
                self.flight_altitudes[0],
                start_yaw,
                "flight",
                target_anchor_key=first_target_anchor_key,
            )

        current_altitude = self.flight_altitudes[0]
        current_cell = route_origin
        anchor_counter = 0
        target_pointer = 0
        for route_index, cell in enumerate(route):
            while (
                target_pointer < len(anchor_route_targets)
                and anchor_route_targets[target_pointer][0] < route_index
            ):
                target_pointer += 1
            target_anchor_key = (
                anchor_route_targets[target_pointer][1]
                if target_pointer < len(anchor_route_targets)
                else None
            )
            point_x, point_y = self.cell_to_world(cell, map_message)
            if route_index + 1 < len(route):
                next_x, next_y = self.cell_to_world(
                    route[route_index + 1], map_message
                )
                yaw = math.atan2(next_y - point_y, next_x - point_x)
            elif route_index > 0:
                previous_route_x, previous_route_y = self.cell_to_world(
                    route[route_index - 1], map_message
                )
                yaw = math.atan2(
                    point_y - previous_route_y, point_x - previous_route_x
                )
            else:
                yaw = start_yaw
            if route_index > 0:
                self.append_pose(
                    waypoints,
                    point_x,
                    point_y,
                    current_altitude,
                    yaw,
                    "flight",
                    target_anchor_key=target_anchor_key,
                )
            current_cell = cell
            if route_index not in anchor_indices:
                continue
            should_scan = anchor_counter % self.scan_anchor_stride == 0
            anchor_counter += 1
            if not should_scan:
                continue

            pending_altitudes = pending_altitudes_by_anchor.get(cell, [])
            for altitude_index in pending_altitudes:
                scan_altitude = self.flight_altitudes[altitude_index]
                logical_anchor_key = logical_anchor_keys[cell][altitude_index]
                if abs(scan_altitude - current_altitude) > self.altitude_tolerance:
                    self.append_pose(
                        waypoints,
                        point_x,
                        point_y,
                        scan_altitude,
                        yaw,
                        "flight",
                        target_anchor_key=logical_anchor_key,
                    )
                    current_altitude = scan_altitude
                planned_scan_anchors[altitude_index].add(logical_anchor_key)
                planned_scan_anchor_positions[altitude_index][logical_anchor_key] = (
                    point_x,
                    point_y,
                )
                required_headings = task_headings_by_anchor.get(cell, {}).get(
                    altitude_index,
                    set(range(self.scan_headings)),
                )
                planned_scan_headings[altitude_index].setdefault(
                    logical_anchor_key, set()
                ).update(required_headings)
                for heading_index in pending_heading_indices(
                    logical_anchor_key,
                    altitude_index,
                    self.completed_scan_headings,
                    self.scan_headings,
                    required_headings,
                ):
                    # 使用地图系绝对方向，重规划后同一个 heading_index 仍代表同一扇区。
                    scan_yaw = heading_index * 2.0 * math.pi / self.scan_headings
                    self.append_pose(
                        waypoints,
                        point_x,
                        point_y,
                        scan_altitude,
                        scan_yaw,
                        "flight",
                        scan=True,
                        target_anchor_key=logical_anchor_key,
                        task_id="%d:%d:%d:%d"
                        % (
                            altitude_index,
                            logical_anchor_key[0],
                            logical_anchor_key[1],
                            heading_index,
                        ),
                        predicted_gain=predicted_gains_by_cell.get(
                            (cell, altitude_index, heading_index), 0
                        ),
                    )
                    # 记录首次规划的逻辑视点，地图栅格轻微漂移时仍可正确判定已完成。
                    waypoints[-1]["anchor_key"] = logical_anchor_key
                    waypoints[-1]["heading_index"] = heading_index
                    planned_scan_gains[
                        (altitude_index, logical_anchor_key, heading_index)
                    ] = predicted_gains_by_cell.get(
                        (cell, altitude_index, heading_index), 0
                    )

            # 水平航段统一回到最低巡航高度，避免高处障碍迫使整条路线反复重规划。
            transit_altitude = self.flight_altitudes[0]
            if abs(current_altitude - transit_altitude) > self.altitude_tolerance:
                next_target_anchor_key = (
                    anchor_route_targets[target_pointer + 1][1]
                    if target_pointer + 1 < len(anchor_route_targets)
                    else None
                )
                self.append_pose(
                    waypoints,
                    point_x,
                    point_y,
                    transit_altitude,
                    yaw,
                    "flight",
                    target_anchor_key=next_target_anchor_key,
                )
                current_altitude = transit_altitude

        if not any(planned_scan_anchors.values()):
            return self.route_failure("no unfinished scan task was added to the route")
        distinct_scan_anchors = set().union(*planned_scan_anchors.values())
        required_distinct_anchors = required_distinct_tsp_anchors(
            self.minimum_tsp_scan_anchors,
            self.coverage_pass,
        )
        total_predicted_gain = sum(
            gain
            for (
                altitude_index,
                _anchor_key,
                _heading_index,
            ), gain in planned_scan_gains.items()
            if altitude_index == 0
        )
        minimum_route_gain = physical_area_cell_count(
            self.directional_minimum_route_area,
            map_message.info.resolution,
        )
        if (
            self.directional_gain_enabled
            and total_predicted_gain >= minimum_route_gain
        ):
            # 一个高收益观察任务也可能比三个低收益点更值得起飞。方向性收益已
            # 经重叠裁剪，因此这里用总收益放宽数量门槛，而不是机械凑满 TSP 点。
            required_distinct_anchors = 1
        if len(distinct_scan_anchors) < required_distinct_anchors:
            if self.directional_gain_enabled:
                return self.route_failure(
                    "directional scan gain is below the takeoff threshold"
                )
            return self.route_failure(
                "only %d distinct scan anchor(s) were available; need at least %d"
                % (len(distinct_scan_anchors), required_distinct_anchors)
            )
        current_altitude_index = self.altitude_index(current_altitude)
        landing_safe = safe_masks[current_altitude_index]
        landing_start = self.nearest_safe(current_cell, landing_safe)
        if landing_start is None:
            return self.route_failure("route endpoint is outside the landing safety mask")
        landing_cell = self.nearest_takeoff_staging(
            landing_start,
            landing_safe,
            map_message,
            floor_height,
            current_altitude,
        )
        if landing_cell is None:
            return self.route_failure("no clear landing column near the route endpoint")
        landing_route = self.astar(landing_start, landing_cell, landing_safe)
        landing_route = (
            self.compress_path(landing_route, landing_safe)
            if landing_route
            else []
        )
        if not landing_route:
            return self.route_failure("route endpoint cannot reach a landing point")
        previous_x, previous_y = self.cell_to_world(
            landing_route[0], map_message
        )
        for cell in landing_route[1:]:
            point_x, point_y = self.cell_to_world(cell, map_message)
            yaw = math.atan2(point_y - previous_y, point_x - previous_x)
            self.append_pose(
                waypoints,
                point_x,
                point_y,
                current_altitude,
                yaw,
                "flight",
            )
            previous_x, previous_y = point_x, point_y
        landing_x, landing_y = self.cell_to_world(landing_cell, map_message)
        final_yaw = waypoints[-1]["yaw"] if waypoints else start_yaw
        if current_altitude > self.flight_altitudes[0] + self.altitude_tolerance:
            self.append_pose(
                waypoints,
                landing_x,
                landing_y,
                self.flight_altitudes[0],
                final_yaw,
                "flight",
            )
        self.append_pose(
            waypoints,
            landing_x,
            landing_y,
            floor_height,
            final_yaw,
            "landing",
        )

        # 直到起飞、扫描和降落路线都完整可执行后才提交任务集合。
        # 失败的候选航线不会污染覆盖统计，也不会触发无意义的再次补扫。
        for altitude_index in range(len(self.flight_altitudes)):
            self.required_scan_anchor_keys.setdefault(altitude_index, set()).update(
                planned_scan_anchors[altitude_index]
            )
            self.required_scan_anchor_positions.setdefault(
                altitude_index, {}
            ).update(planned_scan_anchor_positions[altitude_index])
            required_by_anchor = self.required_scan_headings.setdefault(
                altitude_index, {}
            )
            for anchor_key, heading_indices in planned_scan_headings[
                altitude_index
            ].items():
                required_by_anchor.setdefault(anchor_key, set()).update(
                    heading_indices
                )
        self.predicted_scan_gains.update(planned_scan_gains)
        self.required_scan_anchors = {
            index: len(self.required_scan_anchor_keys.get(index, ()))
            for index in range(len(self.flight_altitudes))
        }
        self.completed_scan_anchors = {
            index: set(previous_completed_anchors.get(index, ()))
            for index in range(len(self.flight_altitudes))
        }
        return waypoints

    def publish_path(self):
        path = Path()
        path.header.stamp = rospy.Time.now()
        path.header.frame_id = "odom"
        for waypoint in self.waypoints:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = waypoint["x"]
            pose.pose.position.y = waypoint["y"]
            pose.pose.position.z = waypoint["z"]
            pose.pose.orientation = quaternion_from_yaw(waypoint["yaw"])
            path.poses.append(pose)
        self.path_pub.publish(path)

    def publish_waypoint(self, waypoint):
        pose = PoseStamped()
        pose.header.stamp = rospy.Time.now()
        pose.header.frame_id = "odom"
        pose.pose.position.x = waypoint["x"]
        pose.pose.position.y = waypoint["y"]
        pose.pose.position.z = waypoint["z"]
        pose.pose.orientation = quaternion_from_yaw(waypoint["yaw"])
        self.mode_pub.publish(waypoint["mode"])
        self.setpoint_pub.publish(pose)

    def ceiling_clearance(self):
        if self.ceiling_scan is None:
            return float("inf")
        values = [value for value in self.ceiling_scan.ranges if math.isfinite(value)]
        return min(values) if values else float("inf")

    def waypoint_reached(self, waypoint, odom):
        if not self.waypoint_position_reached(waypoint, odom):
            return False
        yaw = yaw_from_quaternion(odom.pose.pose.orientation)
        yaw_error = abs(wrap_angle(waypoint["yaw"] - yaw))
        return yaw_error <= self.yaw_tolerance

    def waypoint_position_reached(self, waypoint, odom):
        position = odom.pose.pose.position
        distance = math.hypot(waypoint["x"] - position.x, waypoint["y"] - position.y)
        altitude_error = abs(waypoint["z"] - position.z)
        return (
            distance <= self.position_tolerance
            and altitude_error <= self.altitude_tolerance
        )

    def waypoint_stalled(self, waypoint, odom, now):
        signature = (
            id(self.waypoints),
            self.waypoint_index,
            waypoint["x"],
            waypoint["y"],
            waypoint["z"],
            waypoint["yaw"],
            waypoint["mode"],
            waypoint["scan"],
        )
        if signature != self.waypoint_progress_signature:
            self.waypoint_progress_signature = signature
            self.waypoint_last_progress = now
            self.waypoint_best_position_error = float("inf")
            self.waypoint_best_yaw_error = float("inf")

        position = odom.pose.pose.position
        position_error = math.sqrt(
            (waypoint["x"] - position.x) ** 2
            + (waypoint["y"] - position.y) ** 2
            + (waypoint["z"] - position.z) ** 2
        )
        if (
            position_error
            <= self.waypoint_best_position_error - self.waypoint_progress_distance
        ):
            self.waypoint_best_position_error = position_error
            self.waypoint_last_progress = now

        if self.waypoint_position_reached(waypoint, odom):
            yaw = yaw_from_quaternion(odom.pose.pose.orientation)
            yaw_error = abs(wrap_angle(waypoint["yaw"] - yaw))
            if yaw_error <= self.waypoint_best_yaw_error - self.waypoint_progress_yaw:
                self.waypoint_best_yaw_error = yaw_error
                self.waypoint_last_progress = now

        return now - self.waypoint_last_progress > self.waypoint_timeout

    def point_has_3d_clearance(self, x, y, z, columns):
        cell_size = self.flight_obstacle_clearance
        center_x = int(math.floor(x / cell_size))
        center_y = int(math.floor(y / cell_size))
        radius_squared = self.flight_obstacle_clearance ** 2
        for offset_x in (-1, 0, 1):
            for offset_y in (-1, 0, 1):
                for obstacle_x, obstacle_y, obstacle_z in columns.get(
                    (center_x + offset_x, center_y + offset_y), ()
                ):
                    if abs(obstacle_z - z) > self.flight_vertical_margin:
                        continue
                    if (
                        (obstacle_x - x) ** 2
                        + (obstacle_y - y) ** 2
                        <= radius_squared
                    ):
                        return False
        return True

    def landing_column_has_clearance(self, x, y, start_z, floor_z, columns):
        cell_size = self.flight_obstacle_clearance
        center_x = int(math.floor(x / cell_size))
        center_y = int(math.floor(y / cell_size))
        cell_radius = int(
            math.ceil(self.landing_column_clearance / cell_size)
        )
        radius_squared = self.landing_column_clearance ** 2
        # 允许地板点存在，但楼梯坡面、家具等高于地板的点必须阻止垂直下降。
        minimum_z = floor_z + self.landing_surface_tolerance
        maximum_z = max(start_z, floor_z) + self.flight_vertical_margin
        for offset_x in range(-cell_radius, cell_radius + 1):
            for offset_y in range(-cell_radius, cell_radius + 1):
                for obstacle_x, obstacle_y, obstacle_z in columns.get(
                    (center_x + offset_x, center_y + offset_y), ()
                ):
                    if not (minimum_z < obstacle_z <= maximum_z):
                        continue
                    if (
                        (obstacle_x - x) ** 2
                        + (obstacle_y - y) ** 2
                        <= radius_squared
                    ):
                        return False
        return True

    def waypoint_has_3d_clearance(self, waypoint):
        if waypoint["mode"] in ("ground", "takeoff", "landing"):
            return True
        with self.lock:
            columns = self.clearance_columns
        return self.point_has_3d_clearance(
            waypoint["x"], waypoint["y"], waypoint["z"], columns
        )

    def anchor_task_complete(self, anchor_key):
        """判断逻辑观察点在所有实际要求高度/方向上是否完成。"""
        found = False
        for altitude_index, required_by_anchor in self.required_scan_headings.items():
            required = set(required_by_anchor.get(anchor_key, ()))
            if not required:
                continue
            found = True
            completed = self.completed_scan_headings.get(
                altitude_index, {}
            ).get(anchor_key, set())
            if not required.issubset(completed):
                return False
        return found

    def abandon_committed_anchor(self):
        """连续硬阻塞后跳过当前任务，避免承诺退化成永久悬停。"""
        anchor_key = self.committed_anchor_key
        if anchor_key is None:
            return False
        for altitude_index, required_by_anchor in self.required_scan_headings.items():
            required = set(required_by_anchor.get(anchor_key, ()))
            if not required:
                continue
            completed = self.completed_scan_headings.setdefault(
                altitude_index, {}
            ).setdefault(anchor_key, set())
            completed.update(required)
            self.completed_scan_anchors.setdefault(
                altitude_index, set()
            ).add(anchor_key)
        self.skipped_scan_waypoints += 1
        self.committed_anchor_key = None
        self.committed_anchor_failures = 0
        return True

    def commit_waypoint_target(self, waypoint):
        """一旦开始前往观察点，普通地图更新不能把目标换成别的房间。"""
        if self.emergency_returning or self.information_returning:
            return
        target_anchor_key = waypoint.get("target_anchor_key")
        if target_anchor_key is None:
            return
        if self.committed_anchor_key is None:
            self.committed_anchor_key = target_anchor_key
            self.committed_anchor_failures = 0
            self.status_pub.publish(
                "committed to aerial observation anchor %s"
                % (target_anchor_key,)
            )

    def segment_has_3d_clearance(self, odom, waypoint):
        position = odom.pose.pose.position
        if waypoint["mode"] == "ground":
            return True
        if waypoint["mode"] in ("takeoff", "landing"):
            with self.lock:
                columns = self.clearance_columns
            return self.landing_column_has_clearance(
                waypoint["x"],
                waypoint["y"],
                position.z,
                waypoint["z"],
                columns,
            )
        delta_x = waypoint["x"] - position.x
        delta_y = waypoint["y"] - position.y
        delta_z = waypoint["z"] - position.z
        distance = math.sqrt(delta_x * delta_x + delta_y * delta_y + delta_z * delta_z)
        steps = max(1, int(math.ceil(distance / 0.08)))
        for step in range(steps + 1):
            ratio = float(step) / steps
            probe = {
                "x": position.x + ratio * delta_x,
                "y": position.y + ratio * delta_y,
                "z": position.z + ratio * delta_z,
                "mode": "flight",
            }
            if not self.waypoint_has_3d_clearance(probe):
                return False
        return True

    def replan_blocked_segment(self, odom, waypoint):
        if waypoint["mode"] != "flight":
            return False
        if self.replanned_segments >= self.maximum_total_replans:
            return False
        if waypoint.get("replan_attempts", 0) >= self.maximum_segment_replans:
            return False
        if abs(waypoint["z"] - odom.pose.pose.position.z) > max(
            0.16, 2.0 * self.altitude_tolerance
        ):
            return False
        if not self.waypoint_has_3d_clearance(waypoint):
            return False
        with self.lock:
            map_message = self.map_message
        if map_message is None:
            return False
        start = self.world_to_cell(
            odom.pose.pose.position.x, odom.pose.pose.position.y, map_message
        )
        goal = self.world_to_cell(waypoint["x"], waypoint["y"], map_message)
        safe, start = self.build_safe_mask(map_message, start, waypoint["z"])
        goal = self.nearest_safe(goal, safe)
        if start is None or goal is None:
            return False
        route = self.astar(start, goal, safe)
        route = self.compress_path(route, safe) if route else []
        if len(route) < 2:
            return False

        replacement = []
        previous_x = odom.pose.pose.position.x
        previous_y = odom.pose.pose.position.y
        for cell in route[1:-1]:
            point_x, point_y = self.cell_to_world(cell, map_message)
            target_yaw = math.atan2(point_y - previous_y, point_x - previous_x)
            self.append_pose(
                replacement,
                point_x,
                point_y,
                waypoint["z"],
                target_yaw,
                "flight",
            )
            previous_x, previous_y = point_x, point_y
        target = dict(waypoint)
        target["replan_attempts"] = waypoint.get("replan_attempts", 0) + 1
        replacement.append(target)
        self.waypoints[self.waypoint_index : self.waypoint_index + 1] = replacement
        self.waypoint_started = rospy.Time.now()
        self.reached_since = None
        self.replanned_segments += 1
        self.publish_path()
        self.status_pub.publish(
            "replanned blocked aerial segment %d time(s)"
            % target["replan_attempts"]
        )
        return True

    def skip_to_reachable_waypoint(self, odom, reason):
        end = min(
            len(self.waypoints),
            self.waypoint_index + self.blocked_waypoint_lookahead + 1,
        )
        for candidate_index in range(self.waypoint_index + 1, end):
            candidate = self.waypoints[candidate_index]
            if candidate["mode"] != "flight":
                continue
            if not committed_anchor_allows_candidate(
                self.committed_anchor_key,
                candidate.get("target_anchor_key"),
            ):
                # 当前观察点尚未完成时，不能因为后方某个航点暂时可达就跨房间
                # 跳目标；应先对当前任务做局部修路或有限悬停。
                continue
            if not self.waypoint_has_3d_clearance(candidate):
                continue
            if not self.segment_has_3d_clearance(odom, candidate):
                continue
            skipped = self.waypoints[self.waypoint_index:candidate_index]
            self.skipped_scan_waypoints += sum(
                1 for waypoint in skipped if waypoint.get("scan", False)
            )
            self.waypoint_index = candidate_index
            self.waypoint_started = rospy.Time.now()
            self.reached_since = None
            self.waypoint_progress_signature = None
            self.publish_waypoint(candidate)
            self.status_pub.publish(
                "%s; skipped %d blocked waypoint(s) and continued flight"
                % (reason, len(skipped))
            )
            return True
        return False

    def rebuild_remaining_route_in_flight(self, odom, reason):
        if self.route_rebuilds >= self.maximum_route_rebuilds:
            return False
        with self.lock:
            map_message = self.map_message
        if map_message is None:
            return False
        if self.committed_anchor_key is not None:
            self.committed_anchor_failures += 1
            if (
                self.committed_anchor_failures
                >= self.task_commitment_blocked_limit
            ):
                released_anchor = self.committed_anchor_key
                self.abandon_committed_anchor()
                self.status_pub.publish(
                    "%s; released repeatedly blocked committed anchor %s"
                    % (reason, released_anchor)
                )
        rebuilt = self.build_waypoints(map_message, odom)
        while rebuilt and rebuilt[0]["mode"] in ("ground", "takeoff"):
            rebuilt.pop(0)
        if not rebuilt:
            return False
        self.route_rebuilds += 1
        self.route_rebuild_waiting = False
        self.route_rebuild_wait_until = rospy.Time(0)
        self.route_rebuild_reason = ""
        self.waypoints = rebuilt
        self.waypoint_index = 0
        self.waypoint_started = rospy.Time.now()
        self.reached_since = None
        self.waypoint_progress_signature = None
        self.publish_path()
        self.publish_waypoint(rebuilt[0])
        self.status_pub.publish(
            "%s; rebuilt remaining coverage in flight (%d/%d, %d waypoints, committed=%s)"
            % (
                reason,
                self.route_rebuilds,
                self.maximum_route_rebuilds,
                len(rebuilt),
                self.committed_anchor_key,
            )
        )
        return True

    def publish_flight_hold(self, odom):
        """在最新地图尚未形成新航线时保持当前位置，避免退化成立即降落。"""
        position = odom.pose.pose.position
        yaw = yaw_from_quaternion(odom.pose.pose.orientation)
        waypoint = {
            "x": float(position.x),
            "y": float(position.y),
            "z": float(position.z),
            "yaw": float(yaw),
            "mode": "flight",
            "scan": False,
            "replan_attempts": 0,
        }
        self.active_pub.publish(True)
        self.speed_limit_pub.publish(Float32(data=0.0))
        self.publish_waypoint(waypoint)

    def defer_aerial_return(self, odom, reason):
        """为动态更新后的安全地图留出有限重建时间，再决定是否返航。"""
        if not aerial_return_should_wait(
            self.coverage_targets_met(),
            self.coverage_ready_for_transition(),
            self.route_rebuild_failures,
            self.route_rebuild_retry_limit,
        ):
            return False
        self.route_rebuild_failures += 1
        self.route_rebuild_waiting = True
        self.route_rebuild_wait_until = rospy.Time.now() + self.route_rebuild_retry_delay
        self.route_rebuild_reason = reason
        self.reached_since = None
        self.publish_flight_hold(odom)
        self.status_pub.publish(
            "%s; holding for a fresh map before rebuilding TSP route (%d/%d)"
            % (
                reason,
                self.route_rebuild_failures,
                self.route_rebuild_retry_limit,
            )
        )
        return True

    def record_scan_information_gain(self, waypoint):
        if not waypoint["scan"]:
            return False
        self.completed_scan_waypoints += 1
        altitude_index = self.altitude_index(waypoint["z"])
        anchor_key = waypoint.get("anchor_key", self.scan_anchor_key(waypoint))
        heading_index = int(waypoint.get("heading_index", 0))
        completed_headings = self.completed_scan_headings.setdefault(
            altitude_index, {}
        ).setdefault(anchor_key, set())
        completed_headings.add(heading_index)
        required_headings = set(
            self.required_scan_headings.get(altitude_index, {}).get(
                anchor_key, range(self.scan_headings)
            )
        )
        if required_headings.issubset(completed_headings):
            self.completed_scan_anchors.setdefault(altitude_index, set()).add(
                anchor_key
            )
        required_altitudes = [
            index
            for index, anchor_keys in self.required_scan_anchor_keys.items()
            if anchor_keys
        ]
        highest_required_altitude = (
            max(required_altitudes) if required_altitudes else 0
        )
        self.reached_maximum_altitude = bool(
            self.completed_scan_anchors.get(highest_required_altitude)
        )
        gain = max(0, self.confirmed_voxel_count - self.last_gain_voxel_count)
        self.last_information_gain = gain
        self.last_gain_voxel_count = self.confirmed_voxel_count
        if gain < self.information_gain_voxels:
            self.low_gain_scans += 1
        else:
            self.low_gain_scans = 0
        if (
            self.committed_anchor_key == anchor_key
            and self.anchor_task_complete(anchor_key)
        ):
            self.committed_anchor_key = None
            self.committed_anchor_failures = 0
        anchor_coverage_complete = self.coverage_targets_met()
        final_pass_coverage_ready = (
            self.coverage_pass >= self.maximum_coverage_passes
            and self.coverage_ready_for_transition()
        )
        return (
            self.completed_scan_waypoints >= self.minimum_scan_waypoints
            and (anchor_coverage_complete or final_pass_coverage_ready)
            and self.reached_maximum_altitude
            and self.low_gain_scans >= self.low_gain_scan_limit
        )

    def skip_optional_high_scan(self, waypoint):
        """顶部净空不足时完成可选高处任务，不让状态机反复要求升高。"""
        if not waypoint.get("scan", False) or not self.adaptive_altitude_enabled:
            return False
        altitude_index = self.altitude_index(waypoint["z"])
        if altitude_index <= 0:
            return False
        anchor_key = waypoint.get("anchor_key", self.scan_anchor_key(waypoint))
        heading_index = int(waypoint.get("heading_index", 0))
        completed = self.completed_scan_headings.setdefault(
            altitude_index, {}
        ).setdefault(anchor_key, set())
        completed.add(heading_index)
        required = set(
            self.required_scan_headings.get(altitude_index, {}).get(
                anchor_key, ()
            )
        )
        if required.issubset(completed):
            self.completed_scan_anchors.setdefault(
                altitude_index, set()
            ).add(anchor_key)
        if (
            self.committed_anchor_key == anchor_key
            and self.anchor_task_complete(anchor_key)
        ):
            self.committed_anchor_key = None
            self.committed_anchor_failures = 0
        self.skipped_scan_waypoints += 1
        return True

    def handle_information_saturation(self, odom):
        if not self.coverage_targets_met():
            self.start_information_return(odom)
            return True
        # 所有房间视点已经完成时，信息增益饱和只代表“不必追加新视点”，
        # 不代表需要回到起点；继续执行预生成航线即可在终点附近直接降落。
        self.completion_status = "hybrid mapping completed after full room coverage"
        self.status_pub.publish(
            "all room viewpoints covered; continuing to endpoint landing"
        )
        return False

    def coverage_targets_met(self):
        if self.required_scan_anchor_keys:
            return all(
                required_keys.issubset(
                    self.completed_scan_anchors.get(index, set())
                )
                for index, required_keys in self.required_scan_anchor_keys.items()
            )
        return False

    def coverage_ready_for_transition(self):
        if (
            not self.required_scan_anchors
            or not self.reached_maximum_altitude
            or self.completed_scan_waypoints < self.minimum_ready_scan_waypoints
        ):
            return False
        return all(
            len(
                self.completed_scan_anchors.get(index, set())
                & self.required_scan_anchor_keys.get(index, set())
            )
            >= min(required, self.minimum_ready_anchors_for_altitude(index))
            for index, required in self.required_scan_anchors.items()
        )

    def layer_target_met(self, altitude_index):
        required = self.required_scan_anchors.get(
            altitude_index, self.minimum_anchors_for_altitude(altitude_index)
        )
        completed_required = (
            self.completed_scan_anchors.get(altitude_index, set())
            & self.required_scan_anchor_keys.get(altitude_index, set())
        )
        return len(completed_required) >= required

    def next_layer_pending_after_scan(self, waypoint):
        if not waypoint.get("scan", False):
            return False
        altitude_index = self.altitude_index(waypoint["z"])
        return (
            altitude_index + 1 < len(self.flight_altitudes)
            and self.layer_target_met(altitude_index)
            and not self.layer_target_met(altitude_index + 1)
        )

    def start_next_layer_route(self, odom, waypoint):
        del odom
        if not self.next_layer_pending_after_scan(waypoint):
            return False
        self.status_pub.publish(
            "lower aerial layer complete; continuing precomputed TSP route"
        )
        return False

    def safe_landing_route(self, map_message, odom):
        position = odom.pose.pose.position
        altitude = max(self.flight_altitudes[0], position.z)
        current_cell = self.world_to_cell(position.x, position.y, map_message)
        safe, route_start = self.build_safe_mask(
            map_message, current_cell, altitude
        )
        if route_start is None:
            return None, None, altitude
        floor_z = self.ground_heights[self.current_floor]
        with self.lock:
            columns = self.clearance_columns

        candidates = []
        if self.home is not None:
            # 优先回到起飞点；只有起飞点的整条下降柱体被占用时，才搜索邻近落点。
            home_cell = self.world_to_cell(
                self.home[0], self.home[1], map_message
            )
            if (
                0 <= home_cell[0] < safe.shape[1]
                and 0 <= home_cell[1] < safe.shape[0]
                and safe[home_cell[1], home_cell[0]]
            ):
                candidates.append(home_cell)

        cells_y, cells_x = np.where(safe)
        local_candidates = sorted(
            zip(cells_x.tolist(), cells_y.tolist()),
            key=lambda cell: math.hypot(
                cell[0] - current_cell[0], cell[1] - current_cell[1]
            ),
        )
        maximum_cells = self.local_landing_search_radius / map_message.info.resolution
        candidates.extend(
            cell
            for cell in local_candidates
            if math.hypot(
                cell[0] - current_cell[0], cell[1] - current_cell[1]
            )
            <= maximum_cells
        )

        visited = set()
        for candidate in candidates:
            if candidate in visited:
                continue
            visited.add(candidate)
            landing_x, landing_y = self.cell_to_world(candidate, map_message)
            if not self.landing_column_has_clearance(
                landing_x, landing_y, altitude, floor_z, columns
            ):
                continue
            # safe 已限制为当前空中连通分量，A* 只负责生成可执行的水平返航段。
            route = self.astar(route_start, candidate, safe)
            if route:
                return self.compress_path(route, safe), candidate, altitude
        return None, None, altitude

    def start_local_landing(self, odom, reason):
        with self.lock:
            map_message = self.map_message
        if map_message is None:
            return False
        position = odom.pose.pose.position
        route, landing_cell, altitude = self.safe_landing_route(
            map_message, odom
        )
        if not route or landing_cell is None:
            return False
        yaw = yaw_from_quaternion(odom.pose.pose.orientation)
        landing_waypoints = []
        previous_x = position.x
        previous_y = position.y
        for cell in route[1:]:
            route_x, route_y = self.cell_to_world(cell, map_message)
            target_yaw = math.atan2(route_y - previous_y, route_x - previous_x)
            self.append_pose(
                landing_waypoints,
                route_x,
                route_y,
                altitude,
                target_yaw,
                "flight",
            )
            previous_x, previous_y = route_x, route_y
        landing_x, landing_y = self.cell_to_world(landing_cell, map_message)
        if not landing_waypoints:
            self.append_pose(
                landing_waypoints,
                landing_x,
                landing_y,
                altitude,
                yaw,
                "flight",
            )
        if altitude > self.flight_altitudes[0] + 0.05:
            self.append_pose(
                landing_waypoints,
                landing_x,
                landing_y,
                self.flight_altitudes[0],
                yaw,
                "flight",
            )
        self.append_pose(
            landing_waypoints,
            landing_x,
            landing_y,
            self.ground_heights[self.current_floor],
            yaw,
            "landing",
        )
        self.committed_anchor_key = None
        self.committed_anchor_failures = 0
        self.information_returning = True
        self.waypoints = landing_waypoints
        self.waypoint_index = 0
        self.waypoint_started = rospy.Time.now()
        self.reached_since = None
        self.publish_path()
        self.publish_waypoint(self.waypoints[0])
        self.status_pub.publish(
            reason
            + "; relocating to a 3D-verified landing column at %.2f, %.2f"
            % (landing_x, landing_y)
        )
        return True

    def restart_coverage_pass(self):
        self.started = False
        self.completed = False
        self.aborted = False
        self.emergency_returning = False
        self.information_returning = False
        self.completion_status = "hybrid ground-air mapping completed"
        self.waypoints = []
        self.waypoint_index = 0
        self.waypoint_started = rospy.Time(0)
        self.reached_since = None
        self.home = None
        self.ground_completion_time = rospy.Time.now()
        self.low_gain_scans = 0
        self.last_gain_voxel_count = self.confirmed_voxel_count
        self.skipped_scan_waypoints = 0
        self.replanned_segments = 0
        self.route_rebuilds = 0
        self.route_rebuild_failures = 0
        self.route_rebuild_waiting = False
        self.route_rebuild_wait_until = rospy.Time(0)
        self.route_rebuild_reason = ""
        self.committed_anchor_key = None
        self.committed_anchor_failures = 0
        self.active_pub.publish(False)
        self.status_pub.publish(
            "coverage incomplete; planning one local rescan %d/%d"
            % (self.coverage_pass + 1, self.maximum_coverage_passes)
        )

    def start_information_return(self, odom):
        if self.home is None or self.information_returning:
            return
        self.committed_anchor_key = None
        self.committed_anchor_failures = 0
        self.information_returning = True
        self.completion_status = (
            "hybrid mapping completed early after information gain saturation"
        )
        yaw = yaw_from_quaternion(odom.pose.pose.orientation)
        altitude = max(self.flight_altitudes[0], odom.pose.pose.position.z)
        with self.lock:
            map_message = self.map_message
        start = self.world_to_cell(
            odom.pose.pose.position.x, odom.pose.pose.position.y, map_message
        )
        goal = self.world_to_cell(self.home[0], self.home[1], map_message)
        safe, start = self.build_safe_mask(map_message, start, altitude)
        goal = self.nearest_safe(goal, safe)
        route = self.astar(start, goal, safe) if start is not None and goal is not None else []
        route = self.compress_path(route, safe) if route else []
        return_points = [self.cell_to_world(cell, map_message) for cell in route]
        if not return_points:
            for waypoint in reversed(self.waypoints[: self.waypoint_index]):
                if waypoint["mode"] not in ("takeoff", "flight"):
                    continue
                point = waypoint["x"], waypoint["y"]
                if return_points and math.hypot(
                    point[0] - return_points[-1][0],
                    point[1] - return_points[-1][1],
                ) < 0.20:
                    continue
                return_points.append(point)
            if not return_points:
                self.status_pub.publish(
                    "no verified aerial return route; holding position"
                )
                self.mode_pub.publish("hold")
                return
        return_waypoints = []
        previous_x = odom.pose.pose.position.x
        previous_y = odom.pose.pose.position.y
        for point_x, point_y in return_points:
            target_yaw = math.atan2(point_y - previous_y, point_x - previous_x)
            self.append_pose(
                return_waypoints, point_x, point_y, altitude, target_yaw, "flight"
            )
            previous_x, previous_y = point_x, point_y
        self.append_pose(
            return_waypoints,
            self.home[0],
            self.home[1],
            self.flight_altitudes[0],
            yaw,
            "flight",
        )
        self.append_pose(
            return_waypoints,
            self.home[0],
            self.home[1],
            self.ground_heights[self.current_floor],
            yaw,
            "landing",
        )
        self.waypoints = return_waypoints
        self.waypoint_index = 0
        self.waypoint_started = rospy.Time.now()
        self.reached_since = None
        self.publish_path()
        self.publish_waypoint(self.waypoints[0])
        self.status_pub.publish(
            "information gain saturated; returning along verified route"
        )

    def begin(self, map_message, odom):
        if not self.flight_altitudes:
            self.finish("no aerial altitude configured", success=False)
            return
        self.waypoints = self.build_waypoints(map_message, odom)
        if not self.waypoints:
            detail = self.last_route_failure_reason or "unknown route constraint"
            if detail == "no worthwhile directional scan task is safely reachable":
                self.finish(
                    "aerial coverage skipped: no worthwhile directional unknown gain"
                )
                return
            if detail == "directional scan gain is below the takeoff threshold":
                self.finish(
                    "aerial coverage skipped: directional gain is below the takeoff threshold"
                )
                return
            self.finish(
                "could not build a safe aerial coverage route: %s" % detail,
                success=False,
            )
            return
        self.coverage_pass += 1
        self.started = True
        self.route_rebuild_failures = 0
        self.route_rebuild_waiting = False
        self.route_rebuild_wait_until = rospy.Time(0)
        self.route_rebuild_reason = ""
        self.waypoint_index = 0
        self.waypoint_started = rospy.Time.now()
        self.active_pub.publish(True)
        self.speed_limit_pub.publish(Float32(data=self.mapping_flight_speed))
        self.publish_path()
        self.publish_waypoint(self.waypoints[0])
        unique_viewpoints = {
            tuple(viewpoint)
            for viewpoints in self.last_selected_viewpoints_by_altitude.values()
            for viewpoint in viewpoints
        }
        directional_tasks = [
            waypoint for waypoint in self.waypoints if waypoint.get("scan", False)
        ]
        high_tasks = sum(
            1
            for waypoint in directional_tasks
            if self.altitude_index(waypoint["z"]) > 0
        )
        self.status_pub.publish(
            "aerial open-TSP %s %d/%d started: %d rooms, %d unique viewpoints, "
            "%d directional tasks (%d high), %.1f%% visible coverage, "
            "%d repeated grid edges, %d waypoints"
            % (
                "initial pass" if self.coverage_pass == 1 else "local rescan",
                self.coverage_pass,
                self.maximum_coverage_passes,
                self.last_room_count,
                len(unique_viewpoints),
                len(directional_tasks),
                high_tasks,
                100.0 * self.last_viewpoint_coverage,
                self.last_route_repeated_edges,
                len(self.waypoints),
            )
        )

    def finish(self, status, success=True):
        self.completed = True
        self.committed_anchor_key = None
        self.committed_anchor_failures = 0
        self.mode_pub.publish("hold")
        self.active_pub.publish(False)
        self.speed_limit_pub.publish(Float32(data=0.0))
        self.completed_pub.publish(bool(success))
        self.status_pub.publish(status)

    def start_emergency_return(self, odom):
        self.committed_anchor_key = None
        self.committed_anchor_failures = 0
        self.emergency_returning = True
        self.completion_status = "aerial mapping aborted safely after contact"
        self.aborted = False
        # 碰撞通常意味着地图刚补出新障碍，不能再盲目反向复用原飞行轨迹。
        if self.start_local_landing(
            odom, "aerial contact; selecting a verified local landing route"
        ):
            return
        if self.home is None:
            self.finish("aerial mapping aborted: no safe landing route", success=False)
            return
        yaw = yaw_from_quaternion(odom.pose.pose.orientation)
        altitude = max(self.flight_altitudes[0], odom.pose.pose.position.z)
        return_points = []
        for waypoint in reversed(self.waypoints[:self.waypoint_index]):
            point = waypoint["x"], waypoint["y"]
            if return_points and math.hypot(
                    point[0] - return_points[-1][0], point[1] - return_points[-1][1]
            ) < 0.20:
                continue
            return_points.append(point)
        return_points.append(self.home)
        emergency_waypoints = []
        previous_x = odom.pose.pose.position.x
        previous_y = odom.pose.pose.position.y
        for point_x, point_y in return_points:
            target_yaw = math.atan2(point_y - previous_y, point_x - previous_x)
            self.append_pose(
                emergency_waypoints,
                point_x,
                point_y,
                altitude,
                target_yaw,
                "flight",
            )
            previous_x, previous_y = point_x, point_y
        self.append_pose(
            emergency_waypoints,
            self.home[0],
            self.home[1],
            self.flight_altitudes[0],
            yaw,
            "flight",
        )
        self.append_pose(
            emergency_waypoints,
            self.home[0],
            self.home[1],
            self.ground_heights[self.current_floor],
            yaw,
            "landing",
        )
        self.waypoints = emergency_waypoints
        self.waypoint_index = 0
        self.waypoint_started = rospy.Time.now()
        self.reached_since = None
        self.publish_path()
        self.publish_waypoint(self.waypoints[0])

    def update(self, _event):
        with self.lock:
            map_message = self.map_message
            odom = self.odom
            ground_completed = self.ground_completed
            completion_time = self.ground_completion_time
            aborted = self.aborted
        if self.completed:
            return
        if not self.started:
            if not ground_completed or map_message is None or odom is None:
                return
            if rospy.Time.now() - completion_time < self.start_delay:
                return
            self.begin(map_message, odom)
            return
        if odom is None:
            return
        self.active_pub.publish(True)
        self.speed_limit_pub.publish(Float32(data=self.mapping_flight_speed))
        if self.route_rebuild_waiting:
            now = rospy.Time.now()
            if now < self.route_rebuild_wait_until:
                self.publish_flight_hold(odom)
                return
            reason = self.route_rebuild_reason or "aerial route changed after map update"
            self.route_rebuild_waiting = False
            self.route_rebuild_wait_until = rospy.Time(0)
            self.route_rebuild_reason = ""
            if self.rebuild_remaining_route_in_flight(odom, reason):
                return
            if self.defer_aerial_return(odom, reason):
                return
            self.start_information_return(odom)
            return
        if aborted:
            self.start_emergency_return(odom)
            return
        if self.waypoint_index >= len(self.waypoints):
            floor_height = self.ground_heights[self.current_floor]
            if self.emergency_returning:
                recovery_budget_available = getattr(
                    self, "contact_recoveries", 0
                ) <= getattr(self, "maximum_contact_recoveries", 2)
                if self.coverage_ready_for_transition() and recovery_budget_available:
                    self.finish(
                        "aerial mapping completed with sufficient coverage after safety return"
                    )
                    return
                if (
                    recovery_budget_available
                    and
                    self.coverage_pass < self.maximum_coverage_passes
                    and abs(odom.pose.pose.position.z - floor_height) <= 0.12
                ):
                    self.restart_coverage_pass()
                    return
                self.finish(self.completion_status, success=False)
                return
            if self.coverage_targets_met():
                self.finish(self.completion_status)
                return
            if (
                self.coverage_pass >= self.maximum_coverage_passes
                and self.coverage_ready_for_transition()
            ):
                self.finish(
                    "aerial mapping completed with sufficient multi-height coverage"
                )
                return
            if self.coverage_pass < self.maximum_coverage_passes:
                if abs(odom.pose.pose.position.z - floor_height) <= 0.12:
                    self.restart_coverage_pass()
                else:
                    self.start_local_landing(
                        odom, "aerial route exhausted before scan coverage target"
                    )
                return
            self.finish(
                "aerial mapping stopped: scan coverage target was not reached",
                success=False,
            )
            return

        waypoint = self.waypoints[self.waypoint_index]
        self.commit_waypoint_target(waypoint)
        if waypoint["mode"] == "landing":
            distance_home = math.hypot(
                waypoint["x"] - odom.pose.pose.position.x,
                waypoint["y"] - odom.pose.pose.position.y,
            )
            if distance_home > self.landing_xy_tolerance:
                if self.information_returning and self.start_local_landing(
                    odom, "verified return route became blocked"
                ):
                    return
                self.start_information_return(odom)
                return
        position_reached = self.waypoint_position_reached(waypoint, odom)
        if not position_reached and (
            not self.waypoint_has_3d_clearance(waypoint)
            or not self.segment_has_3d_clearance(odom, waypoint)
        ):
            if self.replan_blocked_segment(odom, waypoint):
                return
            if self.skip_to_reachable_waypoint(
                odom, "aerial segment blocked after map update"
            ):
                return
            if self.rebuild_remaining_route_in_flight(
                odom, "aerial segment blocked after map update"
            ):
                return
            if self.information_returning:
                self.start_local_landing(
                    odom, "verified return segment became blocked"
                )
            elif not self.defer_aerial_return(
                odom, "aerial segment blocked after map update"
            ):
                self.start_information_return(odom)
            return
        if waypoint["z"] > odom.pose.pose.position.z + 0.05:
            if self.ceiling_clearance() < self.minimum_ceiling_clearance:
                if self.skip_optional_high_scan(waypoint):
                    self.waypoint_index += 1
                    self.waypoint_started = rospy.Time.now()
                    self.reached_since = None
                    self.waypoint_progress_signature = None
                    self.status_pub.publish(
                        "optional high scan skipped because upper ToF clearance is insufficient"
                    )
                    return
                waypoint["z"] = odom.pose.pose.position.z
                self.status_pub.publish("ceiling clearance limited aerial altitude")
        self.publish_waypoint(waypoint)
        now = rospy.Time.now()
        if self.waypoint_reached(waypoint, odom):
            if self.reached_since is None:
                self.reached_since = now
            required_dwell = self.dwell_time if waypoint["scan"] else rospy.Duration(0.08)
            if now - self.reached_since >= required_dwell:
                information_saturated = self.record_scan_information_gain(waypoint)
                if information_saturated and self.handle_information_saturation(odom):
                    return
                if self.start_next_layer_route(odom, waypoint):
                    return
                self.waypoint_index += 1
                self.waypoint_started = now
                self.reached_since = None
        else:
            self.reached_since = None

        if self.waypoint_stalled(waypoint, odom, now):
            if self.replan_blocked_segment(odom, waypoint):
                return
            if self.skip_to_reachable_waypoint(
                odom, "aerial waypoint timed out"
            ):
                return
            if self.rebuild_remaining_route_in_flight(
                odom, "aerial waypoint timed out"
            ):
                return
            if self.information_returning:
                self.start_local_landing(
                    odom, "verified return waypoint timed out"
                )
            elif not self.defer_aerial_return(odom, "aerial waypoint timed out"):
                self.start_information_return(odom)
            return
        elif (
            waypoint["scan"]
            and math.hypot(
                waypoint["x"] - odom.pose.pose.position.x,
                waypoint["y"] - odom.pose.pose.position.y,
            ) <= self.position_tolerance
            and abs(waypoint["z"] - odom.pose.pose.position.z)
            <= self.altitude_tolerance
            and now - self.waypoint_started >= self.scan_rotation_timeout
        ):
            information_saturated = self.record_scan_information_gain(waypoint)
            if information_saturated and self.handle_information_saturation(odom):
                return
            if self.start_next_layer_route(odom, waypoint):
                return
            self.waypoint_index += 1
            self.waypoint_started = now
            self.reached_since = None
        else:
            self.status_pub.publish(
                "aerial mapping waypoint %d/%d altitude=%.2f gain=%d predicted=%d anchors=%s committed=%s skipped=%d replans=%d rebuilds=%d"
                % (
                    self.waypoint_index + 1,
                    len(self.waypoints),
                    waypoint["z"],
                    self.last_information_gain,
                    waypoint.get("predicted_gain", 0),
                    "/".join(
                        "%d:%d/%d"
                        % (
                            index + 1,
                            len(self.completed_scan_anchors.get(index, ())),
                            self.required_scan_anchors.get(index, 0),
                        )
                        for index in range(len(self.flight_altitudes))
                    ),
                    self.committed_anchor_key,
                    self.skipped_scan_waypoints,
                    self.replanned_segments,
                    self.route_rebuilds,
                )
            )


def main():
    rospy.init_node("aerial_viewpoint_tsp_explorer")
    AerialMappingManager()
    rospy.spin()


if __name__ == "__main__":
    main()
