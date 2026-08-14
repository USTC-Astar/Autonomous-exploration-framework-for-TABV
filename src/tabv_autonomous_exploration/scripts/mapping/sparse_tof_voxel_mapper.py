#!/usr/bin/env python3
import json
import math
import os
import threading
from bisect import bisect_left, bisect_right

import numpy as np
import rospy
import sensor_msgs.point_cloud2 as point_cloud2
import tf2_ros
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool, Header, String
from std_srvs.srv import Trigger, TriggerResponse


def rotate_vector(quaternion, point):
    qx, qy, qz, qw = quaternion
    px, py, pz = point
    tx = 2.0 * (qy * pz - qz * py)
    ty = 2.0 * (qz * px - qx * pz)
    tz = 2.0 * (qx * py - qy * px)
    return (
        px + qw * tx + qy * tz - qz * ty,
        py + qw * ty + qz * tx - qx * tz,
        pz + qw * tz + qx * ty - qy * tx,
    )


def normalize_quaternion(quaternion):
    norm = math.sqrt(sum(value * value for value in quaternion))
    if norm <= 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    return tuple(value / norm for value in quaternion)


def multiply_quaternions(left, right):
    left_x, left_y, left_z, left_w = left
    right_x, right_y, right_z, right_w = right
    return normalize_quaternion(
        (
            left_w * right_x + left_x * right_w + left_y * right_z - left_z * right_y,
            left_w * right_y - left_x * right_z + left_y * right_w + left_z * right_x,
            left_w * right_z + left_x * right_y - left_y * right_x + left_z * right_w,
            left_w * right_w - left_x * right_x - left_y * right_y - left_z * right_z,
        )
    )


def interpolate_quaternion(left, right, ratio):
    left = normalize_quaternion(left)
    right = normalize_quaternion(right)
    # 四元数 q 与 -q 表示同一姿态；统一半球后插值可避免姿态绕远路。
    if sum(left[index] * right[index] for index in range(4)) < 0.0:
        right = tuple(-value for value in right)
    return normalize_quaternion(
        tuple(
            left[index] + ratio * (right[index] - left[index])
            for index in range(4)
        )
    )


def dilate_mask_2d(mask, radius):
    """不依赖 SciPy 的小半径二维膨胀，用于给墙脚保留地面补全安全带。"""
    values = np.asarray(mask, dtype=np.bool_)
    radius = max(0, int(radius))
    if radius <= 0 or not np.any(values):
        return values.copy()
    height, width = values.shape
    padded = np.pad(values, ((radius, radius), (radius, radius)), mode="constant")
    result = np.zeros_like(values)
    for offset_x in range(2 * radius + 1):
        for offset_y in range(2 * radius + 1):
            result |= padded[
                offset_x : offset_x + height,
                offset_y : offset_y + width,
            ]
    return result


def complete_floor_support_knn(
    confident_floor,
    observed_area,
    blocked_area,
    excluded_area,
    neighbor_radius,
    minimum_neighbors,
    iterations,
):
    """用局部近邻补齐被稀疏 ToF 漏掉、且被真实地面包围的小孔。

    候选必须已经被射线观察、远离障碍和楼梯禁区，并在相对两侧都有可信地面，
    因此只闭合内部裂缝，不会从房间边缘向未知区无限生长。
    """
    completed = np.asarray(confident_floor, dtype=np.bool_).copy()
    observed = np.asarray(observed_area, dtype=np.bool_)
    blocked = np.asarray(blocked_area, dtype=np.bool_)
    excluded = np.asarray(excluded_area, dtype=np.bool_)
    radius = max(1, int(neighbor_radius))
    required = max(2, int(minimum_neighbors))
    height, width = completed.shape
    allowed = observed & ~blocked & ~excluded
    for _iteration in range(max(1, int(iterations))):
        padded = np.pad(
            completed,
            ((radius, radius), (radius, radius)),
            mode="constant",
        )
        support = np.zeros_like(completed, dtype=np.int16)
        left = np.zeros_like(completed)
        right = np.zeros_like(completed)
        lower = np.zeros_like(completed)
        upper = np.zeros_like(completed)
        for delta_x in range(-radius, radius + 1):
            for delta_y in range(-radius, radius + 1):
                if delta_x == 0 and delta_y == 0:
                    continue
                shifted = padded[
                    radius + delta_x : radius + delta_x + height,
                    radius + delta_y : radius + delta_y + width,
                ]
                support += shifted.astype(np.int16)
                if delta_x < 0:
                    left |= shifted
                elif delta_x > 0:
                    right |= shifted
                if delta_y < 0:
                    lower |= shifted
                elif delta_y > 0:
                    upper |= shifted
        surrounded = (left & right) | (lower & upper)
        additions = (
            allowed
            & ~completed
            & surrounded
            & (support >= required)
        )
        if not np.any(additions):
            break
        completed |= additions
    return completed


class SelfVoxelMapper:
    def __init__(self):
        self.fixed_frame = rospy.get_param("~fixed_frame", "odom")
        self.input_topic = rospy.get_param("~input_topic", "/points2")
        self.dynamic_input_topic = rospy.get_param(
            "~dynamic_input_topic", "/semantic/dynamic_points"
        )
        self.resolution = float(rospy.get_param("~resolution", 0.12))
        self.origin = np.array(
            [
                float(rospy.get_param("~origin_x", -1.2)),
                float(rospy.get_param("~origin_y", -1.2)),
                float(rospy.get_param("~origin_z", -0.10)),
            ],
            dtype=np.float64,
        )
        self.size = np.array(
            [
                float(rospy.get_param("~width", 7.0)),
                float(rospy.get_param("~height", 6.0)),
                float(rospy.get_param("~depth", 2.8)),
            ],
            dtype=np.float64,
        )
        self.shape = tuple(int(math.ceil(value / self.resolution)) for value in self.size)
        self.hit_increment = int(rospy.get_param("~hit_increment", 3))
        self.miss_decrement = int(rospy.get_param("~miss_decrement", 1))
        self.occupied_threshold = int(rospy.get_param("~occupied_threshold", 4))
        self.minimum_hit_frames = max(
            1, int(rospy.get_param("~minimum_hit_frames", 3))
        )
        self.occupied_neighbor_radius = max(
            0, int(rospy.get_param("~occupied_neighbor_radius", 1))
        )
        self.minimum_occupied_neighbors = max(
            0, int(rospy.get_param("~minimum_occupied_neighbors", 2))
        )
        self.occupied_filter_iterations = max(
            1, int(rospy.get_param("~occupied_filter_iterations", 2))
        )
        self.persistent_score_threshold = max(
            self.occupied_threshold,
            int(rospy.get_param("~persistent_score_threshold", 10)),
        )
        self.persistent_hit_frames = max(
            self.minimum_hit_frames,
            int(rospy.get_param("~persistent_hit_frames", 6)),
        )
        self.persistent_occupied_neighbors = max(
            0, int(rospy.get_param("~persistent_occupied_neighbors", 1))
        )
        self.surface_gap_fill_cells = max(
            0, int(rospy.get_param("~surface_gap_fill_cells", 0))
        )
        self.free_threshold = int(rospy.get_param("~free_threshold", -2))
        self.minimum_score = int(rospy.get_param("~minimum_score", -8))
        self.maximum_score = int(rospy.get_param("~maximum_score", 12))
        self.decay_interval_frames = max(
            0, int(rospy.get_param("~decay_interval_frames", 5))
        )
        self.stale_hit_frames = max(
            1, int(rospy.get_param("~stale_hit_frames", 25))
        )
        self.decay_decrement = max(
            1, int(rospy.get_param("~decay_decrement", 1))
        )
        # 动态障碍层只服务于短时安全感知，不参与全局前沿和永久几何。
        # 人或宠物离开后应恢复为“已观测自由空间”，不能重新变成未知区域。
        self.dynamic_hit_increment = max(
            1, int(rospy.get_param("~dynamic_hit_increment", 5))
        )
        self.dynamic_miss_decrement = max(
            1, int(rospy.get_param("~dynamic_miss_decrement", 3))
        )
        self.dynamic_occupied_threshold = max(
            1, int(rospy.get_param("~dynamic_occupied_threshold", 4))
        )
        self.dynamic_minimum_hit_frames = max(
            1, int(rospy.get_param("~dynamic_minimum_hit_frames", 1))
        )
        self.dynamic_decay_interval_frames = max(
            1, int(rospy.get_param("~dynamic_decay_interval_frames", 2))
        )
        self.dynamic_stale_hit_frames = max(
            1, int(rospy.get_param("~dynamic_stale_hit_frames", 8))
        )
        self.dynamic_decay_decrement = max(
            1, int(rospy.get_param("~dynamic_decay_decrement", 4))
        )
        self.point_stride = max(1, int(rospy.get_param("~point_stride", 3)))
        self.minimum_cloud_period = rospy.Duration(
            max(0.0, float(rospy.get_param("~minimum_cloud_period", 0.0)))
        )
        self.ray_step = float(rospy.get_param("~ray_step", self.resolution * 1.15))
        self.max_range = float(rospy.get_param("~max_range", 5.85))
        self.ground_min_z = float(rospy.get_param("~ground_min_z", 0.03))
        self.ground_max_z = float(rospy.get_param("~ground_max_z", 0.42))
        self.ground_heights = [
            float(value) for value in rospy.get_param("~ground_heights", [0.0])
        ]
        self.floor_hit_tolerance = float(
            rospy.get_param("~floor_hit_tolerance", 0.14)
        )
        self.floor_completion_enabled = bool(
            rospy.get_param("~floor_completion_enabled", True)
        )
        self.floor_completion_min_hit_frames = max(
            1, int(rospy.get_param("~floor_completion_min_hit_frames", 2))
        )
        self.floor_completion_neighbor_radius = max(
            1,
            int(rospy.get_param("~floor_completion_neighbor_radius_cells", 3)),
        )
        self.floor_completion_min_neighbors = max(
            2, int(rospy.get_param("~floor_completion_min_neighbors", 5))
        )
        self.floor_completion_iterations = max(
            1, int(rospy.get_param("~floor_completion_iterations", 2))
        )
        self.floor_completion_obstacle_clearance = max(
            0,
            int(
                rospy.get_param(
                    "~floor_completion_obstacle_clearance_cells", 1
                )
            ),
        )
        self.floor_completion_stair_exclusion_radius = max(
            0.0,
            float(
                rospy.get_param(
                    "~floor_completion_stair_exclusion_radius", 0.85
                )
            ),
        )
        self.publish_default_projection = bool(
            rospy.get_param("~publish_default_projection", True)
        )
        self.publish_period = float(rospy.get_param("~publish_period", 0.8))
        self.save_path = os.path.expanduser(
            rospy.get_param("~save_path", "~/.ros/cat_tabv/self_voxel_map.npz")
        )
        self.odom_topic = rospy.get_param("~odom_topic", "/odom")
        self.base_frame = rospy.get_param("~base_frame", "base_footprint")
        self.tf_cache_seconds = max(
            15.0, float(rospy.get_param("~tf_cache_seconds", 90.0))
        )
        self.tf_lookup_timeout = max(
            0.0, float(rospy.get_param("~tf_lookup_timeout", 0.03))
        )
        self.tf_fallback_max_age = max(
            0.0, float(rospy.get_param("~tf_fallback_max_age", 0.40))
        )
        self.odom_history_seconds = max(
            5.0, float(rospy.get_param("~odom_history_seconds", 120.0))
        )

        self.lock = threading.RLock()
        self.scores = np.zeros(self.shape, dtype=np.int8)
        self.observed = np.zeros(self.shape, dtype=np.bool_)
        self.floor_observed = np.zeros(self.shape, dtype=np.bool_)
        self.floor_hit_frames = np.zeros(self.shape, dtype=np.uint8)
        self.hit_frames = np.zeros(self.shape, dtype=np.uint8)
        self.last_hit_frame = np.zeros(self.shape, dtype=np.uint32)
        self.dynamic_scores = np.zeros(self.shape, dtype=np.int8)
        self.dynamic_hit_frames = np.zeros(self.shape, dtype=np.uint8)
        self.dynamic_last_hit_frame = np.zeros(self.shape, dtype=np.uint32)
        self.frames = 0
        self.integrated_points = 0
        self.integrated_dynamic_points = 0
        self.last_cloud_stamp = rospy.Time(0)
        self.last_dynamic_cloud_stamp = rospy.Time(0)
        self.tf_exact_frames = 0
        self.tf_odom_frames = 0
        self.tf_latest_frames = 0
        self.tf_dropped_frames = 0
        self.pose_lock = threading.RLock()
        self.odom_stamps = []
        self.odom_poses = []
        self.sensor_extrinsics = {}
        self.registered_stair_hints = {}

        self.tf_buffer = tf2_ros.Buffer(
            cache_time=rospy.Duration(self.tf_cache_seconds)
        )
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.occupied_pub = rospy.Publisher(
            "/self_map/occupied_voxels", PointCloud2, queue_size=1, latch=True
        )
        self.static_occupied_pub = rospy.Publisher(
            "/self_map/static_occupied_voxels",
            PointCloud2,
            queue_size=1,
            latch=True,
        )
        self.dynamic_occupied_pub = rospy.Publisher(
            "/self_map/dynamic_obstacle_voxels",
            PointCloud2,
            queue_size=1,
            latch=True,
        )
        self.surface_pub = rospy.Publisher(
            "/self_map/surface_voxels", PointCloud2, queue_size=1, latch=True
        )
        self.free_pub = rospy.Publisher(
            "/self_map/free_voxels", PointCloud2, queue_size=1, latch=True
        )
        self.floor_pub = rospy.Publisher(
            "/self_map/floor_voxels", PointCloud2, queue_size=1, latch=True
        )
        self.measured_floor_pub = rospy.Publisher(
            "/self_map/measured_floor_voxels",
            PointCloud2,
            queue_size=1,
            latch=True,
        )
        self.inferred_floor_pub = rospy.Publisher(
            "/self_map/inferred_floor_voxels",
            PointCloud2,
            queue_size=1,
            latch=True,
        )
        self.projected_pub = rospy.Publisher(
            "/self_map/projected_map", OccupancyGrid, queue_size=1, latch=True
        )
        self.floor_projected_pubs = [
            rospy.Publisher(
                "/self_map/projected_map_floor%d" % floor_index,
                OccupancyGrid,
                queue_size=1,
                latch=True,
            )
            for floor_index in range(len(self.ground_heights))
        ]
        self.coverage_projected_pub = rospy.Publisher(
            "/self_map/coverage_map", OccupancyGrid, queue_size=1, latch=True
        )
        self.floor_coverage_projected_pubs = [
            rospy.Publisher(
                "/self_map/coverage_map_floor%d" % floor_index,
                OccupancyGrid,
                queue_size=1,
                latch=True,
            )
            for floor_index in range(len(self.ground_heights))
        ]
        self.stats_pub = rospy.Publisher(
            "/self_map/status", String, queue_size=1, latch=True
        )
        rospy.Subscriber(self.input_topic, PointCloud2, self.cloud_callback, queue_size=1)
        if self.dynamic_input_topic:
            rospy.Subscriber(
                self.dynamic_input_topic,
                PointCloud2,
                self.dynamic_cloud_callback,
                queue_size=1,
            )
        rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback, queue_size=100)
        rospy.Subscriber(
            rospy.get_param(
                "~registered_stair_hint_topic",
                "/duplex_mapping/registered_stair_hint",
            ),
            String,
            self.registered_stair_hint_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param("~completion_topic", "/hybrid_mapping/completed"),
            Bool,
            self.completion_callback,
            queue_size=1,
        )
        rospy.Service("/self_map/save", Trigger, self.save_callback)
        rospy.Timer(rospy.Duration(self.publish_period), self.publish_callback)

    def index(self, point):
        return self.index_xyz(float(point[0]), float(point[1]), float(point[2]))

    def index_xyz(self, point_x, point_y, point_z):
        index_x = int(math.floor((point_x - self.origin[0]) / self.resolution))
        index_y = int(math.floor((point_y - self.origin[1]) / self.resolution))
        index_z = int(math.floor((point_z - self.origin[2]) / self.resolution))
        if not (
            0 <= index_x < self.shape[0]
            and 0 <= index_y < self.shape[1]
            and 0 <= index_z < self.shape[2]
        ):
            return None
        return index_x, index_y, index_z

    def center(self, index):
        return self.origin + (np.asarray(index, dtype=np.float64) + 0.5) * self.resolution

    def floor_index_for_endpoint(self, endpoint):
        if not self.ground_heights:
            return None
        floor_index = min(
            range(len(self.ground_heights)),
            key=lambda index: abs(endpoint[2] - self.ground_heights[index]),
        )
        if abs(endpoint[2] - self.ground_heights[floor_index]) > self.floor_hit_tolerance:
            return None
        return floor_index

    def update_ray(
        self,
        origin,
        endpoint,
        endpoint_hits=None,
        frame_id=None,
        dynamic_endpoint=False,
    ):
        origin_x, origin_y, origin_z = (float(value) for value in origin)
        endpoint_x, endpoint_y, endpoint_z = (float(value) for value in endpoint)
        delta_x = endpoint_x - origin_x
        delta_y = endpoint_y - origin_y
        delta_z = endpoint_z - origin_z
        distance = math.sqrt(
            delta_x * delta_x + delta_y * delta_y + delta_z * delta_z
        )
        if distance < self.resolution or distance > self.max_range:
            return False
        inverse_distance = 1.0 / distance
        direction_x = delta_x * inverse_distance
        direction_y = delta_y * inverse_distance
        direction_z = delta_z * inverse_distance
        endpoint_index = self.index_xyz(endpoint_x, endpoint_y, endpoint_z)
        if endpoint_index is None:
            return False
        new_endpoint_hit = endpoint_hits is None or endpoint_index not in endpoint_hits
        if endpoint_hits is not None:
            endpoint_hits.add(endpoint_index)
        free_distance = max(0.0, distance - 0.75 * self.resolution)
        steps = int(free_distance / self.ray_step)
        visited = set()
        for step in range(1, steps + 1):
            ray_distance = min(free_distance, step * self.ray_step)
            cell = self.index_xyz(
                origin_x + direction_x * ray_distance,
                origin_y + direction_y * ray_distance,
                origin_z + direction_z * ray_distance,
            )
            if cell is None or cell == endpoint_index or cell in visited:
                continue
            visited.add(cell)
            self.observed[cell] = True
            self.scores[cell] = max(
                self.minimum_score, int(self.scores[cell]) - self.miss_decrement
            )
            self.dynamic_scores[cell] = max(
                0,
                int(self.dynamic_scores[cell]) - self.dynamic_miss_decrement,
            )
        self.observed[endpoint_index] = True
        if (
            self.floor_index_for_endpoint(endpoint) is not None
            and not dynamic_endpoint
        ):
            self.floor_observed[endpoint_index] = True
            if new_endpoint_hit:
                self.floor_hit_frames[endpoint_index] = min(
                    255, int(self.floor_hit_frames[endpoint_index]) + 1
                )
                self.scores[endpoint_index] = max(
                    self.minimum_score,
                    int(self.scores[endpoint_index]) - self.miss_decrement,
                )
                self.dynamic_scores[endpoint_index] = max(
                    0,
                    int(self.dynamic_scores[endpoint_index])
                    - self.dynamic_miss_decrement,
                )
        elif new_endpoint_hit and dynamic_endpoint:
            # 语义框可能略大于真实轮廓，因此动态命中不能反向清除已经稳定的墙体。
            # 它只写入快速衰减层，局部避障仍会立即看到这个端点。
            self.dynamic_scores[endpoint_index] = min(
                self.maximum_score,
                int(self.dynamic_scores[endpoint_index])
                + self.dynamic_hit_increment,
            )
            self.dynamic_hit_frames[endpoint_index] = min(
                255, int(self.dynamic_hit_frames[endpoint_index]) + 1
            )
            self.dynamic_last_hit_frame[endpoint_index] = max(
                1, int(self.frames + 1 if frame_id is None else frame_id)
            )
        elif new_endpoint_hit:
            self.scores[endpoint_index] = min(
                self.maximum_score, int(self.scores[endpoint_index]) + self.hit_increment
            )
            self.hit_frames[endpoint_index] = min(
                255, int(self.hit_frames[endpoint_index]) + 1
            )
            self.last_hit_frame[endpoint_index] = max(
                1, int(self.frames + 1 if frame_id is None else frame_id)
            )
            self.dynamic_scores[endpoint_index] = max(
                0,
                int(self.dynamic_scores[endpoint_index])
                - self.dynamic_miss_decrement,
            )
        return True

    def apply_temporal_decay(self, current_frame):
        if (
            self.decay_interval_frames > 0
            and current_frame % self.decay_interval_frames == 0
        ):
            age = current_frame - self.last_hit_frame.astype(np.int64)
            persistent = (
                (self.scores >= self.persistent_score_threshold)
                & (self.hit_frames >= self.persistent_hit_frames)
            )
            stale = (
                self.observed
                & ~self.floor_observed
                & (self.scores > 0)
                & (self.last_hit_frame > 0)
                & (age >= self.stale_hit_frames)
                & ~persistent
            )
            if np.any(stale):
                self.scores[stale] = np.maximum(
                    0, self.scores[stale].astype(np.int16) - self.decay_decrement
                ).astype(np.int8)
                self.hit_frames[stale] = np.maximum(
                    0, self.hit_frames[stale].astype(np.int16) - 1
                ).astype(np.uint8)

        if current_frame % self.dynamic_decay_interval_frames == 0:
            dynamic_age = (
                current_frame - self.dynamic_last_hit_frame.astype(np.int64)
            )
            dynamic_stale = (
                (self.dynamic_scores > 0)
                & (self.dynamic_last_hit_frame > 0)
                & (dynamic_age >= self.dynamic_stale_hit_frames)
            )
            if np.any(dynamic_stale):
                self.dynamic_scores[dynamic_stale] = np.maximum(
                    0,
                    self.dynamic_scores[dynamic_stale].astype(np.int16)
                    - self.dynamic_decay_decrement,
                ).astype(np.int8)
                self.dynamic_hit_frames[dynamic_stale] = np.maximum(
                    0,
                    self.dynamic_hit_frames[dynamic_stale].astype(np.int16) - 1,
                ).astype(np.uint8)

    @staticmethod
    def neighborhood_support(mask, radius):
        if radius <= 0:
            return np.zeros(mask.shape, dtype=np.int32)
        values = mask.astype(np.uint8)
        padded = np.pad(values, ((radius, radius),) * 3, mode="constant")
        integral = np.pad(padded, ((1, 0),) * 3, mode="constant")
        integral = integral.cumsum(axis=0, dtype=np.int32)
        integral = integral.cumsum(axis=1, dtype=np.int32)
        integral = integral.cumsum(axis=2, dtype=np.int32)
        width = 2 * radius + 1
        neighborhood = (
            integral[width:, width:, width:]
            - integral[:-width, width:, width:]
            - integral[width:, :-width, width:]
            - integral[width:, width:, :-width]
            + integral[:-width, :-width, width:]
            + integral[:-width, width:, :-width]
            + integral[width:, :-width, :-width]
            - integral[:-width, :-width, :-width]
        )
        return neighborhood - values.astype(np.int32)

    def filtered_occupied_mask(self, scores, observed, floor_observed, hit_frames):
        candidate = (
            observed
            & ~floor_observed
            & (scores >= self.occupied_threshold)
            & (hit_frames >= self.minimum_hit_frames)
        )
        if self.minimum_occupied_neighbors <= 0 or not np.any(candidate):
            return candidate
        filtered = candidate
        for _iteration in range(self.occupied_filter_iterations):
            support = self.neighborhood_support(
                filtered, self.occupied_neighbor_radius
            )
            persistent = (
                (scores >= self.persistent_score_threshold)
                & (hit_frames >= self.persistent_hit_frames)
                & (support >= self.persistent_occupied_neighbors)
            )
            next_filtered = filtered & (
                (support >= self.minimum_occupied_neighbors) | persistent
            )
            if np.array_equal(next_filtered, filtered):
                break
            filtered = next_filtered
        return filtered

    @staticmethod
    def surface_mask(occupied):
        if not np.any(occupied):
            return occupied.copy()
        interior = occupied.copy()
        interior[1:, :, :] &= occupied[:-1, :, :]
        interior[:-1, :, :] &= occupied[1:, :, :]
        interior[:, 1:, :] &= occupied[:, :-1, :]
        interior[:, :-1, :] &= occupied[:, 1:, :]
        interior[:, :, 1:] &= occupied[:, :, :-1]
        interior[:, :, :-1] &= occupied[:, :, 1:]
        interior[0, :, :] = False
        interior[-1, :, :] = False
        interior[:, 0, :] = False
        interior[:, -1, :] = False
        interior[:, :, 0] = False
        interior[:, :, -1] = False
        return occupied & ~interior

    @staticmethod
    def fill_small_surface_gaps(occupied, maximum_gap_cells):
        """补齐同一轴线上被稀疏 ToF 漏掉的短小表面间隙。"""
        maximum_gap_cells = max(0, int(maximum_gap_cells))
        if maximum_gap_cells <= 0 or not np.any(occupied):
            return occupied.copy()
        completed = occupied.copy()
        source = occupied
        for axis in range(3):
            axis_size = source.shape[axis]
            for gap in range(1, maximum_gap_cells + 1):
                span = gap + 1
                if axis_size <= span:
                    continue
                before = [slice(None)] * 3
                after = [slice(None)] * 3
                before[axis] = slice(0, axis_size - span)
                after[axis] = slice(span, axis_size)
                bridge = source[tuple(before)] & source[tuple(after)]
                if not np.any(bridge):
                    continue
                for offset in range(1, span):
                    target = [slice(None)] * 3
                    target[axis] = slice(offset, axis_size - span + offset)
                    completed_view = completed[tuple(target)]
                    completed_view |= bridge
        return completed

    def registered_stair_hint_callback(self, message):
        """记录楼梯区域，地面补全不能把入口、台阶或楼板开口抹成平地。"""
        try:
            hint = json.loads(message.data)
            floor_index = int(hint.get("registered_floor", 0))
            x = float(hint["x"])
            y = float(hint["y"])
            confidence = float(hint.get("confidence", 0.0))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return
        if (
            not math.isfinite(x)
            or not math.isfinite(y)
            or not math.isfinite(confidence)
            or not 0 <= floor_index < len(self.ground_heights)
        ):
            return
        with self.lock:
            self.registered_stair_hints[floor_index] = (x, y, confidence)

    def z_slice(self, minimum_z, maximum_z):
        low = max(
            0,
            int(math.floor((float(minimum_z) - self.origin[2]) / self.resolution)),
        )
        high = min(
            self.shape[2],
            int(math.ceil((float(maximum_z) - self.origin[2]) / self.resolution))
            + 1,
        )
        return low, max(low, high)

    def floor_completion_exclusion_mask(self, floor_index):
        excluded = np.zeros(self.shape[:2], dtype=np.bool_)
        if self.floor_completion_stair_exclusion_radius <= 0.0:
            return excluded
        with self.lock:
            hint = self.registered_stair_hints.get(int(floor_index))
        if hint is None:
            return excluded
        x_values = self.origin[0] + (
            np.arange(self.shape[0], dtype=np.float64) + 0.5
        ) * self.resolution
        y_values = self.origin[1] + (
            np.arange(self.shape[1], dtype=np.float64) + 0.5
        ) * self.resolution
        delta_x = x_values[:, None] - float(hint[0])
        delta_y = y_values[None, :] - float(hint[1])
        return (
            delta_x * delta_x + delta_y * delta_y
            <= self.floor_completion_stair_exclusion_radius ** 2
        )

    def completed_floor_layers(
        self, floor_observed, floor_hit_frames, observed, occupied
    ):
        """生成原始、推断和合并后的二维地面层，原始三维体素保持不变。"""
        layers = []
        for floor_index, ground_height in enumerate(self.ground_heights):
            floor_low, floor_high = self.z_slice(
                ground_height - self.floor_hit_tolerance,
                ground_height + self.floor_hit_tolerance,
            )
            obstacle_low, obstacle_high = self.z_slice(
                ground_height + self.ground_min_z,
                ground_height + self.ground_max_z,
            )
            measured = np.any(
                floor_observed[:, :, floor_low:floor_high], axis=2
            )
            hit_count = np.max(
                floor_hit_frames[:, :, floor_low:floor_high], axis=2
            )
            confident = measured & (
                hit_count >= self.floor_completion_min_hit_frames
            )
            observed_area = (
                np.any(observed[:, :, obstacle_low:obstacle_high], axis=2)
                | measured
            )
            obstacle = np.any(
                occupied[:, :, obstacle_low:obstacle_high], axis=2
            )
            blocked = dilate_mask_2d(
                obstacle, self.floor_completion_obstacle_clearance
            )
            excluded = self.floor_completion_exclusion_mask(floor_index)
            completed_confident = confident
            if self.floor_completion_enabled and np.any(confident):
                completed_confident = complete_floor_support_knn(
                    confident,
                    observed_area,
                    blocked,
                    excluded,
                    self.floor_completion_neighbor_radius,
                    self.floor_completion_min_neighbors,
                    self.floor_completion_iterations,
                )
            inferred = completed_confident & ~measured
            layers.append(
                {
                    "floor_index": floor_index,
                    "z": float(ground_height),
                    "measured": measured,
                    "inferred": inferred,
                    "completed": measured | inferred,
                }
            )
        return layers

    def floor_layer_points(self, layers, layer_name):
        points = []
        for layer in layers:
            indices = np.argwhere(layer[layer_name])
            if indices.size == 0:
                continue
            xy = self.origin[:2] + (
                indices.astype(np.float64) + 0.5
            ) * self.resolution
            points.extend(
                (float(point[0]), float(point[1]), float(layer["z"]))
                for point in xy
            )
        return points

    def floor_layers_to_volume(self, layers):
        volume = np.zeros(self.shape, dtype=np.bool_)
        for layer in layers:
            z_index = int(
                math.floor((float(layer["z"]) - self.origin[2]) / self.resolution)
            )
            if 0 <= z_index < self.shape[2]:
                volume[:, :, z_index] = layer["completed"]
        return volume

    def odom_callback(self, message):
        stamp = message.header.stamp
        if stamp == rospy.Time(0):
            return
        position = message.pose.pose.position
        orientation = message.pose.pose.orientation
        sample = (
            np.array([position.x, position.y, position.z], dtype=np.float64),
            normalize_quaternion(
                (orientation.x, orientation.y, orientation.z, orientation.w)
            ),
        )
        stamp_seconds = stamp.to_sec()
        with self.pose_lock:
            if self.odom_stamps and stamp_seconds < self.odom_stamps[-1]:
                # Gazebo 重置仿真时间后，旧轨迹不能参与新一轮点云插值。
                self.odom_stamps = []
                self.odom_poses = []
            self.odom_stamps.append(stamp_seconds)
            self.odom_poses.append(sample)
            cutoff = stamp_seconds - self.odom_history_seconds
            remove_count = bisect_left(self.odom_stamps, cutoff)
            if remove_count > 128:
                del self.odom_stamps[:remove_count]
                del self.odom_poses[:remove_count]

    def odom_pose_at(self, stamp):
        stamp_seconds = stamp.to_sec()
        with self.pose_lock:
            if not self.odom_stamps:
                return None
            right_index = bisect_right(self.odom_stamps, stamp_seconds)
            if right_index == 0:
                return None
            if right_index == len(self.odom_stamps):
                if abs(self.odom_stamps[-1] - stamp_seconds) <= 1e-6:
                    translation, quaternion = self.odom_poses[-1]
                    return translation.copy(), quaternion
                return None
            left_index = right_index - 1
            left_stamp = self.odom_stamps[left_index]
            right_stamp = self.odom_stamps[right_index]
            if right_stamp <= left_stamp + 1e-9:
                translation, quaternion = self.odom_poses[left_index]
                return translation.copy(), quaternion
            ratio = (stamp_seconds - left_stamp) / (right_stamp - left_stamp)
            left_translation, left_quaternion = self.odom_poses[left_index]
            right_translation, right_quaternion = self.odom_poses[right_index]
            translation = left_translation + ratio * (
                right_translation - left_translation
            )
            quaternion = interpolate_quaternion(
                left_quaternion, right_quaternion, ratio
            )
            return translation, quaternion

    def sensor_extrinsic(self, source_frame):
        if source_frame == self.base_frame:
            return np.zeros(3, dtype=np.float64), (0.0, 0.0, 0.0, 1.0)
        with self.pose_lock:
            cached = self.sensor_extrinsics.get(source_frame)
        if cached is not None:
            return cached
        try:
            transform = self.tf_buffer.lookup_transform(
                self.base_frame,
                source_frame,
                rospy.Time(0),
                rospy.Duration(self.tf_lookup_timeout),
            ).transform
        except Exception:
            return None
        extrinsic = (
            np.array(
                [
                    transform.translation.x,
                    transform.translation.y,
                    transform.translation.z,
                ],
                dtype=np.float64,
            ),
            normalize_quaternion(
                (
                    transform.rotation.x,
                    transform.rotation.y,
                    transform.rotation.z,
                    transform.rotation.w,
                )
            ),
        )
        with self.pose_lock:
            self.sensor_extrinsics[source_frame] = extrinsic
        return extrinsic

    def transform_from_odometry(self, stamp, source_frame):
        base_pose = self.odom_pose_at(stamp)
        extrinsic = self.sensor_extrinsic(source_frame)
        if base_pose is None or extrinsic is None:
            return None
        base_translation, base_quaternion = base_pose
        sensor_translation, sensor_quaternion = extrinsic
        translation = base_translation + np.asarray(
            rotate_vector(base_quaternion, sensor_translation), dtype=np.float64
        )
        quaternion = multiply_quaternions(base_quaternion, sensor_quaternion)
        return translation, quaternion

    def resolve_sensor_transform(self, stamp, source_frame):
        try:
            transform = self.tf_buffer.lookup_transform(
                self.fixed_frame,
                source_frame,
                stamp,
                rospy.Duration(self.tf_lookup_timeout),
            ).transform
            self.tf_exact_frames += 1
            return (
                np.array(
                    [
                        transform.translation.x,
                        transform.translation.y,
                        transform.translation.z,
                    ],
                    dtype=np.float64,
                ),
                normalize_quaternion(
                    (
                        transform.rotation.x,
                        transform.rotation.y,
                        transform.rotation.z,
                        transform.rotation.w,
                    )
                ),
            )
        except Exception as exact_error:
            # 点云处理落后于仿真时，里程计历史仍可恢复测量时刻姿态，避免整帧丢弃。
            odom_transform = self.transform_from_odometry(stamp, source_frame)
            if odom_transform is not None:
                self.tf_odom_frames += 1
                return odom_transform
            age = abs((rospy.Time.now() - stamp).to_sec())
            if age <= self.tf_fallback_max_age:
                try:
                    transform = self.tf_buffer.lookup_transform(
                        self.fixed_frame,
                        source_frame,
                        rospy.Time(0),
                        rospy.Duration(self.tf_lookup_timeout),
                    ).transform
                    self.tf_latest_frames += 1
                    return (
                        np.array(
                            [
                                transform.translation.x,
                                transform.translation.y,
                                transform.translation.z,
                            ],
                            dtype=np.float64,
                        ),
                        normalize_quaternion(
                            (
                                transform.rotation.x,
                                transform.rotation.y,
                                transform.rotation.z,
                                transform.rotation.w,
                            )
                        ),
                    )
                except Exception:
                    pass
            self.tf_dropped_frames += 1
            rospy.logwarn_throttle(
                3.0,
                "self voxel mapper waiting for synchronized pose: %s",
                exact_error,
            )
            return None

    def integrate_cloud(self, message, dynamic_endpoint=False):
        if int(message.width) * int(message.height) <= 0:
            return
        stamp = message.header.stamp
        if stamp == rospy.Time(0):
            stamp = rospy.Time.now()
        with self.lock:
            last_stamp = (
                self.last_dynamic_cloud_stamp
                if dynamic_endpoint
                else self.last_cloud_stamp
            )
            if (
                last_stamp != rospy.Time(0)
                and stamp >= last_stamp
                and stamp - last_stamp < self.minimum_cloud_period
            ):
                return
            if dynamic_endpoint:
                self.last_dynamic_cloud_stamp = stamp
            else:
                self.last_cloud_stamp = stamp
        source_frame = message.header.frame_id or "laser3d_link"
        resolved_transform = self.resolve_sensor_transform(stamp, source_frame)
        if resolved_transform is None:
            return
        translation, quaternion = resolved_transform
        integrated = 0
        with self.lock:
            frame_id = self.frames + 1
            endpoint_hits = set()
            for point_index, point in enumerate(
                point_cloud2.read_points(
                    message, field_names=("x", "y", "z"), skip_nans=True
                )
            ):
                if point_index % self.point_stride:
                    continue
                rotated = rotate_vector(quaternion, point)
                endpoint = translation + np.asarray(rotated, dtype=np.float64)
                if self.update_ray(
                    translation,
                    endpoint,
                    endpoint_hits=endpoint_hits,
                    frame_id=frame_id,
                    dynamic_endpoint=dynamic_endpoint,
                ):
                    integrated += 1
            self.frames = frame_id
            if dynamic_endpoint:
                self.integrated_dynamic_points += integrated
            else:
                self.integrated_points += integrated
            self.apply_temporal_decay(frame_id)

    def cloud_callback(self, message):
        self.integrate_cloud(message, dynamic_endpoint=False)

    def dynamic_cloud_callback(self, message):
        self.integrate_cloud(message, dynamic_endpoint=True)

    def cloud_points(self, mask):
        indices = np.argwhere(mask)
        if indices.size == 0:
            return []
        centers = self.origin + (indices.astype(np.float64) + 0.5) * self.resolution
        return centers.tolist()

    def projected_map(self, stamp, occupied, free, floor_observed, floor_index=0):
        message = OccupancyGrid()
        message.header.stamp = stamp
        message.header.frame_id = self.fixed_frame
        message.info.resolution = self.resolution
        message.info.width = self.shape[0]
        message.info.height = self.shape[1]
        message.info.origin.position.x = float(self.origin[0])
        message.info.origin.position.y = float(self.origin[1])
        message.info.origin.position.z = self.ground_heights[floor_index]
        message.info.origin.orientation.w = 1.0
        ground_height = self.ground_heights[floor_index]
        low = max(
            0,
            int(
                math.floor(
                    (ground_height + self.ground_min_z - self.origin[2])
                    / self.resolution
                )
            ),
        )
        high = min(
            self.shape[2],
            int(
                math.ceil(
                    (ground_height + self.ground_max_z - self.origin[2])
                    / self.resolution
                )
            )
            + 1,
        )
        occupied_xy = np.any(occupied[:, :, low:high], axis=2)
        free_xy = np.any(free[:, :, low:high], axis=2)
        floor_xy = np.any(floor_observed[:, :, low:high], axis=2)
        grid = np.full((self.shape[1], self.shape[0]), -1, dtype=np.int8)
        grid[(free_xy | floor_xy).T] = 0
        grid[occupied_xy.T] = 100
        message.data = grid.reshape(-1).tolist()
        return message

    def publish_callback(self, _event):
        if rospy.is_shutdown():
            return
        stamp = rospy.Time.now()
        with self.lock:
            scores = self.scores.copy()
            observed = self.observed.copy()
            floor_observed = self.floor_observed.copy()
            floor_hit_frames = self.floor_hit_frames.copy()
            hit_frames = self.hit_frames.copy()
            dynamic_scores = self.dynamic_scores.copy()
            dynamic_hit_frames = self.dynamic_hit_frames.copy()
            frames = self.frames
            integrated_points = self.integrated_points
            integrated_dynamic_points = self.integrated_dynamic_points
        occupied_candidates = (
            observed
            & ~floor_observed
            & (scores >= self.occupied_threshold)
            & (hit_frames >= self.minimum_hit_frames)
        )
        measured_occupied = self.filtered_occupied_mask(
            scores, observed, floor_observed, hit_frames
        )
        # 30x40 ToF 在远距离墙面上天然会留下 1~2 个体素的小孔。
        # 这里只连接两端都被真实命中的短间隙，不做膨胀，因此不会封死正常门洞或楼梯井。
        occupied = self.fill_small_surface_gaps(
            measured_occupied, self.surface_gap_fill_cells
        )
        floor_layers = self.completed_floor_layers(
            floor_observed,
            floor_hit_frames,
            observed,
            occupied,
        )
        completed_floor_volume = self.floor_layers_to_volume(floor_layers)
        measured_floor_points = self.floor_layer_points(
            floor_layers, "measured"
        )
        inferred_floor_points = self.floor_layer_points(
            floor_layers, "inferred"
        )
        completed_floor_points = self.floor_layer_points(
            floor_layers, "completed"
        )
        surface = self.surface_mask(occupied)
        free = observed & (scores <= self.free_threshold)
        dynamic_occupied = (
            observed
            & (dynamic_scores >= self.dynamic_occupied_threshold)
            & (dynamic_hit_frames >= self.dynamic_minimum_hit_frames)
            & ~occupied
        )
        # 覆盖层只回答“是否看过”，不会因为动态障碍消失或静态置信度衰减
        # 而重新变回未知。静态占据仍覆盖为 100，防止探索器穿墙。
        coverage_free = observed & ~occupied
        header = Header(stamp=stamp, frame_id=self.fixed_frame)
        try:
            occupied_cloud = point_cloud2.create_cloud_xyz32(
                header, self.cloud_points(occupied)
            )
            self.occupied_pub.publish(occupied_cloud)
            self.static_occupied_pub.publish(occupied_cloud)
            self.dynamic_occupied_pub.publish(
                point_cloud2.create_cloud_xyz32(
                    header, self.cloud_points(dynamic_occupied)
                )
            )
            self.surface_pub.publish(
                point_cloud2.create_cloud_xyz32(header, self.cloud_points(surface))
            )
            self.free_pub.publish(
                point_cloud2.create_cloud_xyz32(header, self.cloud_points(free))
            )
            self.floor_pub.publish(
                point_cloud2.create_cloud_xyz32(header, completed_floor_points)
            )
            self.measured_floor_pub.publish(
                point_cloud2.create_cloud_xyz32(header, measured_floor_points)
            )
            self.inferred_floor_pub.publish(
                point_cloud2.create_cloud_xyz32(header, inferred_floor_points)
            )
            floor_maps = [
                self.projected_map(
                    stamp,
                    occupied,
                    free,
                    completed_floor_volume,
                    floor_index=floor_index,
                )
                for floor_index in range(len(self.ground_heights))
            ]
            coverage_maps = [
                self.projected_map(
                    stamp,
                    occupied,
                    coverage_free,
                    completed_floor_volume,
                    floor_index=floor_index,
                )
                for floor_index in range(len(self.ground_heights))
            ]
            for publisher, floor_map in zip(self.floor_projected_pubs, floor_maps):
                publisher.publish(floor_map)
            for publisher, coverage_map in zip(
                self.floor_coverage_projected_pubs, coverage_maps
            ):
                publisher.publish(coverage_map)
            if floor_maps and self.publish_default_projection:
                self.projected_pub.publish(floor_maps[0])
            if coverage_maps and self.publish_default_projection:
                self.coverage_projected_pub.publish(coverage_maps[0])
            self.stats_pub.publish(
                json.dumps(
                    {
                        "frames": frames,
                        "integrated_points": integrated_points,
                        "integrated_dynamic_points": integrated_dynamic_points,
                        "occupied_voxels": int(np.count_nonzero(occupied)),
                        "measured_occupied_voxels": int(
                            np.count_nonzero(measured_occupied)
                        ),
                        "gap_filled_voxels": int(
                            np.count_nonzero(occupied & ~measured_occupied)
                        ),
                        "surface_voxels": int(np.count_nonzero(surface)),
                        "dynamic_obstacle_voxels": int(
                            np.count_nonzero(dynamic_occupied)
                        ),
                        "filtered_speckles": int(
                            np.count_nonzero(occupied_candidates)
                            - np.count_nonzero(measured_occupied)
                        ),
                        "free_voxels": int(np.count_nonzero(free)),
                        "floor_voxels": len(completed_floor_points),
                        "measured_floor_cells": len(measured_floor_points),
                        "inferred_floor_cells": len(inferred_floor_points),
                        "floors": len(self.ground_heights),
                        "known_fraction": round(
                            float(np.count_nonzero(observed)) / observed.size, 4
                        ),
                        "resolution": self.resolution,
                        "tf_exact_frames": self.tf_exact_frames,
                        "tf_odom_frames": self.tf_odom_frames,
                        "tf_latest_frames": self.tf_latest_frames,
                        "tf_dropped_frames": self.tf_dropped_frames,
                    },
                    separators=(",", ":"),
                )
            )
        except rospy.ROSException:
            if not rospy.is_shutdown():
                raise

    def save_callback(self, _request):
        return self.save_map()

    def completion_callback(self, message):
        if message.data:
            response = self.save_map()
            self.stats_pub.publish(
                json.dumps(
                    {"mapping_complete": True, "saved": response.success, "path": response.message},
                    separators=(",", ":"),
                )
            )

    def save_map(self):
        directory = os.path.dirname(self.save_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with self.lock:
            np.savez_compressed(
                self.save_path,
                scores=self.scores,
                observed=self.observed,
                floor_observed=self.floor_observed,
                floor_hit_frames=self.floor_hit_frames,
                hit_frames=self.hit_frames,
                last_hit_frame=self.last_hit_frame,
                dynamic_scores=self.dynamic_scores,
                dynamic_hit_frames=self.dynamic_hit_frames,
                dynamic_last_hit_frame=self.dynamic_last_hit_frame,
                origin=self.origin,
                resolution=np.array([self.resolution]),
                ground_heights=np.asarray(self.ground_heights, dtype=np.float64),
            )
        return TriggerResponse(success=True, message=self.save_path)


def main():
    rospy.init_node("sparse_tof_voxel_mapper")
    SelfVoxelMapper()
    rospy.spin()


if __name__ == "__main__":
    main()
