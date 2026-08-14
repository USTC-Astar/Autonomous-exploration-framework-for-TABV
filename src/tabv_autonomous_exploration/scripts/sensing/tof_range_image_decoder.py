#!/usr/bin/env python3
"""把 32FC1 径向 ToF 距离图转换成轻量、组织形式的 PointCloud2。"""

import copy
import math

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import Image, PointCloud2, PointField


def radial_range_to_xyz(distance, horizontal_angle, vertical_angle):
    """沿射线真实距离转机器人坐标，x 前、y 左、z 上。"""
    cos_vertical = math.cos(vertical_angle)
    return (
        distance * cos_vertical * math.cos(horizontal_angle),
        distance * cos_vertical * math.sin(horizontal_angle),
        distance * math.sin(vertical_angle),
    )


def adaptive_neighbor_distance(
    distance, horizontal_step, vertical_step, base_distance, scale
):
    """远处射线天然更稀疏，邻域阈值必须随距离和角分辨率增长。"""
    angular_step = max(abs(horizontal_step), abs(vertical_step))
    return max(base_distance, scale * distance * math.tan(angular_step))


def required_spatial_neighbors(
    distance,
    minimum_neighbors,
    far_minimum_neighbors,
    far_distance,
):
    """远距离单点更容易是多径噪声，建图支路要求至少两个相邻射线支持。"""
    if distance >= far_distance:
        return max(int(minimum_neighbors), int(far_minimum_neighbors))
    return max(0, int(minimum_neighbors))


def decode_32fc1(message):
    """按 Image.step 和端序读取 32FC1，避免假设每行没有填充字节。"""
    if message.encoding != "32FC1":
        raise ValueError("expected 32FC1, got %s" % message.encoding)
    if message.step < message.width * 4 or message.step % 4:
        raise ValueError("invalid 32FC1 row step: %d" % message.step)
    dtype = np.dtype(">f4" if message.is_bigendian else "<f4")
    row_values = message.step // 4
    expected_values = row_values * message.height
    values = np.frombuffer(message.data, dtype=dtype, count=expected_values)
    if values.size != expected_values:
        raise ValueError("range image data is shorter than height * step")
    return values.reshape(message.height, row_values)[:, : message.width].astype(
        np.float32, copy=False
    )


def render_tof_return_image(
    ranges,
    raw_points,
    raw_valid,
    mapping_valid,
    filtered_valid,
    range_min,
    range_max,
    stamp_seconds,
    scale=12,
):
    """把单帧 30x40 回波渲染成稀疏三维点视图，并显示真实点数。

    这里展示的是每条射线换算后的 ``x/y/z`` 空间落点，而不是距离矩阵色块。
    红点与 ``/tof3d/points_raw`` 一一对应；过滤统计只写在标题中，避免让用户
    误以为过滤后的建图点就是传感器本帧实际发回的全部点。
    """
    width = 720
    height = 520
    header_height = 78
    canvas = np.full((height, width, 3), (10, 12, 15), dtype=np.uint8)
    canvas[:header_height, :] = (24, 27, 31)
    center_x = width // 2
    base_y = height - 34
    valid_points = np.asarray(raw_points, dtype=np.float32)[raw_valid]
    valid_distances = np.asarray(ranges, dtype=np.float32)[raw_valid]
    # 固定按 10 m 显示会把室内 0.5–2 m 的回波挤成传感器旁的一小团。采用
    # 98% 分位自适应量程既能铺开近距离结构，也不会被单个远距多径点拉坏比例。
    visual_range = max(1.5, float(range_min) * 2.0)
    if valid_distances.size:
        visual_range = max(
            visual_range,
            1.10 * float(np.percentile(valid_distances, 98.0)),
        )
    visual_range = min(max(1.0, float(range_max)), visual_range)
    pixels_per_meter = min(
        (width - 70) / (1.85 * visual_range),
        (height - header_height - 45) / (0.95 * visual_range),
    )

    def project(point):
        # 轻微等轴投影：屏幕横向主要表示左右，纵向同时保留高度与前向深度。
        x_value, y_value, z_value = (float(value) for value in point)
        screen_x = center_x + (-y_value + 0.20 * x_value) * pixels_per_meter
        screen_y = base_y - (z_value + 0.34 * x_value) * pixels_per_meter
        return int(round(screen_x)), int(round(screen_y))

    # 先画暗色地面距离网格，让点云的方向和远近可读，但不抢红色回波的对比度。
    lateral_limit = visual_range * math.tan(math.radians(30.0))
    grid_color = (43, 47, 52)
    for forward in np.linspace(0.0, visual_range, 6):
        left = project((forward, lateral_limit, 0.0))
        right = project((forward, -lateral_limit, 0.0))
        cv2.line(canvas, left, right, grid_color, 1, cv2.LINE_AA)
    for lateral in np.linspace(-lateral_limit, lateral_limit, 7):
        near = project((0.0, lateral, 0.0))
        far = project((visual_range, lateral, 0.0))
        cv2.line(canvas, near, far, grid_color, 1, cv2.LINE_AA)

    # 远点先画、近点后画，稠密表面重叠时近处回波不会被远处点覆盖。
    draw_order = np.argsort(valid_distances)[::-1]
    point_radius = max(1, min(3, int(scale) // 6))
    for point_index in draw_order:
        screen_x, screen_y = project(valid_points[point_index])
        if not (0 <= screen_x < width and header_height <= screen_y < height):
            continue
        distance_ratio = min(
            1.0,
            max(
                0.0,
                (float(valid_distances[point_index]) - float(range_min))
                / max(1e-6, float(range_max) - float(range_min)),
            ),
        )
        brightness = int(round(255.0 - 85.0 * distance_ratio))
        cv2.circle(
            canvas,
            (screen_x, screen_y),
            point_radius,
            (32, 42, brightness),
            -1,
            cv2.LINE_AA,
        )

    origin = project((0.0, 0.0, 0.0))
    cv2.circle(canvas, origin, 4, (235, 235, 235), -1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "SENSOR",
        (origin[0] + 8, origin[1] - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (190, 195, 200),
        1,
        cv2.LINE_AA,
    )

    total = int(ranges.size)
    valid_count = int(np.count_nonzero(raw_valid))
    mapping_count = int(np.count_nonzero(mapping_valid))
    filtered_count = int(np.count_nonzero(filtered_valid))
    percentage = 100.0 * valid_count / max(1, total)
    if valid_count:
        minimum = float(np.min(ranges[raw_valid]))
        maximum = float(np.max(ranges[raw_valid]))
        range_text = "RANGE %.2f - %.2f m" % (minimum, maximum)
    else:
        range_text = "RANGE --"

    cv2.putText(
        canvas,
        "RAW 3D RETURNS %d / %d  (%.1f%%)" % (valid_count, total, percentage),
        (14, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (70, 90, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "MAPPING %d   FILTERED %d   %s" % (
            mapping_count,
            filtered_count,
            range_text,
        ),
        (14, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.53,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )
    right_text = "30x40   STAMP %.3f s" % float(stamp_seconds)
    right_size = cv2.getTextSize(
        right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.47, 1
    )[0]
    cv2.putText(
        canvas,
        right_text,
        (max(14, canvas.shape[1] - right_size[0] - 14), 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (175, 180, 185),
        1,
        cv2.LINE_AA,
    )
    return np.ascontiguousarray(canvas)


class TofRangeImageToPointCloud:
    def __init__(self):
        self.input_topic = rospy.get_param(
            "~input_topic", "/tof3d/range_image"
        )
        self.raw_output_topic = rospy.get_param(
            "~raw_output_topic", "/tof3d/points_raw"
        )
        self.filtered_output_topic = rospy.get_param(
            "~filtered_output_topic", "/tof3d/points_filtered"
        )
        self.mapping_output_topic = rospy.get_param(
            "~mapping_output_topic", "/points2"
        )
        self.expected_width = max(2, int(rospy.get_param("~width", 40)))
        self.expected_height = max(2, int(rospy.get_param("~height", 30)))
        self.horizontal_fov = math.radians(
            float(rospy.get_param("~horizontal_fov_deg", 60.0))
        )
        self.vertical_fov = math.radians(
            float(rospy.get_param("~vertical_fov_deg", 60.0))
        )
        self.range_min = float(rospy.get_param("~range_min", 0.15))
        self.range_max = float(rospy.get_param("~range_max", 10.0))
        self.mapping_max_range = min(
            self.range_max,
            float(rospy.get_param("~mapping_max_range", 6.0)),
        )
        self.base_neighbor_distance = float(
            rospy.get_param("~base_neighbor_distance", 0.06)
        )
        self.neighbor_distance_scale = float(
            rospy.get_param("~neighbor_distance_scale", 1.65)
        )
        self.minimum_spatial_neighbors = max(
            0, int(rospy.get_param("~minimum_spatial_neighbors", 1))
        )
        self.far_minimum_spatial_neighbors = max(
            self.minimum_spatial_neighbors,
            int(rospy.get_param("~far_minimum_spatial_neighbors", 2)),
        )
        self.far_neighbor_distance = max(
            self.range_min,
            float(rospy.get_param("~far_neighbor_distance", 3.5)),
        )
        self.output_frame = rospy.get_param("~output_frame", "laser3d_link")
        self.visualization_output_topic = rospy.get_param(
            "~visualization_output_topic", "/tof3d/return_visualization"
        )
        self.visualization_scale = max(
            4, int(rospy.get_param("~visualization_scale", 12))
        )

        self.horizontal_angles = np.linspace(
            -0.5 * self.horizontal_fov,
            0.5 * self.horizontal_fov,
            self.expected_width,
            dtype=np.float64,
        )
        self.vertical_angles = np.linspace(
            0.5 * self.vertical_fov,
            -0.5 * self.vertical_fov,
            self.expected_height,
            dtype=np.float64,
        )
        self.horizontal_step = self.horizontal_fov / (self.expected_width - 1)
        self.vertical_step = self.vertical_fov / (self.expected_height - 1)
        self.directions = self.build_directions()

        self.raw_publisher = rospy.Publisher(
            self.raw_output_topic, PointCloud2, queue_size=1
        )
        self.filtered_publisher = rospy.Publisher(
            self.filtered_output_topic, PointCloud2, queue_size=1
        )
        self.mapping_publisher = rospy.Publisher(
            self.mapping_output_topic, PointCloud2, queue_size=1
        )
        self.visualization_publisher = rospy.Publisher(
            self.visualization_output_topic, Image, queue_size=1
        )
        rospy.Subscriber(self.input_topic, Image, self.callback, queue_size=1)

    def build_directions(self):
        directions = np.empty(
            (self.expected_height, self.expected_width, 3), dtype=np.float32
        )
        for row, vertical in enumerate(self.vertical_angles):
            for column, horizontal in enumerate(self.horizontal_angles):
                directions[row, column] = radial_range_to_xyz(
                    1.0, horizontal, vertical
                )
        return directions

    def valid_ranges(self, ranges, maximum):
        return np.isfinite(ranges) & (ranges >= self.range_min) & (ranges <= maximum)

    def spatial_filter(self, ranges, points, valid):
        if (
            self.minimum_spatial_neighbors <= 0
            and self.far_minimum_spatial_neighbors <= 0
        ):
            return valid.copy()
        filtered = np.zeros_like(valid)
        height, width = valid.shape
        for row in range(height):
            for column in range(width):
                if not valid[row, column]:
                    continue
                distance = float(ranges[row, column])
                threshold = adaptive_neighbor_distance(
                    distance,
                    self.horizontal_step,
                    self.vertical_step,
                    self.base_neighbor_distance,
                    self.neighbor_distance_scale,
                )
                required_neighbors = required_spatial_neighbors(
                    distance,
                    self.minimum_spatial_neighbors,
                    self.far_minimum_spatial_neighbors,
                    self.far_neighbor_distance,
                )
                if required_neighbors <= 0:
                    filtered[row, column] = True
                    continue
                neighbor_count = 0
                for row_delta in (-1, 0, 1):
                    for column_delta in (-1, 0, 1):
                        if row_delta == 0 and column_delta == 0:
                            continue
                        neighbor_row = row + row_delta
                        neighbor_column = column + column_delta
                        if not (
                            0 <= neighbor_row < height
                            and 0 <= neighbor_column < width
                            and valid[neighbor_row, neighbor_column]
                        ):
                            continue
                        delta = points[neighbor_row, neighbor_column] - points[row, column]
                        if float(np.linalg.norm(delta)) <= threshold:
                            neighbor_count += 1
                            if neighbor_count >= required_neighbors:
                                filtered[row, column] = True
                                break
                    if filtered[row, column]:
                        break
        return filtered

    @staticmethod
    def pointcloud_message(header, points):
        cloud = PointCloud2()
        cloud.header = header
        cloud.height = points.shape[0]
        cloud.width = points.shape[1]
        cloud.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        cloud.is_bigendian = False
        cloud.point_step = 12
        cloud.row_step = cloud.point_step * cloud.width
        cloud.is_dense = False
        cloud.data = points.astype("<f4", copy=False).tobytes()
        return cloud

    def callback(self, message):
        if (
            message.width != self.expected_width
            or message.height != self.expected_height
        ):
            rospy.logerr_throttle(
                2.0,
                "ToF range image must be %dx%d, got %dx%d",
                self.expected_width,
                self.expected_height,
                message.width,
                message.height,
            )
            return
        try:
            ranges = decode_32fc1(message)
        except ValueError as error:
            rospy.logerr_throttle(2.0, "Invalid ToF range image: %s", error)
            return

        raw_valid = self.valid_ranges(ranges, self.range_max)
        raw_points = self.directions * ranges[:, :, np.newaxis]
        raw_points[~raw_valid] = np.nan

        mapping_valid = self.valid_ranges(ranges, self.mapping_max_range)
        filtered_valid = self.spatial_filter(ranges, raw_points, mapping_valid)
        filtered_points = raw_points.copy()
        filtered_points[~filtered_valid] = np.nan

        header = copy.deepcopy(message.header)
        if self.output_frame:
            header.frame_id = self.output_frame
        raw_cloud = self.pointcloud_message(header, raw_points)
        filtered_cloud = self.pointcloud_message(header, filtered_points)
        self.raw_publisher.publish(raw_cloud)
        self.filtered_publisher.publish(filtered_cloud)
        self.mapping_publisher.publish(filtered_cloud)
        try:
            visualization = render_tof_return_image(
                ranges,
                raw_points,
                raw_valid,
                mapping_valid,
                filtered_valid,
                self.range_min,
                self.range_max,
                message.header.stamp.to_sec(),
                self.visualization_scale,
            )
            visualization_message = Image()
            visualization_message.header = copy.deepcopy(message.header)
            visualization_message.height = visualization.shape[0]
            visualization_message.width = visualization.shape[1]
            visualization_message.encoding = "bgr8"
            visualization_message.is_bigendian = False
            visualization_message.step = visualization.shape[1] * 3
            visualization_message.data = visualization.tobytes()
            self.visualization_publisher.publish(visualization_message)
        except Exception as error:
            # 回传窗口只是观测旁路，渲染异常不能中断点云和建图主链。
            rospy.logwarn_throttle(
                2.0, "3D ToF return visualization failed: %s", error
            )


def main():
    rospy.init_node("tof_range_image_decoder")
    TofRangeImageToPointCloud()
    rospy.spin()


if __name__ == "__main__":
    main()
