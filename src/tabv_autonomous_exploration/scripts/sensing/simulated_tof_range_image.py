#!/usr/bin/env python3
"""把 Gazebo 块状激光转换成与实机一致的 30x40 径向距离图。"""

import math

import numpy as np
import rospy
from sensor_msgs.msg import Image, PointCloud


def point_to_range_pixel(
    x,
    y,
    z,
    width,
    height,
    horizontal_fov,
    vertical_fov,
):
    """返回点对应的距离图像素；第 0 行代表视场最上方。"""
    if not all(math.isfinite(value) for value in (x, y, z)):
        return None
    distance = math.sqrt(x * x + y * y + z * z)
    if distance <= 0.0:
        return None
    horizontal = math.atan2(y, x)
    vertical = math.atan2(z, math.hypot(x, y))
    half_horizontal = 0.5 * horizontal_fov
    half_vertical = 0.5 * vertical_fov
    if (
        horizontal < -half_horizontal
        or horizontal > half_horizontal
        or vertical < -half_vertical
        or vertical > half_vertical
    ):
        return None
    column = int(
        round((horizontal + half_horizontal) * (width - 1) / horizontal_fov)
    )
    # ROS Image 以左上角为原点，所以向上的射线放在较小的行号。
    row = int(round((half_vertical - vertical) * (height - 1) / vertical_fov))
    if not (0 <= row < height and 0 <= column < width):
        return None
    return row, column, distance


class PointCloudToTofRangeImage:
    def __init__(self):
        self.input_topic = rospy.get_param("~input_topic", "/block_laser_3d")
        self.output_topic = rospy.get_param(
            "~output_topic", "/tof3d/range_image"
        )
        self.width = max(2, int(rospy.get_param("~width", 40)))
        self.height = max(2, int(rospy.get_param("~height", 30)))
        self.horizontal_fov = math.radians(
            float(rospy.get_param("~horizontal_fov_deg", 60.0))
        )
        self.vertical_fov = math.radians(
            float(rospy.get_param("~vertical_fov_deg", 60.0))
        )
        self.range_min = float(rospy.get_param("~range_min", 0.15))
        self.range_max = float(rospy.get_param("~range_max", 10.0))
        self.publisher = rospy.Publisher(self.output_topic, Image, queue_size=1)
        rospy.Subscriber(
            self.input_topic, PointCloud, self.callback, queue_size=1
        )

    def callback(self, message):
        ranges = np.full((self.height, self.width), np.nan, dtype=np.float32)
        for point in message.points:
            pixel = point_to_range_pixel(
                point.x,
                point.y,
                point.z,
                self.width,
                self.height,
                self.horizontal_fov,
                self.vertical_fov,
            )
            if pixel is None:
                continue
            row, column, distance = pixel
            if distance < self.range_min or distance > self.range_max:
                continue
            current = ranges[row, column]
            if not math.isfinite(float(current)) or distance < current:
                ranges[row, column] = distance

        output = Image()
        output.header = message.header
        output.height = self.height
        output.width = self.width
        output.encoding = "32FC1"
        output.is_bigendian = False
        output.step = self.width * 4
        output.data = ranges.astype("<f4", copy=False).tobytes()
        self.publisher.publish(output)


def main():
    rospy.init_node("simulated_tof_range_image")
    PointCloudToTofRangeImage()
    rospy.spin()


if __name__ == "__main__":
    main()
