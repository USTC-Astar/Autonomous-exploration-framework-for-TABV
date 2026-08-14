#!/usr/bin/env python3
import math

import rospy
import sensor_msgs.point_cloud2 as point_cloud2
from sensor_msgs.msg import LaserScan, PointCloud2


class SparseTofToScan:
    def __init__(self):
        self.output_topic = rospy.get_param("~output_topic", "/scan")
        self.angle_min = rospy.get_param("~angle_min", -math.radians(30.0))
        self.angle_max = rospy.get_param("~angle_max", math.radians(30.0))
        self.bins = int(rospy.get_param("~bins", 120))
        self.range_min = rospy.get_param("~range_min", 0.18)
        self.range_max = rospy.get_param("~range_max", 8.0)
        self.scan_time = float(rospy.get_param("~scan_time", 0.05))
        self.min_z = rospy.get_param("~min_z", -0.12)
        self.max_z = rospy.get_param("~max_z", 0.28)
        self.interpolate_surfaces = rospy.get_param("~interpolate_surfaces", True)
        self.interpolation_max_range_gap = rospy.get_param("~interpolation_max_range_gap", 0.30)
        self.interpolation_max_angle_gap = rospy.get_param(
            "~interpolation_max_angle_gap", math.radians(3.2)
        )
        self.publisher = rospy.Publisher(self.output_topic, LaserScan, queue_size=2)
        rospy.Subscriber(rospy.get_param("~input_topic", "/points2"), PointCloud2, self.callback, queue_size=1)

    def callback(self, msg):
        scan = LaserScan()
        scan.header = msg.header
        scan.angle_min = self.angle_min
        scan.angle_max = self.angle_max
        scan.angle_increment = (self.angle_max - self.angle_min) / max(1, self.bins - 1)
        scan.time_increment = 0.0
        scan.scan_time = self.scan_time
        scan.range_min = self.range_min
        scan.range_max = self.range_max
        ranges = [float("inf")] * self.bins
        measured = {}
        for x, y, z in point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True):
            if z < self.min_z or z > self.max_z or x <= 0.0:
                continue
            distance = math.hypot(x, y)
            angle = math.atan2(y, x)
            if distance < self.range_min or distance > self.range_max or angle < self.angle_min or angle > self.angle_max:
                continue
            index = int(round((angle - self.angle_min) / scan.angle_increment))
            if 0 <= index < self.bins:
                measured[index] = min(measured.get(index, float("inf")), distance)
        for index, distance in measured.items():
            ranges[index] = distance
        if self.interpolate_surfaces:
            ordered = sorted(measured.items())
            for (left_index, left_range), (right_index, right_range) in zip(ordered[:-1], ordered[1:]):
                angle_gap = (right_index - left_index) * scan.angle_increment
                if (right_index - left_index <= 1 or
                        angle_gap > self.interpolation_max_angle_gap or
                        abs(right_range - left_range) > self.interpolation_max_range_gap):
                    continue
                span = float(right_index - left_index)
                for index in range(left_index + 1, right_index):
                    ratio = (index - left_index) / span
                    ranges[index] = left_range * (1.0 - ratio) + right_range * ratio
        scan.ranges = ranges
        self.publisher.publish(scan)


def main():
    rospy.init_node("tof_planar_scan_projection")
    SparseTofToScan()
    rospy.spin()


if __name__ == "__main__":
    main()
