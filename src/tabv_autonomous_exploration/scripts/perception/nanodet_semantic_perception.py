#!/usr/bin/env python3
"""用 NanoDet 将稀疏 ToF 分成静态/动态点，并发布楼梯视觉候选。

视觉只负责提出候选：楼梯框不会直接触发起飞。跨层规划器仍会检查 ToF 中的连续
上升支撑面、已观测自由体素、上下平台和顶部净空，避免神经网络误报造成危险动作。
"""

import json
import math
import os
import threading

import cv2
import numpy as np
import rospy
import sensor_msgs.point_cloud2 as point_cloud2
import tf2_ros
from cv_bridge import CvBridge
from tabv_autonomous_exploration.nanodet_onnx_runtime import (
    COCO_CLASS_NAMES,
    NanoDetOnnxDetector,
)
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Header, String


def normalize_quaternion(quaternion):
    norm = math.sqrt(sum(value * value for value in quaternion))
    if norm <= 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    return tuple(value / norm for value in quaternion)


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


def transform_point(translation, quaternion, point):
    rotated = rotate_vector(quaternion, point)
    return (
        rotated[0] + translation[0],
        rotated[1] + translation[1],
        rotated[2] + translation[2],
    )


def point_in_box(pixel_x, pixel_y, box, margin_ratio=0.0):
    x1, y1, x2, y2 = box
    margin_x = max(0.0, float(margin_ratio)) * (x2 - x1)
    margin_y = max(0.0, float(margin_ratio)) * (y2 - y1)
    return (
        x1 - margin_x <= pixel_x <= x2 + margin_x
        and y1 - margin_y <= pixel_y <= y2 + margin_y
    )


def labels_from_param(name, default):
    values = rospy.get_param(name, list(default))
    if isinstance(values, str):
        if values.strip().lower() == "coco":
            return tuple(str(value).lower() for value in COCO_CLASS_NAMES)
        values = [value.strip() for value in values.split(",") if value.strip()]
    return tuple(str(value).strip().lower() for value in values if str(value).strip())


def detections_for_role(detections, labels, minimum_confidence, enabled=True):
    """按用途和独立阈值筛选检测框。

    动态目标删除点云和楼梯候选提示的风险不同，不能共用模型的全局输出阈值：
    前者一旦误报会从静态地图中删掉整片墙面或台阶，后者还会经过 ToF 几何复核。
    因此这里保留较低的楼梯召回率阈值，同时允许动态过滤使用更保守的阈值或在
    确定没有人/宠物的仿真场景中完全关闭。
    """
    if not enabled:
        return []
    accepted_labels = {str(label).strip().lower() for label in labels}
    threshold = min(1.0, max(0.0, float(minimum_confidence)))
    return [
        item
        for item in detections
        if str(item.get("label", "")).strip().lower() in accepted_labels
        and float(item.get("score", 0.0)) + 1e-9 >= threshold
    ]


class SemanticScenePerception:
    def __init__(self):
        self.image_topic = rospy.get_param(
            "~image_topic", "/stereo/left/image_raw"
        )
        self.camera_info_topic = rospy.get_param(
            "~camera_info_topic", "/stereo/left/camera_info"
        )
        self.input_cloud_topic = rospy.get_param(
            "~input_cloud_topic", "/tof3d/points_unclassified"
        )
        self.static_cloud_topic = rospy.get_param(
            "~static_cloud_topic", "/points2"
        )
        self.dynamic_cloud_topic = rospy.get_param(
            "~dynamic_cloud_topic", "/semantic/dynamic_points"
        )
        self.fixed_frame = rospy.get_param("~fixed_frame", "odom")
        self.annotated_image_topic = rospy.get_param(
            "~annotated_image_topic", "/semantic/stair_detection_image"
        )
        self.camera_frame = rospy.get_param(
            "~camera_frame", "camera_optical_frame"
        )
        self.maximum_detection_age = rospy.Duration(
            max(0.05, float(rospy.get_param("~maximum_detection_age", 0.35)))
        )
        self.inference_period = rospy.Duration(
            1.0 / max(0.2, float(rospy.get_param("~inference_rate", 5.0)))
        )
        self.dynamic_box_margin = max(
            0.0, float(rospy.get_param("~dynamic_box_margin", 0.04))
        )
        self.stair_box_margin = max(
            0.0, float(rospy.get_param("~stair_box_margin", 0.08))
        )
        self.stair_minimum_points = max(
            1, int(rospy.get_param("~stair_minimum_points", 4))
        )
        self.model_required = bool(rospy.get_param("~model_required", False))
        self.dynamic_filter_enabled = bool(
            rospy.get_param("~dynamic_filter_enabled", True)
        )
        self.dynamic_min_confidence = min(
            1.0,
            max(0.0, float(rospy.get_param("~dynamic_min_confidence", 0.65))),
        )
        self.stair_min_confidence = min(
            1.0,
            max(0.0, float(rospy.get_param("~stair_min_confidence", 0.47))),
        )
        self.dynamic_labels = set(
            labels_from_param("~dynamic_labels", ("person", "cat", "dog"))
        )
        self.stair_labels = set(
            labels_from_param("~stair_labels", ("stair", "stairs", "staircase"))
        )
        self.class_names = labels_from_param("~class_names", COCO_CLASS_NAMES)

        input_size = rospy.get_param("~input_size", [320, 320])
        strides = rospy.get_param("~strides", [8, 16, 32, 64])
        model_path = os.path.expanduser(rospy.get_param("~model_path", "").strip())
        self.detector = None
        self.model_status = "pass_through_no_model"
        if model_path and os.path.isfile(model_path):
            try:
                self.detector = NanoDetOnnxDetector(
                    model_path,
                    self.class_names,
                    input_size=input_size,
                    strides=strides,
                    reg_max=int(rospy.get_param("~reg_max", 7)),
                    score_threshold=float(
                        rospy.get_param("~score_threshold", 0.35)
                    ),
                    nms_threshold=float(rospy.get_param("~nms_threshold", 0.50)),
                    threads=int(rospy.get_param("~opencv_threads", 2)),
                )
                self.model_status = "nanodet_onnx_ready"
            except Exception as error:
                self.model_status = "model_load_failed"
                if self.model_required:
                    raise
                rospy.logerr("NanoDet model load failed, using pass-through: %s", error)
        elif self.model_required:
            raise RuntimeError("NanoDet ONNX model does not exist: %s" % model_path)
        else:
            rospy.logwarn(
                "NanoDet model is not configured; semantic cloud remains pass-through. "
                "COCO weights filter person/cat/dog, while stairs require custom classes."
            )

        if self.detector is not None and not self.stair_labels.intersection(
            set(self.class_names)
        ):
            rospy.logwarn(
                "Current NanoDet class list has no stair class; dynamic filtering works, "
                "but stair visual hints will remain disabled."
            )

        self.lock = threading.RLock()
        self.bridge = CvBridge()
        self.camera_info = None
        self.latest_detections = []
        self.latest_detection_stamp = rospy.Time(0)
        self.latest_image_size = None
        self.last_inference_stamp = rospy.Time(0)
        self.last_inference_seconds = 0.0
        self.frames = 0
        self.dynamic_points = 0
        self.static_points = 0

        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(15.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.static_pub = rospy.Publisher(
            self.static_cloud_topic, PointCloud2, queue_size=1
        )
        self.dynamic_pub = rospy.Publisher(
            self.dynamic_cloud_topic, PointCloud2, queue_size=1
        )
        self.detections_pub = rospy.Publisher(
            "/semantic/detections", String, queue_size=1, latch=True
        )
        self.stair_hint_pub = rospy.Publisher(
            "/semantic/stair_hint", String, queue_size=1, latch=True
        )
        self.status_pub = rospy.Publisher(
            "/semantic/status", String, queue_size=1, latch=True
        )
        self.annotated_image_pub = rospy.Publisher(
            self.annotated_image_topic, Image, queue_size=1
        )

        rospy.Subscriber(
            self.camera_info_topic,
            CameraInfo,
            self.camera_info_callback,
            queue_size=1,
        )
        rospy.Subscriber(self.image_topic, Image, self.image_callback, queue_size=1)
        rospy.Subscriber(
            self.input_cloud_topic,
            PointCloud2,
            self.cloud_callback,
            queue_size=1,
        )
        rospy.Timer(rospy.Duration(1.0), self.status_callback)

    def camera_info_callback(self, message):
        with self.lock:
            self.camera_info = message
            if message.header.frame_id:
                self.camera_frame = message.header.frame_id

    def annotated_image(self, image, detections, elapsed):
        """绘制类别、置信度和推理耗时，直接供 RViz Image 面板显示。"""
        annotated = image.copy()
        stair_count = 0
        for detection in detections:
            label = str(detection.get("label", "object"))
            score = float(detection.get("score", 0.0))
            box = detection.get("bbox", (0.0, 0.0, 0.0, 0.0))
            x1, y1, x2, y2 = [int(round(float(value))) for value in box]
            normalized_label = label.strip().lower()
            if normalized_label in self.stair_labels:
                color = (40, 230, 70)
                thickness = 3
                stair_count += 1
            elif normalized_label in self.dynamic_labels:
                color = (30, 150, 255)
                thickness = 2
            else:
                color = (255, 190, 40)
                thickness = 2
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
            caption = "%s %.1f%%" % (label, 100.0 * score)
            (text_width, text_height), baseline = cv2.getTextSize(
                caption, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1
            )
            # 标签放在框下方，避免遮住楼梯顶部和台阶轮廓。检测框贴近画面
            # 底边时才退回框内底部，保证类别和置信度始终完整可见。
            label_height = text_height + baseline + 7
            text_top = y2 + 3
            if text_top + label_height >= annotated.shape[0]:
                text_top = max(29, y2 - label_height)
            text_bottom = min(
                annotated.shape[0] - 1, text_top + label_height
            )
            cv2.rectangle(
                annotated,
                (x1, text_top),
                (
                    min(annotated.shape[1] - 1, x1 + text_width + 8),
                    text_bottom,
                ),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                caption,
                (x1 + 4, min(text_bottom - baseline - 2, text_top + text_height + 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (15, 15, 15),
                1,
                cv2.LINE_AA,
            )

        banner = "NanoDet %.1f ms | stair boxes: %d | threshold: %.2f" % (
            1000.0 * float(elapsed),
            stair_count,
            self.stair_min_confidence,
        )
        cv2.rectangle(
            annotated,
            (0, 0),
            (annotated.shape[1] - 1, 28),
            (25, 25, 25),
            -1,
        )
        cv2.putText(
            annotated,
            banner,
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        return annotated

    def publish_annotated_image(self, image, detections, elapsed, header):
        """发布 RViz 可直接显示的 BGR 标注图。

        ROS Noetic 自带的 cv_bridge 在部分 OpenCV/Numpy 组合下会把 uint8
        三通道图像解析成未知类型并抛出 ``KeyError: 16``。这里显式填写
        sensor_msgs/Image，既绕开版本兼容问题，也保证 step 与连续内存一致。
        """
        annotated = np.ascontiguousarray(
            self.annotated_image(image, detections, elapsed), dtype=np.uint8
        )
        message = Image()
        message.header = header
        message.height = annotated.shape[0]
        message.width = annotated.shape[1]
        message.encoding = "bgr8"
        message.is_bigendian = 0
        message.step = annotated.shape[1] * 3
        message.data = annotated.tobytes()
        self.annotated_image_pub.publish(message)

    def image_callback(self, message):
        if self.detector is None:
            return
        stamp = message.header.stamp or rospy.Time.now()
        with self.lock:
            if (
                self.last_inference_stamp != rospy.Time(0)
                and stamp >= self.last_inference_stamp
                and stamp - self.last_inference_stamp < self.inference_period
            ):
                return
            self.last_inference_stamp = stamp
        try:
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
            detections, elapsed = self.detector.infer(image)
        except Exception as error:
            rospy.logerr_throttle(2.0, "NanoDet inference failed: %s", error)
            return
        # 检测状态属于安全与规划主链，必须先落盘；RViz 图像只是可视化旁路，
        # 即使显示端出现格式或传输错误，也不能中断动态点过滤和楼梯候选生成。
        with self.lock:
            self.latest_detections = detections
            self.latest_detection_stamp = stamp
            self.latest_image_size = (image.shape[1], image.shape[0])
            self.last_inference_seconds = elapsed
        self.detections_pub.publish(
            json.dumps(
                {
                    "stamp": round(stamp.to_sec(), 6),
                    "inference_ms": round(1000.0 * elapsed, 1),
                    "detections": detections,
                },
                separators=(",", ":"),
            )
        )
        try:
            self.publish_annotated_image(
                image, detections, elapsed, message.header
            )
        except Exception as error:
            # roslaunch 关闭发布器时可能恰好仍有一帧推理完成，这属于正常退出，
            # 不应显示成运行故障；仅在节点仍运行时报告真正的显示旁路异常。
            if not rospy.is_shutdown():
                rospy.logwarn_throttle(
                    2.0, "Annotated stair image publish failed: %s", error
                )

    @staticmethod
    def transform_values(transform):
        translation = transform.translation
        rotation = transform.rotation
        return (
            (translation.x, translation.y, translation.z),
            normalize_quaternion((rotation.x, rotation.y, rotation.z, rotation.w)),
        )

    def lookup_transform(self, target, source, stamp):
        transform = self.tf_buffer.lookup_transform(
            target, source, stamp, rospy.Duration(0.04)
        ).transform
        return self.transform_values(transform)

    def publish_split_clouds(self, message, static_points, dynamic_points):
        header = Header(stamp=message.header.stamp, frame_id=message.header.frame_id)
        self.static_pub.publish(
            point_cloud2.create_cloud_xyz32(header, static_points)
        )
        self.dynamic_pub.publish(
            point_cloud2.create_cloud_xyz32(header, dynamic_points)
        )

    def cloud_callback(self, message):
        stamp = message.header.stamp or rospy.Time.now()
        with self.lock:
            camera_info = self.camera_info
            detections = list(self.latest_detections)
            detection_stamp = self.latest_detection_stamp
            image_size = self.latest_image_size
        fresh = (
            detection_stamp != rospy.Time(0)
            and abs((stamp - detection_stamp).to_sec())
            <= self.maximum_detection_age.to_sec()
        )
        if not fresh:
            detections = []

        dynamic_detections = detections_for_role(
            detections,
            self.dynamic_labels,
            self.dynamic_min_confidence,
            enabled=self.dynamic_filter_enabled,
        )
        stair_detections = detections_for_role(
            detections,
            self.stair_labels,
            self.stair_min_confidence,
        )
        if camera_info is None or image_size is None or not (
            dynamic_detections or stair_detections
        ):
            # 无模型、无检测或检测过期时不阻塞建图，全部作为未知类别的静态候选。
            self.static_pub.publish(message)
            self.dynamic_pub.publish(
                point_cloud2.create_cloud_xyz32(
                    Header(stamp=message.header.stamp, frame_id=message.header.frame_id),
                    [],
                )
            )
            return

        source_frame = message.header.frame_id or "laser3d_link"
        try:
            camera_transform = self.lookup_transform(
                self.camera_frame, source_frame, stamp
            )
            fixed_transform = self.lookup_transform(self.fixed_frame, source_frame, stamp)
        except Exception as error:
            rospy.logwarn_throttle(
                2.0, "semantic point projection waiting for TF: %s", error
            )
            self.static_pub.publish(message)
            return

        fx = float(camera_info.K[0])
        fy = float(camera_info.K[4])
        cx = float(camera_info.K[2])
        cy = float(camera_info.K[5])
        if fx <= 0.0 or fy <= 0.0:
            self.static_pub.publish(message)
            return
        image_width, image_height = image_size
        static_points = []
        dynamic_points = []
        stair_points = {id(item): [] for item in stair_detections}
        camera_translation, camera_rotation = camera_transform
        fixed_translation, fixed_rotation = fixed_transform

        for point in point_cloud2.read_points(
            message, field_names=("x", "y", "z"), skip_nans=True
        ):
            point = (float(point[0]), float(point[1]), float(point[2]))
            camera_point = transform_point(
                camera_translation, camera_rotation, point
            )
            if camera_point[2] <= 1e-4:
                static_points.append(point)
                continue
            pixel_x = fx * camera_point[0] / camera_point[2] + cx
            pixel_y = fy * camera_point[1] / camera_point[2] + cy
            if not (0.0 <= pixel_x < image_width and 0.0 <= pixel_y < image_height):
                static_points.append(point)
                continue
            is_dynamic = any(
                point_in_box(
                    pixel_x, pixel_y, item["bbox"], self.dynamic_box_margin
                )
                for item in dynamic_detections
            )
            if is_dynamic:
                dynamic_points.append(point)
            else:
                static_points.append(point)
            for item in stair_detections:
                if point_in_box(
                    pixel_x, pixel_y, item["bbox"], self.stair_box_margin
                ):
                    stair_points[id(item)].append(
                        transform_point(fixed_translation, fixed_rotation, point)
                    )

        self.publish_split_clouds(message, static_points, dynamic_points)
        self.frames += 1
        self.static_points += len(static_points)
        self.dynamic_points += len(dynamic_points)

        stair_candidates = []
        for detection in stair_detections:
            points = stair_points[id(detection)]
            if len(points) < self.stair_minimum_points:
                continue
            values = np.asarray(points, dtype=np.float64)
            center = np.median(values, axis=0)
            # 楼梯靠近后往往超出相机视野，不能要求后续每个爬升阶段都重新看到
            # 完整检测框。首次稳定识别时把“观察位置指向楼梯中心”的方向登记下来；
            # 该方向只作为已经通过 ToF 几何复核后的续爬偏好，不能单独触发起飞。
            direction_x = float(center[0]) - float(fixed_translation[0])
            direction_y = float(center[1]) - float(fixed_translation[1])
            direction_norm = math.hypot(direction_x, direction_y)
            approach_yaw = None
            if direction_norm > 1e-6:
                direction_x /= direction_norm
                direction_y /= direction_norm
                approach_yaw = math.atan2(direction_y, direction_x)
            stair_candidates.append(
                {
                    "x": float(center[0]),
                    "y": float(center[1]),
                    "z": float(center[2]),
                    "confidence": float(detection["score"]),
                    "label": detection["label"],
                    "support_points": len(points),
                    "approach_direction_x": direction_x,
                    "approach_direction_y": direction_y,
                    "approach_yaw": approach_yaw,
                }
            )
        if stair_candidates:
            candidate = max(
                stair_candidates,
                key=lambda item: (item["confidence"], item["support_points"]),
            )
            candidate.update(
                {
                    "frame_id": self.fixed_frame,
                    "stamp": round(stamp.to_sec(), 6),
                }
            )
            self.stair_hint_pub.publish(
                json.dumps(candidate, separators=(",", ":"))
            )

    def status_callback(self, _event):
        self.status_pub.publish(
            json.dumps(
                {
                    "model_status": self.model_status,
                    "class_count": len(self.class_names),
                    "stair_class_available": self.detector is not None and bool(
                        self.stair_labels.intersection(set(self.class_names))
                    ),
                    "dynamic_filter_enabled": self.dynamic_filter_enabled,
                    "dynamic_min_confidence": self.dynamic_min_confidence,
                    "stair_min_confidence": self.stair_min_confidence,
                    "inference_ms": round(1000.0 * self.last_inference_seconds, 1),
                    "split_frames": self.frames,
                    "static_points": self.static_points,
                    "dynamic_points": self.dynamic_points,
                },
                separators=(",", ":"),
            )
        )


def main():
    rospy.init_node("nanodet_semantic_perception")
    SemanticScenePerception()
    rospy.spin()


if __name__ == "__main__":
    main()
