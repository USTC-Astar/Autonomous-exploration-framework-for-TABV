"""NanoDet-Plus ONNX 的轻量 CPU 推理与后处理。

这里不依赖 PyTorch，目的是让 ARM A76 只安装 OpenCV DNN 即可运行。官方 COCO
权重能识别人、猫和狗，但不包含楼梯；楼梯功能需要使用同一输出格式、且类别表包含
``stair``/``stairs``/``staircase`` 的自定义 NanoDet 权重。
"""

import math
import time

import cv2
import numpy as np


COCO_CLASS_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
)


def letterbox_image(image, input_size, fill_value=0):
    """等比例缩放并补边，返回图像和逆变换所需参数。"""
    input_width, input_height = (int(input_size[0]), int(input_size[1]))
    image_height, image_width = image.shape[:2]
    if image_width <= 0 or image_height <= 0:
        raise ValueError("empty image")
    scale = min(input_width / float(image_width), input_height / float(image_height))
    resized_width = max(1, int(round(image_width * scale)))
    resized_height = max(1, int(round(image_height * scale)))
    resized = cv2.resize(
        image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )
    pad_left = (input_width - resized_width) // 2
    pad_top = (input_height - resized_height) // 2
    canvas = np.full(
        (input_height, input_width, image.shape[2]), fill_value, dtype=image.dtype
    )
    canvas[
        pad_top : pad_top + resized_height,
        pad_left : pad_left + resized_width,
    ] = resized
    return canvas, scale, pad_left, pad_top


def _softmax(values, axis=-1):
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exponential = np.exp(shifted)
    return exponential / np.maximum(
        np.sum(exponential, axis=axis, keepdims=True), 1e-12
    )


def _sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def center_priors(input_size, strides):
    """生成 NanoDet 各特征层的中心先验 ``(cx, cy, stride)``。"""
    input_width, input_height = int(input_size[0]), int(input_size[1])
    priors = []
    for stride in strides:
        feature_width = int(math.ceil(input_width / float(stride)))
        feature_height = int(math.ceil(input_height / float(stride)))
        for row in range(feature_height):
            for column in range(feature_width):
                priors.append((column * stride, row * stride, stride))
    return np.asarray(priors, dtype=np.float32)


def normalize_prediction_shape(output, expected_channels):
    """兼容 OpenCV 对单输出/多输出以及 NCHW 转置的不同表现。"""
    if isinstance(output, (list, tuple)):
        arrays = []
        for value in output:
            array = np.squeeze(np.asarray(value, dtype=np.float32))
            if not array.size:
                continue
            if array.ndim == 1:
                array = array.reshape(1, -1)
            if array.ndim != 2:
                continue
            if array.shape[1] not in (6, expected_channels) and array.shape[0] in (
                6,
                expected_channels,
            ):
                array = array.T
            arrays.append(array)
        if not arrays:
            return np.empty((0, expected_channels), dtype=np.float32)
        compatible = [
            array
            for array in arrays
            if array.shape[1] in (6, expected_channels)
        ]
        if compatible and len({array.shape[1] for array in compatible}) == 1:
            return np.concatenate(compatible, axis=0)
        output = max(arrays, key=lambda value: value.size)
    prediction = np.asarray(output, dtype=np.float32)
    prediction = np.squeeze(prediction)
    if prediction.ndim == 1:
        prediction = prediction.reshape(1, -1)
    if prediction.ndim != 2:
        raise ValueError("unsupported NanoDet output shape: %r" % (prediction.shape,))
    if prediction.shape[1] not in (6, expected_channels) and prediction.shape[0] in (
        6,
        expected_channels,
    ):
        prediction = prediction.T
    return prediction


def classwise_nms(detections, iou_threshold):
    """对每个类别独立做非极大值抑制（Non-Maximum Suppression, NMS）。"""
    if not detections:
        return []
    kept = []
    class_ids = sorted({int(item[5]) for item in detections})
    for class_id in class_ids:
        class_items = np.asarray(
            [item for item in detections if int(item[5]) == class_id],
            dtype=np.float32,
        )
        order = np.argsort(-class_items[:, 4])
        while order.size:
            selected = int(order[0])
            kept.append(class_items[selected].tolist())
            if order.size == 1:
                break
            remaining = order[1:]
            x1 = np.maximum(class_items[selected, 0], class_items[remaining, 0])
            y1 = np.maximum(class_items[selected, 1], class_items[remaining, 1])
            x2 = np.minimum(class_items[selected, 2], class_items[remaining, 2])
            y2 = np.minimum(class_items[selected, 3], class_items[remaining, 3])
            intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
            selected_area = max(
                0.0,
                (class_items[selected, 2] - class_items[selected, 0])
                * (class_items[selected, 3] - class_items[selected, 1]),
            )
            remaining_area = np.maximum(
                0.0,
                (class_items[remaining, 2] - class_items[remaining, 0])
                * (class_items[remaining, 3] - class_items[remaining, 1]),
            )
            union = np.maximum(selected_area + remaining_area - intersection, 1e-9)
            order = remaining[intersection / union <= iou_threshold]
    return sorted(kept, key=lambda item: item[4], reverse=True)


def decode_nanodet_output(
    output,
    class_names,
    input_size=(320, 320),
    strides=(8, 16, 32, 64),
    reg_max=7,
    score_threshold=0.35,
    nms_threshold=0.50,
    scale=1.0,
    pad_left=0.0,
    pad_top=0.0,
    original_size=None,
):
    """把 NanoDet-Plus 原始分布回归输出还原为原图检测框。"""
    class_names = tuple(class_names)
    class_count = len(class_names)
    expected_channels = class_count + 4 * (int(reg_max) + 1)
    prediction = normalize_prediction_shape(output, expected_channels)
    if prediction.size == 0:
        return []

    decoded = []
    if prediction.shape[1] == 6:
        # 兼容已把解码和 NMS 导出到模型图中的 ONNX。
        for x1, y1, x2, y2, score, class_id in prediction:
            if score >= score_threshold and 0 <= int(class_id) < class_count:
                decoded.append([x1, y1, x2, y2, score, int(class_id)])
    else:
        if prediction.shape[1] != expected_channels:
            raise ValueError(
                "NanoDet output has %d channels, expected %d for %d classes"
                % (prediction.shape[1], expected_channels, class_count)
            )
        priors = center_priors(input_size, strides)
        if len(priors) != len(prediction):
            raise ValueError(
                "NanoDet output rows %d do not match priors %d; check input_size/strides"
                % (len(prediction), len(priors))
            )
        class_scores = prediction[:, :class_count]
        if np.min(class_scores) < 0.0 or np.max(class_scores) > 1.0:
            class_scores = _sigmoid(class_scores)
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(class_scores)), class_ids]
        selected_indices = np.flatnonzero(scores >= float(score_threshold))
        project = np.arange(int(reg_max) + 1, dtype=np.float32)
        for index in selected_indices:
            distribution = prediction[index, class_count:].reshape(4, reg_max + 1)
            distances = _softmax(distribution, axis=1).dot(project)
            center_x, center_y, stride = priors[index]
            left, top, right, bottom = distances * stride
            decoded.append(
                [
                    center_x - left,
                    center_y - top,
                    center_x + right,
                    center_y + bottom,
                    float(scores[index]),
                    int(class_ids[index]),
                ]
            )

    decoded = classwise_nms(decoded, float(nms_threshold))
    if original_size is None:
        original_size = input_size
    original_width, original_height = int(original_size[0]), int(original_size[1])
    inverse_scale = 1.0 / max(float(scale), 1e-9)
    results = []
    for x1, y1, x2, y2, score, class_id in decoded:
        x1 = np.clip((x1 - pad_left) * inverse_scale, 0.0, original_width - 1.0)
        y1 = np.clip((y1 - pad_top) * inverse_scale, 0.0, original_height - 1.0)
        x2 = np.clip((x2 - pad_left) * inverse_scale, 0.0, original_width - 1.0)
        y2 = np.clip((y2 - pad_top) * inverse_scale, 0.0, original_height - 1.0)
        if x2 <= x1 or y2 <= y1:
            continue
        results.append(
            {
                "bbox": (float(x1), float(y1), float(x2), float(y2)),
                "score": float(score),
                "class_id": int(class_id),
                "label": class_names[int(class_id)],
            }
        )
    return results


class NanoDetOnnxDetector:
    """用 OpenCV DNN 运行 NanoDet ONNX，适合无 GPU 的 ARM 板卡。"""

    def __init__(
        self,
        model_path,
        class_names,
        input_size=(320, 320),
        strides=(8, 16, 32, 64),
        reg_max=7,
        score_threshold=0.35,
        nms_threshold=0.50,
        threads=2,
    ):
        self.class_names = tuple(class_names)
        self.input_size = tuple(int(value) for value in input_size)
        self.strides = tuple(int(value) for value in strides)
        self.reg_max = int(reg_max)
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        cv2.setNumThreads(max(1, int(threads)))
        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def infer(self, bgr_image):
        prepared, scale, pad_left, pad_top = letterbox_image(
            bgr_image, self.input_size
        )
        normalized = prepared.astype(np.float32)
        normalized -= np.asarray((103.53, 116.28, 123.675), dtype=np.float32)
        normalized /= np.asarray((57.375, 57.12, 58.395), dtype=np.float32)
        blob = normalized.transpose(2, 0, 1)[None, ...]
        started = time.monotonic()
        self.net.setInput(blob)
        output_names = self.net.getUnconnectedOutLayersNames()
        output = self.net.forward(output_names) if output_names else self.net.forward()
        elapsed = time.monotonic() - started
        detections = decode_nanodet_output(
            output,
            self.class_names,
            input_size=self.input_size,
            strides=self.strides,
            reg_max=self.reg_max,
            score_threshold=self.score_threshold,
            nms_threshold=self.nms_threshold,
            scale=scale,
            pad_left=pad_left,
            pad_top=pad_top,
            original_size=(bgr_image.shape[1], bgr_image.shape[0]),
        )
        return detections, elapsed
