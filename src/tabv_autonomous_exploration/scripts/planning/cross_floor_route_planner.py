#!/usr/bin/env python3
import copy
import heapq
import json
import math
import threading

import rospy
import sensor_msgs.point_cloud2 as point_cloud2
import tf2_ros
from tabv_autonomous_exploration.observed_transition_corridor import (
    build_observed_free_voxels,
    coherent_ascent_profile_scores,
    coherent_linear_ascent_profile_scores,
    nearest_observed_voxel,
    search_observed_corridor,
    search_best_observed_probe,
    simplify_voxel_path,
    stairlike_corridor_profile,
    supported_probe_goals,
    terminal_ascent_probe_scores,
    verified_ascent_continuation_scores,
    voxel_center,
)
from geometry_msgs.msg import Point, PoseStamped, Quaternion
from nav_msgs.msg import OccupancyGrid, Path
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import Bool, Float32, Float32MultiArray, Int32MultiArray, String
from visualization_msgs.msg import Marker, MarkerArray


GROUND = 0
AIR = 1


class PlanningCancelled(Exception):
    """规划已被新一代任务或墙钟超时取消。"""


def planning_deadline_exceeded(start_seconds, now_seconds, timeout_seconds):
    """纯函数形式的规划截止时间判断，便于无 ROS 环境做契约测试。"""
    return (
        float(timeout_seconds) > 0.0
        and float(now_seconds) - float(start_seconds)
        >= float(timeout_seconds)
    )


def upper_platform_support_observed(
    odom_z,
    upper_floor_z,
    down_ranges,
    height_tolerance,
    maximum_down_range,
):
    """判断机器人是否已经到达上层平台，而不是仍悬在楼梯中段。

    高度接近目标楼层只能说明“飞到了这个高度”，下视 ToF 的近距离实体支撑才
    说明脚下确实有平台。两项同时满足，才能锁定上层落点并禁止原路返航。
    """
    if odom_z is None:
        return False
    try:
        if abs(float(odom_z) - float(upper_floor_z)) > max(
            0.0, float(height_tolerance)
        ):
            return False
        valid_ranges = sorted(
            float(value)
            for value in (down_ranges or ())
            if math.isfinite(float(value)) and float(value) > 0.0
        )
    except (TypeError, ValueError):
        return False
    if not valid_ranges:
        return False
    middle = len(valid_ranges) // 2
    median_range = (
        valid_ranges[middle]
        if len(valid_ranges) % 2
        else 0.5 * (valid_ranges[middle - 1] + valid_ranges[middle])
    )
    return median_range <= max(0.0, float(maximum_down_range))


def upper_floor_rescue_allowed(
    pose_z,
    start_floor_z,
    target_floor_z,
    completed_probe_stages,
    minimum_probe_stages,
    trusted_corridor,
    height_margin,
    completed_rescues,
    rescue_limit,
):
    """判断是否已进入只能优先向上补证、不能立即返航的楼顶承诺区。

    这里不使用楼梯坐标先验。只有机器人已经沿实时观测走廊完成多段真实爬升，
    并且高度接近目标楼层时才启用；纯视觉误检、第一段试探和远离楼顶的失败仍按
    原安全路线撤回。重试次数有硬上限，避免在没有上层出口时永久悬停。
    """
    try:
        pose_value = float(pose_z)
        start_value = float(start_floor_z)
        target_value = float(target_floor_z)
    except (TypeError, ValueError):
        return False
    if not all(math.isfinite(value) for value in (pose_value, start_value, target_value)):
        return False
    if target_value <= start_value + 0.20:
        return False
    if not trusted_corridor:
        return False
    if int(completed_probe_stages) < max(1, int(minimum_probe_stages)):
        return False
    if int(completed_rescues) >= max(0, int(rescue_limit)):
        return False
    return pose_value >= target_value - max(0.0, float(height_margin))


def terminal_probe_search_radius(
    normal_radius, rescue_radius, upper_floor_rescue_active
):
    """楼顶承诺区使用更大的平台候选半径，普通楼梯保持严格局部搜索。"""
    normal = max(0.0, float(normal_radius))
    rescue = max(normal, float(rescue_radius))
    return rescue if upper_floor_rescue_active else normal


def landing_support_patch_is_interior(
    support_points,
    x,
    y,
    minimum_points,
    minimum_quadrants,
    minimum_points_per_quadrant,
    maximum_centroid_bias,
):
    """判断候选落点周围是否存在足够宽且近似居中的真实承载面。

    小半径支撑只适合判断普通地面栅格。楼梯开口旁边的楼板边缘可能在 24 cm
    邻域内恰好落入四个象限，却仍有大部分机体悬在开口上方。最终落点额外使用
    更大的真实测量邻域：点数、象限覆盖和质心偏差必须同时通过，效果相当于要求
    机器人四周都看到连续地板，而不是只用一侧楼板边缘“凑数”。
    """
    valid_points = []
    try:
        center_x = float(x)
        center_y = float(y)
        for point in support_points or ():
            point_x = float(point[0])
            point_y = float(point[1])
            if math.isfinite(point_x) and math.isfinite(point_y):
                valid_points.append((point_x, point_y))
    except (TypeError, ValueError, IndexError):
        return False
    if len(valid_points) < max(1, int(minimum_points)):
        return False

    quadrant_counts = {}
    for point_x, point_y in valid_points:
        quadrant = (point_x >= center_x, point_y >= center_y)
        quadrant_counts[quadrant] = quadrant_counts.get(quadrant, 0) + 1
    if len(quadrant_counts) < max(1, int(minimum_quadrants)):
        return False
    if min(quadrant_counts.values(), default=0) < max(
        1, int(minimum_points_per_quadrant)
    ):
        return False

    centroid_x = sum(point[0] for point in valid_points) / len(valid_points)
    centroid_y = sum(point[1] for point in valid_points) / len(valid_points)
    return math.hypot(centroid_x - center_x, centroid_y - center_y) <= max(
        0.0, float(maximum_centroid_bias)
    )


def visual_direction_commitment_allowed(
    airborne_start,
    direction_commitment_enabled,
    completed_probe_stages,
    turn_commitment_minimum_stages,
):
    """入口视觉方向只在折返发生前有效。

    折返楼梯完成多段真实爬升后，入口相机看到的方向已经指向旧楼梯跑。此时必须
    改由当前 ToF 支撑和全周扫描决定下一步，不能继续沿旧方向盲目升高。
    """
    return bool(
        airborne_start
        and direction_commitment_enabled
        and int(completed_probe_stages)
        < max(1, int(turn_commitment_minimum_stages))
    )


def independent_candidate_observation(
    previous_pose,
    current_pose,
    minimum_translation,
    minimum_yaw_change,
):
    """判断两次楼梯观测是否来自不同视角。

    位姿格式为 ``(x, y, yaw)``。仅仅由定时器在原地重复触发规划不会增加证据；
    小车需要移动一段距离，或原地转到明显不同的朝向，才算一次独立观测。
    """
    if previous_pose is None:
        return True
    translation = math.hypot(
        float(current_pose[0]) - float(previous_pose[0]),
        float(current_pose[1]) - float(previous_pose[1]),
    )
    yaw_delta = float(current_pose[2]) - float(previous_pose[2])
    yaw_change = abs(math.atan2(math.sin(yaw_delta), math.cos(yaw_delta)))
    return (
        translation + 1e-9 >= max(0.0, float(minimum_translation))
        or yaw_change + 1e-9 >= max(0.0, float(minimum_yaw_change))
    )


def stair_confirmation_scan_target_yaw(
    current_yaw,
    yaw_step,
    base_yaw=None,
    return_to_base=False,
):
    """生成下一次楼梯确认朝向；视觉否决后回到最初证据朝向。"""
    yaw = (
        float(base_yaw)
        if return_to_base and base_yaw is not None
        else float(current_yaw) + float(yaw_step)
    )
    return math.atan2(math.sin(yaw), math.cos(yaw))


def transition_visual_recheck_action(
    reject_without_visual,
    visual_confirmed,
    pending_recheck,
    source,
    x,
    y,
    matching_radius,
):
    """决定达到视觉否决门槛后的两阶段复核动作。

    扫描过程中相机可能已经转到楼梯背面。此时直接把候选加入黑名单，会让
    机器人回到楼梯正面后也没有机会使用刚恢复的 NanoDet 框。因此第一次达到
    门槛只请求“回正复核”；只有回正重规划后仍无视觉证据，才最终否决。
    """
    matches_pending = False
    if pending_recheck:
        try:
            matches_pending = (
                str(pending_recheck.get("source")) == str(source)
                and math.hypot(
                    float(pending_recheck["x"]) - float(x),
                    float(pending_recheck["y"]) - float(y),
                )
                <= max(0.0, float(matching_radius)) + 1e-9
            )
        except (KeyError, TypeError, ValueError):
            matches_pending = False
    if visual_confirmed:
        return "clear" if matches_pending else "none"
    if not reject_without_visual:
        return "none"
    if not matches_pending:
        return "request"
    if str(pending_recheck.get("phase", "pending")) == "ready":
        return "reject"
    return "wait"


def trim_ground_approach_for_takeoff(points, minimum_standoff):
    """把地面接近路线截到楼梯入口前，给垂直起飞保留安全距离。

    ``points`` 的末点是几何入口，但入口可能落在第一块踏步或底部平台内部。
    从末端沿已有安全地面路线反向量取距离，能避免轮式底盘被要求开上台阶；
    截断点之后由飞行模式在净空高度接入原三维走廊。
    """
    route = [tuple(point) for point in points or ()]
    distance_required = max(0.0, float(minimum_standoff))
    if len(route) < 2 or distance_required <= 1e-9:
        return route
    accumulated = 0.0
    for index in range(len(route) - 2, -1, -1):
        start = route[index]
        end = route[index + 1]
        segment = math.dist(start, end)
        if segment <= 1e-9:
            continue
        if accumulated + segment + 1e-9 >= distance_required:
            from_end = min(1.0, (distance_required - accumulated) / segment)
            cut = tuple(
                end[axis] + from_end * (start[axis] - end[axis])
                for axis in range(3)
            )
            prefix = route[: index + 1]
            if not prefix or math.dist(prefix[-1], cut) > 1e-9:
                prefix.append(cut)
            return prefix
        accumulated += segment
    # 起点本身已进入前置距离时不要倒车；直接在当前位置垂直起飞最安全。
    return [route[0]]


def visual_stair_hint_matches(
    detection, hint, maximum_distance, minimum_confidence
):
    """视觉候选只能确认邻近的几何楼梯，不能单独生成跨层路线。"""
    if not detection or not hint:
        return False
    if float(hint.get("confidence", 0.0)) < float(minimum_confidence):
        return False
    shaft = detection.get("shaft")
    if shaft is None:
        return False
    return math.hypot(
        float(shaft[0]) - float(hint.get("x", float("inf"))),
        float(shaft[1]) - float(hint.get("y", float("inf"))),
    ) <= max(0.0, float(maximum_distance))


def visual_gate_probe_profiles(
    profile_scores,
    strict_profile_scores,
    origin,
    resolution,
    hint,
    maximum_distance,
    gate_enabled,
    airborne_start,
    strict_recovery_maximum_hint_confidence=None,
):
    """用视觉点约束首段楼梯剖面，但允许严格几何纠正错误的历史视觉点。

    登记时间很长的误检可能拥有很高的 observation 数。如果它与全部严格 ToF
    上升剖面都不重合，继续硬门控会把真实楼梯候选从 14 个直接压成 0 个。这里
    只对完整二维严格剖面开放“重新靠近并让实时相机复核”的恢复通道；稀疏线状
    剖面仍不能绕过视觉门，也不会因此直接触发起飞。
    """
    scores = dict(profile_scores or {})
    if not gate_enabled or airborne_start or not hint:
        return scores, "inactive"
    try:
        hint_x = float(hint["x"])
        hint_y = float(hint["y"])
        distance_limit = max(0.0, float(maximum_distance))
        voxel_resolution = float(resolution)
        origin_x, origin_y = float(origin[0]), float(origin[1])
    except (KeyError, TypeError, ValueError):
        return {}, "invalid_visual_hint"

    nearby = {}
    for key, score in scores.items():
        point_x = origin_x + (int(key[0]) + 0.5) * voxel_resolution
        point_y = origin_y + (int(key[1]) + 0.5) * voxel_resolution
        if math.hypot(point_x - hint_x, point_y - hint_y) <= distance_limit:
            nearby[key] = score
    if nearby:
        return nearby, "visual_match"

    if strict_recovery_maximum_hint_confidence is not None:
        try:
            hint_confidence = float(hint.get("confidence", 0.0))
            recovery_limit = float(strict_recovery_maximum_hint_confidence)
        except (TypeError, ValueError):
            return {}, "invalid_visual_hint"
        if hint_confidence > recovery_limit + 1e-9:
            # 高置信度视觉点与严格几何相距很远时，更可能是当前点云尚未覆盖
            # 楼梯，而不是应该横穿房间去验证另一个墙角。保留候选并等待新地图。
            return {}, "high_confidence_visual_wait"

    # 只有严格二维上升面能发起纠错接近；后续仍必须通过实时 NanoDet 与多视角确认。
    strict = dict(strict_profile_scores or {})
    if strict:
        return strict, "strict_geometry_recovery"
    return {}, "visual_mismatch"


def directional_stair_probe_rewards(
    traversable,
    origin,
    resolution,
    pose,
    ascent_yaw,
    minimum_forward,
    maximum_forward,
    maximum_lateral,
    minimum_vertical_gain,
    maximum_vertical_gain,
    desired_forward,
    desired_vertical_gain,
):
    """从已观测自由体素中选择沿登记楼梯方向的短距离上升目标。

    这是楼梯中段视觉框消失后的保底续爬，不会创建未知空间航点。候选必须位于
    当前自由体素图内、朝登记方向前进且同时升高；最终执行仍经过前向扫描、上下
    ToF 和控制器碰撞停车线。
    """
    if not traversable or pose is None:
        return {}
    try:
        yaw = float(ascent_yaw)
    except (TypeError, ValueError):
        return {}
    if not math.isfinite(yaw):
        return {}
    direction_x = math.cos(yaw)
    direction_y = math.sin(yaw)
    min_forward = max(0.0, float(minimum_forward))
    max_forward = max(min_forward, float(maximum_forward))
    max_lateral = max(0.0, float(maximum_lateral))
    min_gain = max(0.0, float(minimum_vertical_gain))
    max_gain = max(min_gain, float(maximum_vertical_gain))
    target_forward = min(
        max_forward, max(min_forward, float(desired_forward))
    )
    target_gain = min(
        max_gain, max(min_gain, float(desired_vertical_gain))
    )
    rewards = {}
    for key in traversable:
        point_x = float(origin[0]) + (int(key[0]) + 0.5) * float(resolution)
        point_y = float(origin[1]) + (int(key[1]) + 0.5) * float(resolution)
        point_z = float(origin[2]) + (int(key[2]) + 0.5) * float(resolution)
        delta_x = point_x - float(pose[0])
        delta_y = point_y - float(pose[1])
        forward = delta_x * direction_x + delta_y * direction_y
        lateral = abs(-delta_x * direction_y + delta_y * direction_x)
        vertical_gain = point_z - float(pose[2])
        if (
            forward + 1e-9 < min_forward
            or forward > max_forward + 1e-9
            or lateral > max_lateral + 1e-9
            or vertical_gain + 1e-9 < min_gain
            or vertical_gain > max_gain + 1e-9
        ):
            continue
        # 目标靠近一个短小的“向前并向上”步长时得分最高，避免一次冲到视野边缘。
        forward_error = abs(forward - target_forward) / max(
            float(resolution), max_forward
        )
        vertical_error = abs(vertical_gain - target_gain) / max(
            float(resolution), max_gain
        )
        lateral_error = lateral / max(float(resolution), max_lateral, 1e-6)
        rewards[key] = 2.5 - forward_error - vertical_error - 0.8 * lateral_error
    return rewards


def turn_aware_supported_ascent_rewards(
    candidate_supports,
    origin,
    resolution,
    pose,
    minimum_horizontal_distance,
    maximum_horizontal_distance,
    minimum_vertical_gain,
    maximum_vertical_gain,
    desired_horizontal_distance,
    desired_vertical_gain,
    minimum_support_relative_height,
):
    """在已验证楼梯中段，从局部真实支撑点中选择允许转向的续爬目标。

    折返楼梯到达中间平台后，上升方向会与入口处视觉方向不同。这里不使用场景
    坐标，也不把任意未知空间当作楼梯；输入候选已经由 ``supported_probe_goals``
    验证为“已观测自由体素下方存在真实 ToF 支撑”。只有高置信度视觉与多段实际
    爬升共同建立跨层承诺后才会调用本函数。
    """
    if not candidate_supports or pose is None:
        return {}
    try:
        voxel_resolution = float(resolution)
        origin_x, origin_y, origin_z = (float(value) for value in origin[:3])
        pose_x, pose_y, pose_z = (float(value) for value in pose[:3])
    except (TypeError, ValueError):
        return {}
    if voxel_resolution <= 0.0:
        return {}

    minimum_horizontal = max(0.0, float(minimum_horizontal_distance))
    maximum_horizontal = max(
        minimum_horizontal, float(maximum_horizontal_distance)
    )
    minimum_gain = max(0.0, float(minimum_vertical_gain))
    maximum_gain = max(minimum_gain, float(maximum_vertical_gain))
    desired_horizontal = min(
        maximum_horizontal,
        max(minimum_horizontal, float(desired_horizontal_distance)),
    )
    desired_gain = min(
        maximum_gain, max(minimum_gain, float(desired_vertical_gain))
    )
    minimum_support_z = pose_z + float(minimum_support_relative_height)

    rewards = {}
    for key, support_z in candidate_supports.items():
        try:
            point_x = origin_x + (int(key[0]) + 0.5) * voxel_resolution
            point_y = origin_y + (int(key[1]) + 0.5) * voxel_resolution
            point_z = origin_z + (int(key[2]) + 0.5) * voxel_resolution
            support_height = float(support_z)
        except (TypeError, ValueError, IndexError):
            continue
        horizontal = math.hypot(point_x - pose_x, point_y - pose_y)
        vertical_gain = point_z - pose_z
        if (
            horizontal + 1e-9 < minimum_horizontal
            or horizontal > maximum_horizontal + 1e-9
            or vertical_gain + 1e-9 < minimum_gain
            or vertical_gain > maximum_gain + 1e-9
            or support_height + 1e-9 < minimum_support_z
        ):
            continue

        # 高度收益优先，水平距离只用于偏好跨过中间平台后的下一段楼梯，不会
        # 强迫机器人追逐远处支撑。最终路径仍要通过已观测自由体素 A* 与碰撞复核。
        horizontal_error = abs(horizontal - desired_horizontal) / max(
            voxel_resolution, maximum_horizontal
        )
        vertical_error = abs(vertical_gain - desired_gain) / max(
            voxel_resolution, maximum_gain
        )
        support_gain = max(0.0, support_height - pose_z)
        rewards[key] = (
            3.0
            + 0.8 * vertical_gain
            + 0.35 * support_gain
            - horizontal_error
            - vertical_error
        )
    return rewards


def stable_registered_visual_hint(
    hint, minimum_observations, minimum_confidence
):
    """判断楼梯视觉点是否经过足够多帧稳定登记。

    稳定登记不能单独生成路线；它只在同一区域已经通过严格 ToF 上升剖面时，
    代替再次原地规划得到的重复“独立视角”。这解决高空补扫已经从多处看过楼梯，
    跨层规划却只按最后停靠位姿计一次观察而永远停在 1/2 的问题。
    """
    if not hint:
        return False
    try:
        confidence = float(hint.get("confidence", 0.0))
        observations = max(
            int(hint.get("observations", 0)),
            int(hint.get("registered_observations", 0)),
        )
    except (TypeError, ValueError):
        return False
    return (
        confidence + 1e-9 >= max(0.0, float(minimum_confidence))
        and observations >= max(1, int(minimum_observations))
    )


def recent_visual_stair_confirmation_matches(
    detection,
    confirmations,
    now_seconds,
    maximum_age,
    maximum_distance,
):
    """复用同一区域近期的“视觉+几何”联合确认，而不是复用单独视觉框。

    地面接近和重新规划可能比相机提示的短超时更久。这里允许新的实时几何候选
    继承附近曾经成功匹配过的视觉证据，但证据必须仍在有限时间和小半径内；
    NanoDet 从未和几何匹配过的位置不会进入这个缓存，也就不能单独触发起飞。
    """
    if not detection:
        return False
    shaft = detection.get("shaft")
    if shaft is None:
        return False
    age_limit = max(0.0, float(maximum_age))
    distance_limit = max(0.0, float(maximum_distance))
    now = float(now_seconds)
    for confirmation in confirmations or ():
        try:
            age = now - float(confirmation["stamp"])
            distance = math.hypot(
                float(shaft[0]) - float(confirmation["x"]),
                float(shaft[1]) - float(confirmation["y"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
        # 仿真时间回跳说明缓存来自上一轮时钟，不能继续使用。
        if -1e-6 <= age <= age_limit and distance <= distance_limit:
            return True
    return False


def transition_confirmation_requirement(
    configured_count,
    visual_confirmed,
    visual_confirmation_count,
    requires_full_confirmation=False,
):
    """计算候选真正允许起飞前所需的独立观察次数。

    完整二维楼梯面同时得到视觉确认时可以把三次缩短为两次；窄条带剖面只是一维
    几何证据，即使模型命中也必须保留完整次数，避免墙边斜线和单帧误检叠加。
    """
    required = max(1, int(configured_count))
    if visual_confirmed and not requires_full_confirmation:
        required = min(required, max(1, int(visual_confirmation_count)))
    return required


def aggressive_visual_transition_confirmation_requirement(
    configured_count,
    visual_confirmed,
    visual_confidence,
    aggressive_confidence,
    requires_full_confirmation=False,
    aggressive_confirmation_count=1,
    aggressive_sparse_confirmation_count=2,
):
    """高置信度视觉与实时 ToF 几何一致时缩短起飞前确认次数。

    该函数只能用于已经存在 ToF 上升剖面的候选，不能由视觉框单独调用。
    严格二维几何允许一次联合观测直接提交；稀疏线性剖面仍保留第二个独立
    视角，避免高置信度单帧误检与墙边斜线偶然重合后直接起飞。
    """
    required = max(1, int(configured_count))
    if not visual_confirmed:
        return required
    try:
        confidence = float(visual_confidence)
        threshold = float(aggressive_confidence)
    except (TypeError, ValueError):
        return required
    if not math.isfinite(confidence) or confidence < threshold:
        return required
    aggressive_required = (
        aggressive_sparse_confirmation_count
        if requires_full_confirmation
        else aggressive_confirmation_count
    )
    return min(required, max(1, int(aggressive_required)))


def transition_candidate_ready(
    observation_count,
    required_observations,
    visual_confirmation_seen,
    visual_confirmation_required,
):
    """几何独立视角达标后，按配置额外要求至少一次视觉楼梯确认。"""
    return bool(
        int(observation_count) >= max(1, int(required_observations))
        and (
            not visual_confirmation_required
            or bool(visual_confirmation_seen)
        )
    )


def transition_candidate_should_reject_without_visual(
    observation_count,
    rejection_count,
    visual_confirmation_seen,
    visual_confirmation_required,
):
    """多视角仍无视觉证据时排除局部假楼梯，避免在线搜索永远卡在同一点。"""
    return bool(
        visual_confirmation_required
        and not visual_confirmation_seen
        and int(observation_count) >= max(1, int(rejection_count))
    )


def transition_visual_rejection_requirement(
    configured_count,
    strict_geometry_count,
    source,
    visual_geometry_recovery=False,
):
    """严格走廊/竖井更快接受视觉否决，真实分段支撑仍保留完整门槛。"""
    configured = max(1, int(configured_count))
    strict = max(1, int(strict_geometry_count))
    if bool(visual_geometry_recovery) or source in (
        "vertical_shaft",
        "observed_free_voxel_corridor",
    ):
        return min(configured, strict)
    return configured


def stair_blacklist_applies(
    rejected_source,
    candidate_source,
    distance,
    same_source_radius,
    cross_source_radius,
):
    """按证据来源判断楼梯黑名单是否应作用于当前候选。

    严格三维走廊、竖井和分段 ToF 支撑是三条不同的证据链。某条证据链未获
    视觉确认时，应在较大范围内抑制它自身反复出现；但不能顺便删除附近由另一
    条实时证据链生成的候选。跨来源只保留很小的防抖范围，完全重合的重复候选
    仍会被挡住，稍有空间区分的候选则必须重新经过视觉、碰撞和承载面检查。
    """
    rejected = str(rejected_source or "vertical_shaft")
    candidate = str(candidate_source or "vertical_shaft")
    radius = (
        max(0.0, float(same_source_radius))
        if rejected == candidate
        else max(0.0, float(cross_source_radius))
    )
    return float(distance) <= radius + 1e-9


def matching_transition_candidate_cluster(
    clusters, source, shaft_x, shaft_y, maximum_distance
):
    """返回与当前几何候选最近的观察簇，避免候选交替时丢失历史证据。"""
    best_index = None
    best_distance = float("inf")
    distance_limit = max(0.0, float(maximum_distance))
    for index, cluster in enumerate(clusters or ()):
        if cluster.get("source") != source:
            continue
        try:
            distance = math.hypot(
                float(shaft_x) - float(cluster["x"]),
                float(shaft_y) - float(cluster["y"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
        if distance <= distance_limit and distance < best_distance:
            best_index = index
            best_distance = distance
    return best_index


def transition_probe_scan_yaw(
    base_yaw,
    elapsed_seconds,
    step_period_seconds,
    yaw_step_radians,
    full_turn=False,
):
    """给窄视场 ToF 生成悬停扫描朝向。

    扫描顺序为中间、左、右、较大左偏、较大右偏，最后回到中间。相比原地保持
    同一朝向，这能让 60° 水平视场在一个探测阶段覆盖楼梯转角两侧；只改变偏航，
    不改变已经验证安全的悬停位置和高度。完成多段真实爬升后，U 形楼梯的下一跑
    可能位于机器人后方，此时改用连续六方向全周扫描；相邻目标只差 60°，避免
    左右跳转 120° 导致短暂扫描时间都消耗在转向上。
    """
    period = max(0.05, float(step_period_seconds))
    elapsed = max(0.0, float(elapsed_seconds))
    pattern = (
        (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 0.0)
        if full_turn
        else (0.0, 1.0, -1.0, 2.0, -2.0, 0.0)
    )
    index = min(len(pattern) - 1, int(elapsed / period))
    yaw = float(base_yaw) + pattern[index] * float(yaw_step_radians)
    return math.atan2(math.sin(yaw), math.cos(yaw))


def execution_waypoint_tolerance(
    base_tolerance,
    recovery_tolerance,
    airborne,
    transition_recovery,
    forward_transition=False,
):
    """跨层飞行时允许跳过已经足够接近、但被防撞阈值挡住的离散航点。

    这只改变路径索引的到达判定，不改变控制器的障碍物、顶面或地面安全距离。
    观测走廊经过线性加密后相邻航点很密；机器人在楼板边缘距航点约 17 cm 时，
    前向 ToF 可能先触发 31 cm 停车线。把跨层空中航点容差提高到已有返航上限，
    只会把目标推进到同一条已验证折线的下一点，不会越过碰撞检测或降低 ToF 阈值。
    """
    base = max(0.0, float(base_tolerance))
    if airborne and (transition_recovery or forward_transition):
        return max(base, max(0.0, float(recovery_tolerance)))
    return base


def terminal_alignment_waypoint_tolerance(
    normal_tolerance,
    terminal_tolerance,
    forward_transition,
    terminal_landing_column,
):
    """最终落地柱使用独立的水平容差，避免在楼板边缘提前开始下降。"""
    normal = max(0.0, float(normal_tolerance))
    if forward_transition and terminal_landing_column:
        return min(normal, max(0.0, float(terminal_tolerance)))
    return normal


def transition_waypoint_reached(
    xy_error,
    pose_z,
    target_z,
    xy_tolerance,
    z_tolerance,
    airborne,
    forward_transition,
    transition_recovery=False,
    landing=False,
):
    """判断航点是否已到达，并允许正向爬升越过较低的中间高度点。

    下视 ToF 为保持踏步净空会把机体主动抬高。旧逻辑使用高度绝对误差，
    机器人一旦比中间航点高出 10 cm，反而永远不能通过该航点，最终被停滞
    计时器误判为不会上楼。正向跨层飞行只要求“高度至少达到目标”，但返航和
    最终落地仍使用双向绝对误差，避免跳过下降航点。
    """
    if float(xy_error) > max(0.0, float(xy_tolerance)):
        return False
    height_tolerance = max(0.0, float(z_tolerance))
    if (
        airborne
        and forward_transition
        and not transition_recovery
        and not landing
    ):
        return float(pose_z) >= float(target_z) - height_tolerance
    return abs(float(pose_z) - float(target_z)) <= height_tolerance


def committed_transition_setpoint_height(
    target_z,
    pose_z,
    transition_committed,
    transition_recovery,
    landing,
    maximum_forward_descent,
):
    """限制正式上楼执行中的无依据下降，但不影响返航和最终落地。

    稀疏体素重规划可能生成比当前机体略低的横向连接点。旧执行器会一边横移一边
    主动下降，随后又因踏步净空抬升，形成“刚上去又被拉下来”的反复动作。正式
    正向跨层事务只允许很小的高度回差；真正需要下降时必须显式进入恢复或落地段。
    """
    target = float(target_z)
    if not transition_committed or transition_recovery or landing:
        return target
    return max(
        target,
        float(pose_z) - max(0.0, float(maximum_forward_descent)),
    )


def transition_landing_requires_support_confirmation(
    internal_transition,
    final_mode,
    upper_floor_landing_committed,
):
    """跨层路线到达楼层高度后，必须先由下视 ToF 确认真实承载面。"""
    return bool(
        internal_transition
        and str(final_mode) == "landing"
        and not upper_floor_landing_committed
    )


def duplicate_transition_goal_should_be_ignored(
    incoming_transition,
    active_transition,
    planning,
    path_active,
    probe_waiting,
    confirmation_scan_active,
    transition_recovery,
    transition_committed=False,
):
    """跨层路线执行期间忽略管理器的重复目标，保持同一次上楼事务。"""
    return bool(
        incoming_transition
        and active_transition
        and (
            transition_committed
            or planning
            or path_active
            or probe_waiting
            or confirmation_scan_active
            or transition_recovery
        )
    )


def should_blacklist_stalled_transition_candidate(
    pose_z, floor_z, ground_margin=0.16
):
    """只有真正离地后失败，才把楼梯几何候选加入黑名单。

    地面接近阶段可能被新出现的体素或局部控制暂时挡住，此时尚未验证楼梯本身；
    直接拉黑会把正确入口附近整片区域排除。空中失败则已有实际飞行证据，应保留
    原有黑名单行为。
    """
    return float(pose_z) > float(floor_z) + max(
        0.0, float(ground_margin)
    )


def ceiling_block_can_continue_observed_ascent(
    partial_probe,
    trusted_observed_corridor,
    completed_probe_stages,
    route_source,
):
    """判断上视 ToF 否决后能否把当前位置继续作为楼梯探测视角。

    原本的分段探测始终可以继续。普通完整走廊只有在已经完成至少一段真实爬升、
    且路线确实来自已观测自由体素时才允许继续扫描；首次未验证路线仍必须撤回。
    """
    if partial_probe:
        return True
    return bool(
        trusted_observed_corridor
        and int(completed_probe_stages) >= 1
        and route_source == "observed_free_voxel_corridor"
    )


def probe_continuation_route_is_local(
    pose,
    path_points,
    maximum_horizontal_distance,
    maximum_descent,
):
    """限制已离地后的楼梯续段留在当前观测邻域内并保持总体上升。"""
    if pose is None or not path_points:
        return False
    horizontal_limit = max(0.0, float(maximum_horizontal_distance))
    descent_limit = max(0.0, float(maximum_descent))
    minimum_z = float(pose[2]) - descent_limit
    return all(
        math.hypot(point[0] - pose[0], point[1] - pose[1])
        <= horizontal_limit + 1e-9
        and point[2] >= minimum_z - 1e-9
        for point in path_points
    )


def adaptive_probe_continuation_radius(
    base_radius, retry_count, radius_growth, maximum_radius
):
    """连续扫描仍无路时，有限增大局部搜索范围，但绝不取消局部约束。"""
    base = max(0.0, float(base_radius))
    maximum = max(base, float(maximum_radius))
    growth = max(0.0, float(radius_growth))
    retries = max(0, int(retry_count))
    return min(maximum, base + retries * growth)


def should_rescan_stalled_observed_transition(
    pose_z,
    floor_z,
    completed_probe_stages,
    trusted_observed_corridor,
    route_source,
    retry_count,
    retry_limit,
):
    """已验证楼梯中段停滞时先局部重扫，不因暂时缺少视野立即返航。"""
    observed_sources = {
        "observed_free_voxel_corridor",
        "observed_terminal_landing_corridor",
        "observed_supported_ascent_probe",
    }
    verified_airborne_progress = bool(
        int(completed_probe_stages) >= 1
        or float(pose_z) > float(floor_z) + 0.35
    )
    return bool(
        float(pose_z) > float(floor_z) + 0.20
        and verified_airborne_progress
        and trusted_observed_corridor
        and route_source in observed_sources
        and int(retry_count) < max(0, int(retry_limit))
    )


def observed_portal_connector_is_local(
    observed_voxel, portal_xy, maximum_horizontal_distance
):
    """限制自由体素走廊末端与真实承载落点之间的未搜索补线长度。"""
    if observed_voxel is None or portal_xy is None:
        return False
    return math.hypot(
        float(observed_voxel[0]) - float(portal_xy[0]),
        float(observed_voxel[1]) - float(portal_xy[1]),
    ) <= max(0.0, float(maximum_horizontal_distance)) + 1e-9


def yaw_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def quaternion_from_yaw(yaw):
    return Quaternion(z=math.sin(0.5 * yaw), w=math.cos(0.5 * yaw))


def rotate_vector(q, point):
    tx = 2.0 * (q[1] * point[2] - q[2] * point[1])
    ty = 2.0 * (q[2] * point[0] - q[0] * point[2])
    tz = 2.0 * (q[0] * point[1] - q[1] * point[0])
    return (
        point[0] + q[3] * tx + q[1] * tz - q[2] * ty,
        point[1] + q[3] * ty + q[2] * tx - q[0] * tz,
        point[2] + q[3] * tz + q[0] * ty - q[1] * tx,
    )


def merge_verified_route(
    verified_points, verified_levels, points, levels
):
    """合并相邻探测段，并去除阶段交界处的重复悬停点。"""
    merged_points = [tuple(point) for point in verified_points]
    merged_levels = list(verified_levels)
    for point, level in zip(points, levels):
        point = tuple(point)
        if merged_points and math.dist(merged_points[-1], point) < 1e-6:
            continue
        merged_points.append(point)
        merged_levels.append(level)
    return merged_points, merged_levels


def terminal_landing_requires_exact_air_geometry(
    route_source, internal_transition_request
):
    """终端落地段必须严格经过原始航点，不能被通用圆角提前带向楼板。

    只有跨层任务中由实时自由体素和承载面共同生成的终端落地走廊才启用该约束。
    普通空中探索仍使用 B 样条平滑，历史检测结果也不能影响后续同层导航。
    """
    return bool(
        internal_transition_request
        and route_source == "observed_terminal_landing_corridor"
    )


def observed_transition_requires_exact_air_geometry(
    route_source, internal_transition_request
):
    """已观测跨层路线保留平台硬拐点，避免圆角贴近楼板边缘或栏杆。

    普通同层飞行仍使用 B 样条。这里只约束由在线自由体素/承载面生成的楼梯
    路线；线性加密、逐点碰撞复核以及上下视 ToF 安全限制全部继续生效。
    """
    return bool(
        internal_transition_request
        and route_source
        in (
            "observed_supported_ascent_probe",
            "observed_free_voxel_corridor",
            "observed_terminal_landing_corridor",
        )
    )


def trusted_transition_failure_preserves_candidate(
    completed_probe_stages, route_source
):
    """完成两段真实爬升后，局部执行失败只触发返航，不否定整座楼梯。"""
    return bool(
        int(completed_probe_stages) >= 2
        and route_source
        in (
            "observed_supported_ascent_probe",
            "observed_free_voxel_corridor",
            "observed_terminal_landing_corridor",
        )
    )


def airborne_transition_failure_requires_recovery(
    internal_transition_request,
    transition_probe_active,
    pose_z,
    start_floor_z,
    minimum_airborne_height=0.20,
):
    """跨层滚动规划在空中失败时必须返航/悬停，不能直接交回地面控制。"""
    return bool(
        internal_transition_request
        and transition_probe_active
        and float(pose_z)
        > float(start_floor_z) + max(0.0, float(minimum_airborne_height))
    )


def raise_observed_ascent_approaches(
    points,
    levels,
    route_source,
    minimum_vertical_gain=0.16,
    maximum_portal_offset=0.18,
    maximum_terminal_portal_offset=0.28,
    maximum_terminal_peak_offset=0.45,
    maximum_level_delta=0.08,
    maximum_backtrack_distance=0.90,
):
    """把已观测楼梯的“连续平移、随后上升”改成带爬升的安全接近。

    稀疏 ToF 在楼板开口边缘容易把同高水平航点判为前方过近。控制器会正确停止
    水平速度，但该航点没有高度增量，于是无法进入紧随其后的竖直上升航点。只有
    路线来自已观测支撑爬升或终端落地走廊，且存在“空中同高平移、随后在近似
    同一平面位置上升”的结构时，才把上升前有限距离内的连续同高尾段抬到后一个
    航点的高度。普通分段支撑允许一个机器人半径（18 cm）的横向偏移；终端落地
    走廊由 24 cm 体素中心生成，竖升点可能再叠加量化误差，因此普通终端竖升
    允许 28 cm。若某次上升是“最后一个高点，之后只剩下降落地”，则允许
    最后峰值允许使用同一个已验证回溯上限（默认 90 cm）：v22 的终端自由体素
    量化会产生完整 90 cm 的斜升，若不先竖升，机器人会在 z=3.33 m 被楼板唇边
    停住。该放宽只作用于“之后只剩下降落地”的最后峰值，不会把中间楼梯斜跑
    或普通巡航改成竖升。终端走廊可能在最终落地前先高于楼面再下降，因此不能
    只检查路线末尾。

    函数不删除航点，也不放宽任何碰撞阈值；下降、普通水平路线和首次楼梯探测
    都原样返回。若路径简化把上升前的水平尾段压成一条长于回溯距离的直线，
    会在回溯边界插入一对同 XY 的低/高航点，明确要求机器人先竖升再横移。
    """
    adjusted_points = [tuple(point) for point in points]
    adjusted_levels = list(levels)
    if route_source not in (
        "observed_supported_ascent_probe",
        "observed_terminal_landing_corridor",
    ) or len(adjusted_points) < 3 or len(adjusted_points) != len(
        adjusted_levels
    ):
        return adjusted_points, adjusted_levels, False

    changed = False
    portal_offset = max(0.0, float(maximum_portal_offset))
    if route_source == "observed_terminal_landing_corridor":
        portal_offset = max(
            portal_offset,
            max(0.0, float(maximum_terminal_portal_offset)),
        )
    vertical_gain = max(0.0, float(minimum_vertical_gain))
    level_delta = max(0.0, float(maximum_level_delta))
    backtrack_limit = max(0.0, float(maximum_backtrack_distance))
    terminal_peak_offset = max(
        portal_offset,
        max(0.0, float(maximum_terminal_peak_offset)),
        backtrack_limit,
    )
    original_points = list(adjusted_points)
    # 保留原始索引，插入回溯边界航点后仍能继续处理原路线中的后续上升事件。
    # 这对终端 2.70→3.18→3.48 m 的连续两次抬升尤其重要。
    nodes = [
        [point, level, index, "original"]
        for index, (point, level) in enumerate(
            zip(adjusted_points, adjusted_levels)
        )
    ]
    for rise_index in range(2, len(original_points)):
        approach = original_points[rise_index - 1]
        rise = original_points[rise_index]
        if adjusted_levels[rise_index - 1] <= 0:
            continue
        event_portal_offset = portal_offset
        if route_source == "observed_terminal_landing_corridor":
            later_rise = any(
                original_points[index + 1][2]
                - original_points[index][2]
                >= vertical_gain
                for index in range(rise_index, len(original_points) - 1)
            )
            later_descent = any(
                original_points[index][2]
                - original_points[index + 1][2]
                >= vertical_gain
                for index in range(rise_index, len(original_points) - 1)
            )
            if later_descent and not later_rise:
                event_portal_offset = terminal_peak_offset
        if math.hypot(
            rise[0] - approach[0], rise[1] - approach[1]
        ) > event_portal_offset:
            continue
        if rise[2] - approach[2] < vertical_gain:
            continue
        rise_horizontal_offset = math.hypot(
            rise[0] - approach[0], rise[1] - approach[1]
        )
        baseline_z = approach[2]
        approach_cursor = next(
            (
                index
                for index, node in enumerate(nodes)
                if node[2] == rise_index - 1
            ),
            None,
        )
        if approach_cursor is None:
            continue
        backtracked = 0.0
        cursor = approach_cursor
        while cursor > 0:
            current = nodes[cursor][0]
            previous = nodes[cursor - 1][0]
            if (
                nodes[cursor][1] <= 0
                or nodes[cursor - 1][1] <= 0
                or abs(current[2] - baseline_z) > level_delta
            ):
                break
            previous_on_baseline = (
                abs(previous[2] - baseline_z) <= level_delta
            )
            if not previous_on_baseline:
                if (
                    cursor == approach_cursor
                    and rise_horizontal_offset > 1e-6
                ):
                    # v21 的终端路线在一段竖升后仍可能给出 24 cm 斜升。
                    # 前一点不属于同高水平尾段，不能继续回溯；但必须先把
                    # 斜升起点抬到峰值，使这 24 cm 变为楼板上方的水平跨越。
                    # 若已经向后回溯过同高点，则这里属于更早的爬升阶段，
                    # 不能再把那个阶段的柱顶继续抬高。
                    nodes[cursor][0] = (
                        current[0],
                        current[1],
                        rise[2],
                    )
                    changed = True
                break
            # 当前点确实属于上升前的同高尾段，先提升它，再判断还可以向后
            # 回溯多远。即使下一点触及回溯边界，这个竖升柱顶也不能丢失。
            nodes[cursor][0] = (
                current[0],
                current[1],
                rise[2],
            )
            changed = True
            horizontal = math.hypot(
                current[0] - previous[0], current[1] - previous[1]
            )
            if horizontal <= 1e-6:
                # 走廊搜索会在阶段拼接处保留重复悬停点。重复点不消耗回溯距离，
                # 但必须一起抬高并继续向前找真实水平尾段，否则会漏掉后续楼板边缘。
                cursor -= 1
                continue
            remaining = backtrack_limit - backtracked
            if horizontal > remaining + 1e-9:
                if remaining <= 1e-9:
                    break
                if (
                    nodes[cursor - 1][3] == "split_high"
                    and cursor >= 2
                    and nodes[cursor - 2][3] == "split_low"
                    and math.hypot(
                        nodes[cursor - 1][0][0]
                        - nodes[cursor - 2][0][0],
                        nodes[cursor - 1][0][1]
                        - nodes[cursor - 2][0][1],
                    )
                    <= 1e-6
                ):
                    # 前一次抬升已经为同一楼板边缘选出了竖升柱。后续更高一级
                    # 若再次命中回溯边界，应复用该柱并把柱顶继续抬高；否则会在
                    # 柱后很短距离再竖升一次，机器人仍可能先撞到同一个楼板唇边。
                    previous_high = nodes[cursor - 1][0]
                    nodes[cursor - 1][0] = (
                        previous_high[0],
                        previous_high[1],
                        rise[2],
                    )
                    changed = True
                    break
                # v11 的终端自由体素路径把 1.44 m 直廊简化为单段，而回溯上限
                # 只有 0.90 m。旧逻辑会整段放弃，机器人因而在楼板唇边保持同高
                # 横移并被前向 ToF 停住。这里精确切开长段：先走到回溯边界，
                # 原地升到目标高度，再沿已验证方向越过末端，不降低任何安全阈值。
                ratio = remaining / horizontal
                split_x = current[0] + ratio * (previous[0] - current[0])
                split_y = current[1] + ratio * (previous[1] - current[1])
                split_low = (split_x, split_y, baseline_z)
                split_high = (split_x, split_y, rise[2])
                nodes[cursor:cursor] = [
                    [split_low, nodes[cursor][1], None, "split_low"],
                    [split_high, nodes[cursor][1], None, "split_high"],
                ]
                changed = True
                break
            # 同一条终端路线可能连续出现 2.70→3.18→3.48 m 两次抬升。
            # 后一次必须基于前一次已经修改的高度继续回溯，不能再查看旧副本。
            backtracked += horizontal
            cursor -= 1
    adjusted_points = [node[0] for node in nodes]
    adjusted_levels = [node[1] for node in nodes]
    return adjusted_points, adjusted_levels, changed


def raise_terminal_clearance_from_verified_hover(
    points,
    levels,
    route_source,
    minimum_landing_clearance=0.30,
    maximum_horizontal_backtrack=0.90,
    minimum_vertical_gain=0.16,
    height_tolerance=0.08,
):
    """终端落地前先在已验证悬停柱升到楼板上方，再横跨边缘。

    自由体素走廊可能把竖升柱放到楼板唇边或栏杆旁。路径形状虽然满足“先升
    后横移”，但竖升柱本身仍会被精细碰撞复核拒绝。终端阶段的首点是机器人
    已经实际到达并悬停的位置；若从这里到首个楼板净空高点不超过有限水平距离，
    且中间高度单调不降，就把这段改成“当前点原地升高、随后高空横移”。

    这里只重排已观测终端路线，不跳过碰撞检查；修改后的竖直柱和每个高空点仍
    会由 ``validate_smoothed_path`` 逐点验证。
    """
    route = [tuple(point) for point in points or ()]
    modes = list(levels or ())
    if (
        route_source != "observed_terminal_landing_corridor"
        or len(route) < 3
        or len(route) != len(modes)
        or modes[0] <= 0
        or modes[-1] > 0
    ):
        return route, modes, False
    landing_z = float(route[-1][2])
    clearance_z = landing_z + max(0.0, float(minimum_landing_clearance))
    clearance_index = next(
        (
            index
            for index in range(1, len(route) - 1)
            if modes[index] > 0 and float(route[index][2]) >= clearance_z - 1e-9
        ),
        None,
    )
    if clearance_index is None:
        return route, modes, False
    clearance_point = route[clearance_index]
    if (
        float(clearance_point[2]) - float(route[0][2])
        < max(0.0, float(minimum_vertical_gain))
        or math.hypot(
            float(clearance_point[0]) - float(route[0][0]),
            float(clearance_point[1]) - float(route[0][1]),
        )
        > max(0.0, float(maximum_horizontal_backtrack)) + 1e-9
    ):
        return route, modes, False
    tolerance = max(0.0, float(height_tolerance))
    for index in range(clearance_index + 1):
        if modes[index] <= 0:
            return route, modes, False
        if (
            index > 0
            and float(route[index][2]) + tolerance
            < float(route[index - 1][2])
        ):
            return route, modes, False

    target_z = float(clearance_point[2])
    raised = [route[0], (route[0][0], route[0][1], target_z)]
    raised_levels = [modes[0], modes[0]]
    for index in range(1, clearance_index + 1):
        raised.append((route[index][0], route[index][1], target_z))
        raised_levels.append(modes[index])
    raised.extend(route[clearance_index + 1 :])
    raised_levels.extend(modes[clearance_index + 1 :])
    return raised, raised_levels, True


def build_ceiling_limited_probe_prefix(pose, points, levels, target_index):
    """截取已经实际执行的探测路线，并把受限悬停位姿作为新的安全端点。"""
    prefix_count = min(
        max(0, int(target_index)), len(points), len(levels)
    )
    verified_points = [tuple(point) for point in points[:prefix_count]]
    verified_levels = list(levels[:prefix_count])
    current_point = tuple(pose[:3])
    if not verified_points or math.dist(verified_points[-1], current_point) > 1e-6:
        verified_points.append(current_point)
        verified_levels.append(1)
    return verified_points, verified_levels


def build_verified_return_route(
    pose, verified_points, verified_levels, floor_z, floor_level
):
    """从当前悬停点反转全部已验证路径，异常时才使用同点垂直下降兜底。"""
    recovery_points = [tuple(pose[:3])]
    recovery_levels = [1]
    for point, level in reversed(
        list(zip(verified_points, verified_levels))
    ):
        point = tuple(point)
        if math.dist(recovery_points[-1], point) < 1e-6:
            continue
        recovery_points.append(point)
        recovery_levels.append(level)
    if recovery_levels[-1] > 0:
        recovery_points.append((pose[0], pose[1], floor_z))
        recovery_levels.append(floor_level)
    return recovery_points, recovery_levels


class HybridGrid:
    def __init__(self, map_msg, cloud_msg, params):
        self.map_msg = map_msg
        self.resolution = params["resolution"]
        self.robot_radius = params["robot_radius"]
        self.vertical_margin = params["vertical_margin"]
        self.flight_levels = params["flight_levels"]
        self.max_occupancy_z = params.get(
            "max_occupancy_z", max(self.flight_levels) + self.vertical_margin + 0.3
        )
        self.cloud_translation = params.get("cloud_translation", (0.0, 0.0, 0.0))
        self.cloud_rotation = params.get("cloud_rotation", (0.0, 0.0, 0.0, 1.0))
        self.abort_check = params.get("abort_check")
        self.origin_x = map_msg.info.origin.position.x
        self.origin_y = map_msg.info.origin.position.y
        width_m = map_msg.info.width * map_msg.info.resolution
        height_m = map_msg.info.height * map_msg.info.resolution
        self.width = max(1, int(math.floor(width_m / self.resolution)))
        self.height = max(1, int(math.floor(height_m / self.resolution)))
        self.ground_free = [False] * (self.width * self.height)
        self.known_xy = [False] * (self.width * self.height)
        self.occupied_air = set()
        self.air_points = []
        self.air_point_cell_size = max(0.10, self.robot_radius)
        self.air_point_columns = {}
        self.landing_surface_tolerance = max(
            self.resolution,
            float(params.get("landing_surface_tolerance", 0.18)),
        )
        self._build_ground()
        self._build_air_occupancy(cloud_msg)

    def flat(self, ix, iy):
        return iy * self.width + ix

    def in_bounds(self, ix, iy):
        return 0 <= ix < self.width and 0 <= iy < self.height

    def world(self, ix, iy):
        return (
            self.origin_x + (ix + 0.5) * self.resolution,
            self.origin_y + (iy + 0.5) * self.resolution,
        )

    def index(self, x, y):
        return (
            int(math.floor((x - self.origin_x) / self.resolution)),
            int(math.floor((y - self.origin_y) / self.resolution)),
        )

    def _fine_value(self, x, y):
        fine_x = int(math.floor((x - self.map_msg.info.origin.position.x) / self.map_msg.info.resolution))
        fine_y = int(math.floor((y - self.map_msg.info.origin.position.y) / self.map_msg.info.resolution))
        if not (0 <= fine_x < self.map_msg.info.width and 0 <= fine_y < self.map_msg.info.height):
            return -1
        return self.map_msg.data[fine_y * self.map_msg.info.width + fine_x]

    def _build_ground(self):
        sample_step = max(0.05, self.map_msg.info.resolution)
        radius_steps = int(math.ceil(self.robot_radius / sample_step))
        for iy in range(self.height):
            if self.abort_check is not None:
                self.abort_check()
            for ix in range(self.width):
                x, y = self.world(ix, iy)
                center_value = self._fine_value(x, y)
                self.known_xy[self.flat(ix, iy)] = center_value >= 0
                if center_value < 0 or center_value > 25:
                    continue
                free = True
                for dy in range(-radius_steps, radius_steps + 1):
                    for dx in range(-radius_steps, radius_steps + 1):
                        if dx * dx + dy * dy > radius_steps * radius_steps:
                            continue
                        value = self._fine_value(x + dx * sample_step, y + dy * sample_step)
                        if value < 0 or value > 35:
                            free = False
                            break
                    if not free:
                        break
                self.ground_free[self.flat(ix, iy)] = free

    def _build_air_occupancy(self, cloud_msg):
        if cloud_msg is None:
            return
        raw = set()
        max_z = self.max_occupancy_z
        for point_index, point in enumerate(
            point_cloud2.read_points(
                cloud_msg,
                field_names=("x", "y", "z"),
                skip_nans=True,
            )
        ):
            if self.abort_check is not None and point_index % 256 == 0:
                self.abort_check()
            rotated = rotate_vector(self.cloud_rotation, point)
            x = rotated[0] + self.cloud_translation[0]
            y = rotated[1] + self.cloud_translation[1]
            z = rotated[2] + self.cloud_translation[2]
            if z < -0.25 or z > max_z:
                continue
            ix, iy = self.index(x, y)
            if not self.in_bounds(ix, iy):
                continue
            point_value = (float(x), float(y), float(z))
            self.air_points.append(point_value)
            key = (
                int(math.floor(x / self.air_point_cell_size)),
                int(math.floor(y / self.air_point_cell_size)),
            )
            self.air_point_columns.setdefault(key, []).append(point_value)
            iz = int(round(z / self.resolution))
            raw.add((ix, iy, iz))

        inflate_xy = int(math.ceil(self.robot_radius / self.resolution))
        inflate_z = int(math.ceil(self.vertical_margin / self.resolution))
        for raw_index, (ix, iy, iz) in enumerate(raw):
            if self.abort_check is not None and raw_index % 256 == 0:
                self.abort_check()
            for dz in range(-inflate_z, inflate_z + 1):
                for dy in range(-inflate_xy, inflate_xy + 1):
                    for dx in range(-inflate_xy, inflate_xy + 1):
                        if dx * dx + dy * dy > inflate_xy * inflate_xy:
                            continue
                        self.occupied_air.add((ix + dx, iy + dy, iz + dz))

    def is_ground_free(self, ix, iy):
        return self.in_bounds(ix, iy) and self.ground_free[self.flat(ix, iy)]

    def is_landing_free(
        self,
        ix,
        iy,
        floor_index,
        ground_heights,
        landing_clearance,
        flight_z=None,
    ):
        if not self.is_ground_free(ix, iy):
            return False
        world_x, world_y = self.world(ix, iy)
        floor_z = ground_heights[floor_index]
        top_z = (
            floor_z + landing_clearance
            if flight_z is None
            else max(floor_z + landing_clearance, flight_z)
        )
        return self.is_vertical_column_free(world_x, world_y, floor_z, top_z)

    def is_air_free(self, ix, iy, level):
        if not self.in_bounds(ix, iy) or not (1 <= level <= len(self.flight_levels)):
            return False
        if not self.known_xy[self.flat(ix, iy)]:
            return False
        z = self.flight_levels[level - 1]
        iz = int(round(z / self.resolution))
        return (ix, iy, iz) not in self.occupied_air

    def is_air_point_free(self, x, y, z, require_known=True):
        ix, iy = self.index(x, y)
        if not self.in_bounds(ix, iy):
            return False
        if require_known and not self.known_xy[self.flat(ix, iy)]:
            return False
        iz = int(round(z / self.resolution))
        return (ix, iy, iz) not in self.occupied_air

    def is_air_point_free_precise(
        self, x, y, z, horizontal_clearance, vertical_clearance
    ):
        if not self.air_points:
            return self.is_air_point_free(x, y, z, require_known=False)
        cell_size = self.air_point_cell_size
        center_x = int(math.floor(x / cell_size))
        center_y = int(math.floor(y / cell_size))
        cell_radius = int(math.ceil(horizontal_clearance / cell_size))
        radius_squared = horizontal_clearance * horizontal_clearance
        for offset_x in range(-cell_radius, cell_radius + 1):
            for offset_y in range(-cell_radius, cell_radius + 1):
                for obstacle_x, obstacle_y, obstacle_z in self.air_point_columns.get(
                    (center_x + offset_x, center_y + offset_y), ()
                ):
                    if abs(obstacle_z - z) > vertical_clearance:
                        continue
                    if (
                        (obstacle_x - x) ** 2 + (obstacle_y - y) ** 2
                        <= radius_squared
                    ):
                        return False
        return True

    def is_vertical_column_free(
        self, x, y, floor_z, top_z, horizontal_clearance=None
    ):
        if not self.air_points:
            return True
        clearance = max(
            self.robot_radius,
            self.robot_radius if horizontal_clearance is None else horizontal_clearance,
        )
        cell_size = self.air_point_cell_size
        center_x = int(math.floor(x / cell_size))
        center_y = int(math.floor(y / cell_size))
        cell_radius = int(math.ceil(clearance / cell_size))
        radius_squared = clearance * clearance
        # 地板本身会形成占据点，因此从地板容差以上才检查，避免把正常承载面误判为障碍。
        minimum_z = floor_z + self.landing_surface_tolerance
        maximum_z = top_z + self.vertical_margin
        for offset_x in range(-cell_radius, cell_radius + 1):
            for offset_y in range(-cell_radius, cell_radius + 1):
                for obstacle_x, obstacle_y, obstacle_z in self.air_point_columns.get(
                    (center_x + offset_x, center_y + offset_y), ()
                ):
                    if not (minimum_z < obstacle_z <= maximum_z):
                        continue
                    if (
                        (obstacle_x - x) ** 2 + (obstacle_y - y) ** 2
                        <= radius_squared
                    ):
                        return False
        return True

    def ground_risk(self, ix, iy):
        for radius in range(1, 4):
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if max(abs(dx), abs(dy)) != radius:
                        continue
                    if not self.is_ground_free(ix + dx, iy + dy):
                        return (4.0 - radius) / 3.0
        return 0.0

    def air_risk(self, ix, iy, level):
        if not (1 <= level <= len(self.flight_levels)):
            return 1.0
        iz = int(round(self.flight_levels[level - 1] / self.resolution))
        for radius in range(1, 4):
            for dz in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        if max(abs(dx), abs(dy), abs(dz)) != radius:
                            continue
                        if (ix + dx, iy + dy, iz + dz) in self.occupied_air:
                            return (4.0 - radius) / 3.0
        return 0.0

    def nearest_ground(self, x, y, max_radius=1.0):
        center = self.index(x, y)
        max_cells = int(math.ceil(max_radius / self.resolution))
        best = None
        for radius in range(max_cells + 1):
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if max(abs(dx), abs(dy)) != radius:
                        continue
                    ix = center[0] + dx
                    iy = center[1] + dy
                    if not self.is_ground_free(ix, iy):
                        continue
                    wx, wy = self.world(ix, iy)
                    distance = math.hypot(wx - x, wy - y)
                    if best is None or distance < best[0]:
                        best = (distance, ix, iy)
            if best is not None:
                return best[1], best[2]
        return None


class BimodalOctomapPlanner:
    def __init__(self):
        self.ground_map_topic = rospy.get_param("~ground_map_topic", "/map")
        self.resolution = rospy.get_param("~resolution", 0.20)
        self.robot_radius = rospy.get_param("~robot_radius", 0.21)
        self.vertical_margin = rospy.get_param("~vertical_margin", 0.13)
        self.min_flight_height = rospy.get_param("~min_flight_height", 0.45)
        self.max_flight_height = rospy.get_param("~max_flight_height", 1.25)
        self.flight_height_step = rospy.get_param("~flight_height_step", 0.20)
        self.ground_speed = rospy.get_param("~ground_speed", 0.9)
        self.flight_speed = rospy.get_param("~flight_speed", 1.5)
        self.vertical_speed = rospy.get_param("~vertical_speed", 0.5)
        self.ground_move_w = rospy.get_param("~ground_move_w", 18.0)
        self.hover_w = rospy.get_param("~hover_w", 60.0)
        self.flight_move_w = rospy.get_param("~flight_move_w", 72.0)
        self.battery_wh = rospy.get_param("~battery_wh", 29.97)
        self.time_weight = rospy.get_param("~time_weight", 0.35)
        self.energy_weight = rospy.get_param("~energy_weight", 0.45)
        self.risk_weight = rospy.get_param("~risk_weight", 0.15)
        self.switch_weight = rospy.get_param("~switch_weight", 0.05)
        self.energy_reference_wh = rospy.get_param("~energy_reference_wh", 0.50)
        self.reserve_soc = rospy.get_param("~reserve_soc", 0.15)
        self.takeoff_settle_s = rospy.get_param("~takeoff_settle_s", 1.2)
        self.landing_settle_s = rospy.get_param("~landing_settle_s", 0.8)
        self.max_expansions = int(rospy.get_param("~max_expansions", 180000))
        self.ground_z = rospy.get_param("~ground_z", 0.0)
        self.ground_heights = [float(value) for value in rospy.get_param("~ground_heights", [self.ground_z, 3.025])]
        self.floor_takeoff_clearance = rospy.get_param("~floor_takeoff_clearance", 0.38)
        self.floor_landing_window = rospy.get_param("~floor_landing_window", 0.48)
        self.transition_support_radius = rospy.get_param(
            "~transition_support_radius", 0.34
        )
        self.stair_corridor_validation_tolerance = float(
            rospy.get_param("~stair_corridor_validation_tolerance", 0.24)
        )
        self.stair_corridor_clearance = float(
            rospy.get_param("~stair_corridor_clearance", self.robot_radius)
        )
        self.transition_corridor_enabled = bool(
            rospy.get_param("~transition_corridor_enabled", True)
        )
        self.transition_corridor_resolution = max(
            self.resolution,
            float(rospy.get_param("~transition_corridor_resolution", 0.24)),
        )
        self.transition_corridor_horizontal_inflation = max(
            0,
            int(
                rospy.get_param(
                    "~transition_corridor_horizontal_inflation", 1
                )
            ),
        )
        self.transition_corridor_vertical_inflation = max(
            0,
            int(
                rospy.get_param(
                    "~transition_corridor_vertical_inflation", 0
                )
            ),
        )
        self.transition_corridor_max_expansions = max(
            1000,
            int(
                rospy.get_param(
                    "~transition_corridor_max_expansions", 60000
                )
            ),
        )
        self.transition_corridor_endpoint_radius = max(
            1,
            int(
                rospy.get_param(
                    "~transition_corridor_endpoint_radius", 1
                )
            ),
        )
        self.transition_corridor_exit_height = max(
            self.floor_takeoff_clearance,
            float(
                rospy.get_param("~transition_corridor_exit_height", 0.48)
            ),
        )
        self.transition_corridor_min_horizontal_travel = max(
            0.40,
            float(
                rospy.get_param(
                    "~transition_corridor_min_horizontal_travel", 1.20
                )
            ),
        )
        self.transition_corridor_min_horizontal_extent = max(
            0.30,
            float(
                rospy.get_param(
                    "~transition_corridor_min_horizontal_extent", 0.80
                )
            ),
        )
        self.transition_corridor_min_horizontal_levels = max(
            2,
            int(
                rospy.get_param(
                    "~transition_corridor_min_horizontal_levels", 4
                )
            ),
        )
        self.transition_corridor_min_horizontal_height_fraction = min(
            1.0,
            max(
                0.10,
                float(
                    rospy.get_param(
                        "~transition_corridor_min_horizontal_height_fraction",
                        0.45,
                    )
                ),
            ),
        )
        self.transition_corridor_max_vertical_run = max(
            self.transition_corridor_resolution,
            float(
                rospy.get_param(
                    "~transition_corridor_max_vertical_run", 0.90
                )
            ),
        )
        self.transition_terminal_min_probe_stages = max(
            1,
            int(
                rospy.get_param(
                    "~transition_terminal_min_probe_stages", 2
                )
            ),
        )
        self.transition_terminal_max_floor_gap = max(
            self.transition_corridor_resolution,
            float(
                rospy.get_param(
                    "~transition_terminal_max_floor_gap", 0.70
                )
            ),
        )
        self.transition_terminal_landing_radius = max(
            self.transition_corridor_resolution,
            float(
                rospy.get_param(
                    "~transition_terminal_landing_radius", 1.80
                )
            ),
        )
        self.transition_terminal_min_landing_goals = max(
            2,
            int(
                rospy.get_param(
                    "~transition_terminal_min_landing_goals", 4
                )
            ),
        )
        self.transition_terminal_max_corridor_cost = max(
            self.transition_terminal_landing_radius,
            float(
                rospy.get_param(
                    "~transition_terminal_max_corridor_cost", 3.20
                )
            ),
        )
        self.transition_terminal_max_descent = max(
            0.0,
            float(
                rospy.get_param(
                    "~transition_terminal_max_descent", 0.18
                )
            ),
        )
        self.transition_probe_continuation_goal_radius = max(
            self.transition_corridor_resolution,
            float(
                rospy.get_param(
                    "~transition_probe_continuation_goal_radius", 1.80
                )
            ),
        )
        self.transition_probe_continuation_path_radius = max(
            self.transition_probe_continuation_goal_radius,
            float(
                rospy.get_param(
                    "~transition_probe_continuation_path_radius", 2.20
                )
            ),
        )
        self.transition_probe_continuation_max_descent = max(
            0.0,
            float(
                rospy.get_param(
                    "~transition_probe_continuation_max_descent", 0.18
                )
            ),
        )
        self.transition_probe_retry_radius_growth = max(
            0.0,
            float(
                rospy.get_param(
                    "~transition_probe_retry_radius_growth", 0.30
                )
            ),
        )
        self.transition_probe_continuation_max_goal_radius = max(
            self.transition_probe_continuation_goal_radius,
            float(
                rospy.get_param(
                    "~transition_probe_continuation_max_goal_radius", 2.40
                )
            ),
        )
        self.transition_probe_continuation_max_path_radius = max(
            self.transition_probe_continuation_path_radius,
            float(
                rospy.get_param(
                    "~transition_probe_continuation_max_path_radius", 2.80
                )
            ),
        )
        self.inferred_surface_free_radius = max(
            0.10,
            float(rospy.get_param("~inferred_surface_free_radius", 0.20)),
        )
        self.inferred_surface_min_free_points = max(
            1,
            int(rospy.get_param("~inferred_surface_min_free_points", 2)),
        )
        self.transition_probe_enabled = bool(
            rospy.get_param("~transition_probe_enabled", True)
        )
        self.transition_probe_min_surface_rise = max(
            0.08,
            float(
                rospy.get_param("~transition_probe_min_surface_rise", 0.16)
            ),
        )
        self.transition_probe_min_support_drop = max(
            0.20,
            float(
                rospy.get_param("~transition_probe_min_support_drop", 0.32)
            ),
        )
        self.transition_probe_max_support_drop = max(
            self.transition_probe_min_support_drop,
            float(
                rospy.get_param("~transition_probe_max_support_drop", 0.90)
            ),
        )
        self.transition_probe_support_radius = max(
            0.08,
            float(rospy.get_param("~transition_probe_support_radius", 0.18)),
        )
        self.transition_probe_min_vertical_gain = max(
            0.16,
            float(
                rospy.get_param("~transition_probe_min_vertical_gain", 0.28)
            ),
        )
        self.transition_probe_max_vertical_gain = max(
            self.transition_probe_min_vertical_gain,
            float(
                rospy.get_param("~transition_probe_max_vertical_gain", 0.95)
            ),
        )
        self.transition_probe_path_cost_weight = max(
            0.0,
            float(
                rospy.get_param("~transition_probe_path_cost_weight", 0.04)
            ),
        )
        self.transition_probe_profile_radius = max(
            0.60,
            float(rospy.get_param("~transition_probe_profile_radius", 1.20)),
        )
        self.transition_probe_profile_min_cells = max(
            5,
            int(rospy.get_param("~transition_probe_profile_min_cells", 8)),
        )
        self.transition_probe_profile_min_levels = max(
            3,
            int(rospy.get_param("~transition_probe_profile_min_levels", 4)),
        )
        self.transition_probe_profile_min_span = max(
            0.20,
            float(rospy.get_param("~transition_probe_profile_min_span", 0.28)),
        )
        self.transition_probe_profile_max_residual = max(
            0.06,
            float(
                rospy.get_param(
                    "~transition_probe_profile_max_residual", 0.14
                )
            ),
        )
        self.transition_probe_profile_min_width_stddev = max(
            0.10,
            float(
                rospy.get_param(
                    "~transition_probe_profile_min_width_stddev", 0.18
                )
            ),
        )
        self.transition_probe_profile_min_longitudinal_extent = max(
            0.50,
            float(
                rospy.get_param(
                    "~transition_probe_profile_min_longitudinal_extent", 0.85
                )
            ),
        )
        self.transition_probe_profile_min_longitudinal_bins = max(
            3,
            int(
                rospy.get_param(
                    "~transition_probe_profile_min_longitudinal_bins", 5
                )
            ),
        )
        self.transition_probe_profile_min_samples_per_longitudinal_bin = max(
            1,
            int(
                rospy.get_param(
                    "~transition_probe_profile_min_samples_per_longitudinal_bin",
                    2,
                )
            ),
        )
        self.transition_probe_profile_max_height_reversal = min(
            0.15,
            max(
                0.0,
                float(
                    rospy.get_param(
                        "~transition_probe_profile_max_height_reversal", 0.07
                    )
                ),
            ),
        )
        self.transition_probe_profile_min_well_supported_levels = max(
            2,
            int(
                rospy.get_param(
                    "~transition_probe_profile_min_well_supported_levels", 4
                )
            ),
        )
        self.transition_probe_profile_min_samples_per_height_level = max(
            1,
            int(
                rospy.get_param(
                    "~transition_probe_profile_min_samples_per_height_level", 2
                )
            ),
        )
        self.transition_probe_profile_max_height_level_fraction = min(
            1.0,
            max(
                0.10,
                float(
                    rospy.get_param(
                        "~transition_probe_profile_max_height_level_fraction",
                        0.55,
                    )
                ),
            ),
        )
        self.transition_probe_profile_min_height_level_entropy = min(
            1.0,
            max(
                0.0,
                float(
                    rospy.get_param(
                        "~transition_probe_profile_min_height_level_entropy",
                        0.68,
                    )
                ),
            ),
        )
        self.transition_probe_linear_profile_enabled = bool(
            rospy.get_param("~transition_probe_linear_profile_enabled", True)
        )
        self.transition_probe_linear_profile_min_cells = max(
            5,
            int(
                rospy.get_param(
                    "~transition_probe_linear_profile_min_cells", 6
                )
            ),
        )
        self.transition_probe_linear_profile_min_span = max(
            0.30,
            float(
                rospy.get_param(
                    "~transition_probe_linear_profile_min_span", 0.50
                )
            ),
        )
        self.transition_probe_linear_profile_max_width_stddev = max(
            0.05,
            float(
                rospy.get_param(
                    "~transition_probe_linear_profile_max_width_stddev", 0.16
                )
            ),
        )
        self.transition_probe_linear_profile_min_longitudinal_extent = max(
            0.70,
            float(
                rospy.get_param(
                    "~transition_probe_linear_profile_min_longitudinal_extent",
                    0.95,
                )
            ),
        )
        self.transition_probe_linear_profile_min_samples_per_longitudinal_bin = max(
            1,
            int(
                rospy.get_param(
                    "~transition_probe_linear_profile_min_samples_per_longitudinal_bin",
                    1,
                )
            ),
        )
        self.transition_probe_linear_profile_max_height_reversal = min(
            0.15,
            max(
                0.0,
                float(
                    rospy.get_param(
                        "~transition_probe_linear_profile_max_height_reversal",
                        0.08,
                    )
                ),
            ),
        )
        self.transition_probe_linear_profile_min_longitudinal_gain = max(
            0.25,
            float(
                rospy.get_param(
                    "~transition_probe_linear_profile_min_longitudinal_gain",
                    0.40,
                )
            ),
        )
        self.transition_terminal_probe_radius = max(
            self.transition_corridor_resolution,
            float(
                rospy.get_param(
                    "~transition_terminal_probe_radius", 1.35
                )
            ),
        )
        self.transition_terminal_probe_min_support_gain = max(
            0.0,
            float(
                rospy.get_param(
                    "~transition_terminal_probe_min_support_gain", 0.08
                )
            ),
        )
        self.transition_terminal_probe_neighborhood_radius = max(
            self.transition_corridor_resolution,
            float(
                rospy.get_param(
                    "~transition_terminal_probe_neighborhood_radius", 0.60
                )
            ),
        )
        self.transition_terminal_probe_min_neighbors = max(
            2,
            int(
                rospy.get_param(
                    "~transition_terminal_probe_min_neighbors", 4
                )
            ),
        )
        self.transition_terminal_probe_min_extent = max(
            self.transition_corridor_resolution,
            float(
                rospy.get_param(
                    "~transition_terminal_probe_min_extent", 0.36
                )
            ),
        )
        self.transition_terminal_probe_max_support_span = max(
            0.05,
            float(
                rospy.get_param(
                    "~transition_terminal_probe_max_support_span", 0.55
                )
            ),
        )
        self.transition_terminal_probe_below_floor_tolerance = max(
            0.0,
            float(
                rospy.get_param(
                    "~transition_terminal_probe_below_floor_tolerance", 0.30
                )
            ),
        )
        self.transition_terminal_probe_above_floor_tolerance = max(
            0.0,
            float(
                rospy.get_param(
                    "~transition_terminal_probe_above_floor_tolerance", 0.12
                )
            ),
        )
        self.transition_continuation_min_support_above_current = max(
            0.0,
            float(
                rospy.get_param(
                    "~transition_continuation_min_support_above_current",
                    0.04,
                )
            ),
        )
        self.transition_continuation_min_support_levels = max(
            2,
            int(
                rospy.get_param(
                    "~transition_continuation_min_support_levels", 3
                )
            ),
        )
        self.transition_continuation_min_support_span = max(
            0.05,
            float(
                rospy.get_param(
                    "~transition_continuation_min_support_span", 0.18
                )
            ),
        )
        self.transition_continuation_support_level_resolution = max(
            0.05,
            float(
                rospy.get_param(
                    "~transition_continuation_support_level_resolution",
                    0.10,
                )
            ),
        )
        self.transition_ceiling_escape_min_horizontal = max(
            self.transition_corridor_resolution,
            float(
                rospy.get_param(
                    "~transition_ceiling_escape_min_horizontal", 0.48
                )
            ),
        )
        self.transition_probe_dwell = rospy.Duration(
            max(
                1.0,
                float(rospy.get_param("~transition_probe_dwell_seconds", 4.6)),
            )
        )
        self.transition_probe_retry_dwell = rospy.Duration(
            max(
                1.0,
                float(
                    rospy.get_param(
                        "~transition_probe_retry_dwell_seconds", 4.6
                    )
                ),
            )
        )
        self.transition_probe_aggressive_dwell = rospy.Duration(
            max(
                1.0,
                float(
                    rospy.get_param(
                        "~transition_probe_aggressive_dwell_seconds", 2.8
                    )
                ),
            )
        )
        self.transition_probe_scan_period = max(
            0.40,
            float(rospy.get_param("~transition_probe_scan_period_seconds", 0.72)),
        )
        self.transition_probe_scan_yaw_step = min(
            0.90,
            max(
                0.10,
                float(rospy.get_param("~transition_probe_scan_yaw_step", 0.45)),
            ),
        )
        self.transition_probe_turn_scan_min_stages = max(
            1,
            int(
                rospy.get_param(
                    "~transition_probe_turn_scan_min_stages", 2
                )
            ),
        )
        self.transition_probe_turn_scan_yaw_step = min(
            math.pi,
            max(
                0.40,
                float(
                    rospy.get_param(
                        "~transition_probe_turn_scan_yaw_step",
                        math.pi / 3.0,
                    )
                ),
            ),
        )
        self.transition_probe_max_stages = max(
            1, int(rospy.get_param("~transition_probe_max_stages", 7))
        )
        self.transition_probe_no_progress_replans = max(
            0,
            int(
                rospy.get_param(
                    "~transition_probe_no_progress_replans", 3
                )
            ),
        )
        self.escape_flight_height = max(
            self.floor_takeoff_clearance,
            float(rospy.get_param("~escape_flight_height", 0.72)),
        )
        self.stair_detection_enabled = bool(
            rospy.get_param("~stair_detection_enabled", True)
        )
        self.visual_stair_hint_enabled = bool(
            rospy.get_param("~visual_stair_hint_enabled", True)
        )
        self.visual_stair_hint_min_confidence = min(
            1.0,
            max(
                0.0,
                float(
                    rospy.get_param(
                        "~visual_stair_hint_min_confidence", 0.55
                    )
                ),
            ),
        )
        self.visual_stair_hint_radius = max(
            self.resolution,
            float(rospy.get_param("~visual_stair_hint_radius", 2.50)),
        )
        self.visual_stair_hint_timeout = rospy.Duration(
            max(0.5, float(rospy.get_param("~visual_stair_hint_timeout", 30.0)))
        )
        self.visual_stair_confirmation_memory_timeout = rospy.Duration(
            max(
                self.visual_stair_hint_timeout.to_sec(),
                float(
                    rospy.get_param(
                        "~visual_stair_confirmation_memory_timeout", 240.0
                    )
                ),
            )
        )
        self.visual_stair_confirmation_count = max(
            1, int(rospy.get_param("~visual_stair_confirmation_count", 2))
        )
        self.visual_stair_aggressive_confidence = min(
            1.0,
            max(
                self.visual_stair_hint_min_confidence,
                float(
                    rospy.get_param(
                        "~visual_stair_aggressive_confidence", 0.75
                    )
                ),
            ),
        )
        self.visual_stair_aggressive_confirmation_count = max(
            1,
            int(
                rospy.get_param(
                    "~visual_stair_aggressive_confirmation_count", 1
                )
            ),
        )
        self.visual_stair_aggressive_sparse_confirmation_count = max(
            self.visual_stair_aggressive_confirmation_count,
            int(
                rospy.get_param(
                    "~visual_stair_aggressive_sparse_confirmation_count", 2
                )
            ),
        )
        self.visual_stair_direction_commitment_enabled = bool(
            rospy.get_param(
                "~visual_stair_direction_commitment_enabled", True
            )
        )
        self.visual_stair_direction_min_confidence = min(
            1.0,
            max(
                self.visual_stair_hint_min_confidence,
                float(
                    rospy.get_param(
                        "~visual_stair_direction_min_confidence", 0.70
                    )
                ),
            ),
        )
        self.visual_stair_direction_min_forward = max(
            self.transition_corridor_resolution,
            float(
                rospy.get_param(
                    "~visual_stair_direction_min_forward", 0.12
                )
            ),
        )
        self.visual_stair_direction_max_forward = max(
            self.visual_stair_direction_min_forward,
            float(
                rospy.get_param(
                    "~visual_stair_direction_max_forward", 0.78
                )
            ),
        )
        self.visual_stair_direction_max_lateral = max(
            self.transition_corridor_resolution,
            float(
                rospy.get_param(
                    "~visual_stair_direction_max_lateral", 0.42
                )
            ),
        )
        self.visual_stair_direction_min_vertical_gain = max(
            self.transition_corridor_resolution,
            float(
                rospy.get_param(
                    "~visual_stair_direction_min_vertical_gain", 0.16
                )
            ),
        )
        self.visual_stair_direction_max_vertical_gain = max(
            self.visual_stair_direction_min_vertical_gain,
            float(
                rospy.get_param(
                    "~visual_stair_direction_max_vertical_gain", 0.56
                )
            ),
        )
        self.visual_stair_direction_desired_forward = min(
            self.visual_stair_direction_max_forward,
            max(
                self.visual_stair_direction_min_forward,
                float(
                    rospy.get_param(
                        "~visual_stair_direction_desired_forward", 0.46
                    )
                ),
            ),
        )
        self.visual_stair_direction_desired_vertical_gain = min(
            self.visual_stair_direction_max_vertical_gain,
            max(
                self.visual_stair_direction_min_vertical_gain,
                float(
                    rospy.get_param(
                        "~visual_stair_direction_desired_vertical_gain", 0.38
                    )
                ),
            ),
        )
        # 复式折返楼梯在中间平台会改变方向。只有高置信度视觉已经与 ToF 联合
        # 确认、并且机器人实际完成多段爬升后，才允许用局部真实支撑点绕过
        # “必须继续沿入口方向”的限制。
        self.transition_turn_commitment_enabled = bool(
            rospy.get_param("~transition_turn_commitment_enabled", True)
        )
        self.transition_turn_commitment_min_probe_stages = max(
            2,
            int(
                rospy.get_param(
                    "~transition_turn_commitment_min_probe_stages", 2
                )
            ),
        )
        self.transition_turn_commitment_min_confidence = min(
            1.0,
            max(
                self.visual_stair_aggressive_confidence,
                float(
                    rospy.get_param(
                        "~transition_turn_commitment_min_confidence", 0.78
                    )
                ),
            ),
        )
        self.transition_turn_commitment_min_horizontal = max(
            0.0,
            float(
                rospy.get_param(
                    "~transition_turn_commitment_min_horizontal", 0.10
                )
            ),
        )
        self.transition_turn_commitment_max_horizontal = max(
            self.transition_turn_commitment_min_horizontal,
            float(
                rospy.get_param(
                    "~transition_turn_commitment_max_horizontal", 1.65
                )
            ),
        )
        self.transition_turn_commitment_min_vertical_gain = max(
            self.transition_corridor_resolution,
            float(
                rospy.get_param(
                    "~transition_turn_commitment_min_vertical_gain", 0.16
                )
            ),
        )
        self.transition_turn_commitment_max_vertical_gain = max(
            self.transition_turn_commitment_min_vertical_gain,
            float(
                rospy.get_param(
                    "~transition_turn_commitment_max_vertical_gain", 0.78
                )
            ),
        )
        self.transition_turn_commitment_desired_horizontal = min(
            self.transition_turn_commitment_max_horizontal,
            max(
                self.transition_turn_commitment_min_horizontal,
                float(
                    rospy.get_param(
                        "~transition_turn_commitment_desired_horizontal", 1.05
                    )
                ),
            ),
        )
        self.transition_turn_commitment_desired_vertical_gain = min(
            self.transition_turn_commitment_max_vertical_gain,
            max(
                self.transition_turn_commitment_min_vertical_gain,
                float(
                    rospy.get_param(
                        "~transition_turn_commitment_desired_vertical_gain", 0.46
                    )
                ),
            ),
        )
        self.transition_turn_commitment_min_support_relative_height = float(
            rospy.get_param(
                "~transition_turn_commitment_min_support_relative_height",
                -0.12,
            )
        )
        self.visual_stair_registered_min_observations = max(
            1,
            int(
                rospy.get_param(
                    "~visual_stair_registered_min_observations", 6
                )
            ),
        )
        self.visual_stair_probe_bonus = max(
            0.0, float(rospy.get_param("~visual_stair_probe_bonus", 1.20))
        )
        self.visual_stair_gate_when_available = bool(
            rospy.get_param("~visual_stair_gate_when_available", True)
        )
        self.transition_candidate_require_visual_confirmation = bool(
            rospy.get_param(
                "~transition_candidate_require_visual_confirmation", True
            )
        )
        # 竖井检测适合电梯井，但在复式楼梯场景里会把墙角和破碎楼板拼成假通道。
        # 保留实现供明确需要竖井的场景开启，默认只接受有水平上升结构的在线证据。
        self.vertical_shaft_transition_enabled = bool(
            rospy.get_param("~vertical_shaft_transition_enabled", False)
        )
        self.transition_candidate_confirmation_count = max(
            1,
            int(
                rospy.get_param(
                    "~transition_candidate_confirmation_count", 3
                )
            ),
        )
        self.transition_candidate_confirmation_radius = max(
            self.resolution,
            float(
                rospy.get_param(
                    "~transition_candidate_confirmation_radius", 0.55
                )
            ),
        )
        self.transition_candidate_min_viewpoint_translation = max(
            0.0,
            float(
                rospy.get_param(
                    "~transition_candidate_min_viewpoint_translation", 0.65
                )
            ),
        )
        self.transition_candidate_min_viewpoint_yaw = max(
            0.0,
            float(
                rospy.get_param(
                    "~transition_candidate_min_viewpoint_yaw", 0.55
                )
            ),
        )
        self.transition_candidate_confirmation_timeout = rospy.Duration(
            max(
                5.0,
                float(
                    rospy.get_param(
                        "~transition_candidate_confirmation_timeout", 90.0
                    )
                ),
            )
        )
        self.transition_candidate_visual_rejection_count = max(
            self.transition_candidate_confirmation_count + 1,
            int(
                rospy.get_param(
                    "~transition_candidate_visual_rejection_count", 6
                )
            ),
        )
        self.transition_strict_geometry_visual_rejection_count = min(
            self.transition_candidate_visual_rejection_count,
            max(
                self.transition_candidate_confirmation_count + 1,
                int(
                    rospy.get_param(
                        "~transition_strict_geometry_visual_rejection_count",
                        4,
                    )
                ),
            ),
        )
        self.transition_confirmation_scan_yaw_step = max(
            self.transition_candidate_min_viewpoint_yaw + 0.05,
            float(
                rospy.get_param(
                    "~transition_confirmation_scan_yaw_step", 0.70
                )
            ),
        )
        self.transition_confirmation_scan_yaw_tolerance = max(
            0.04,
            float(
                rospy.get_param(
                    "~transition_confirmation_scan_yaw_tolerance", 0.12
                )
            ),
        )
        self.transition_confirmation_scan_dwell = rospy.Duration(
            max(
                0.20,
                float(
                    rospy.get_param(
                        "~transition_confirmation_scan_dwell_seconds", 0.60
                    )
                ),
            )
        )
        self.transition_confirmation_scan_max_steps = max(
            self.transition_candidate_visual_rejection_count,
            int(
                rospy.get_param(
                    "~transition_confirmation_scan_max_steps", 12
                )
            ),
        )
        self.transition_confirmation_approach_distance = max(
            self.transition_candidate_min_viewpoint_translation,
            float(
                rospy.get_param(
                    "~transition_confirmation_approach_distance", 1.20
                )
            ),
        )
        self.stair_detection_stride = max(
            self.resolution,
            float(rospy.get_param("~stair_detection_stride", 0.24)),
        )
        self.stair_shaft_clearance = max(
            self.robot_radius,
            float(rospy.get_param("~stair_shaft_clearance", 0.24)),
        )
        self.stair_free_evidence_radius = max(
            self.resolution,
            float(rospy.get_param("~stair_free_evidence_radius", 0.34)),
        )
        self.stair_min_free_bin_fraction = min(
            1.0,
            max(
                0.0,
                float(rospy.get_param("~stair_min_free_bin_fraction", 0.24)),
            ),
        )
        self.stair_min_upper_free_bins = max(
            1, int(rospy.get_param("~stair_min_upper_free_bins", 1))
        )
        self.stair_upper_free_min_height = max(
            0.04,
            float(rospy.get_param("~stair_upper_free_min_height", 0.08)),
        )
        self.stair_upper_approach_margin = max(
            0.05,
            float(rospy.get_param("~stair_upper_approach_margin", 0.20)),
        )
        self.stair_portal_search_radius = max(
            0.5, float(rospy.get_param("~stair_portal_search_radius", 2.20))
        )
        self.stair_portal_min_offset = max(
            0.0, float(rospy.get_param("~stair_portal_min_offset", 1.15))
        )
        self.stair_portal_alignment_cos = min(
            1.0,
            max(
                -1.0,
                float(rospy.get_param("~stair_portal_alignment_cos", 0.20)),
            ),
        )
        self.stair_floor_opening_radius = max(
            self.robot_radius,
            float(rospy.get_param("~stair_floor_opening_radius", 0.28)),
        )
        self.stair_portal_support_radius = max(
            0.10,
            float(rospy.get_param("~stair_portal_support_radius", 0.24)),
        )
        self.stair_portal_min_support_points = max(
            1, int(rospy.get_param("~stair_portal_min_support_points", 8))
        )
        self.stair_portal_min_support_quadrants = min(
            4,
            max(
                1,
                int(rospy.get_param("~stair_portal_min_support_quadrants", 4)),
            ),
        )
        self.stair_portal_min_points_per_quadrant = max(
            1,
            int(rospy.get_param("~stair_portal_min_points_per_quadrant", 2)),
        )
        self.stair_portal_max_support_bias = max(
            0.01,
            float(rospy.get_param("~stair_portal_max_support_bias", 0.045)),
        )
        self.transition_terminal_landing_support_radius = max(
            self.stair_portal_support_radius,
            float(
                rospy.get_param(
                    "~transition_terminal_landing_support_radius", 0.45
                )
            ),
        )
        self.transition_terminal_landing_min_support_points = max(
            self.stair_portal_min_support_points,
            int(
                rospy.get_param(
                    "~transition_terminal_landing_min_support_points", 40
                )
            ),
        )
        self.transition_terminal_landing_min_support_quadrants = max(
            self.stair_portal_min_support_quadrants,
            int(
                rospy.get_param(
                    "~transition_terminal_landing_min_support_quadrants", 4
                )
            ),
        )
        self.transition_terminal_landing_min_points_per_quadrant = max(
            self.stair_portal_min_points_per_quadrant,
            int(
                rospy.get_param(
                    "~transition_terminal_landing_min_points_per_quadrant", 6
                )
            ),
        )
        self.transition_terminal_landing_max_support_bias = max(
            0.0,
            float(
                rospy.get_param(
                    "~transition_terminal_landing_max_support_bias", 0.08
                )
            ),
        )
        self.stair_allow_observed_upper_portal = bool(
            rospy.get_param("~stair_allow_observed_upper_portal", True)
        )
        self.stair_floor_height_tolerance = max(
            0.08,
            float(rospy.get_param("~stair_floor_height_tolerance", 0.18)),
        )
        self.landing_surface_tolerance = max(
            0.10,
            float(rospy.get_param("~landing_surface_tolerance", 0.18)),
        )
        self.stair_entry_height = max(
            self.floor_takeoff_clearance,
            float(rospy.get_param("~stair_entry_height", 0.64)),
        )
        self.transition_ground_takeoff_standoff = max(
            0.0,
            float(
                rospy.get_param(
                    "~transition_ground_takeoff_standoff", 0.85
                )
            ),
        )
        self.transition_terminal_hover_climb_clearance = max(
            0.20,
            float(
                rospy.get_param(
                    "~transition_terminal_hover_climb_clearance", 0.30
                )
            ),
        )
        self.transition_terminal_hover_climb_max_horizontal = max(
            0.30,
            float(
                rospy.get_param(
                    "~transition_terminal_hover_climb_max_horizontal", 0.90
                )
            ),
        )
        self.stair_exit_height = max(
            self.floor_landing_window,
            float(rospy.get_param("~stair_exit_height", 0.58)),
        )
        self.transition_upper_floor_commit_height_tolerance = max(
            0.08,
            float(
                rospy.get_param(
                    "~transition_upper_floor_commit_height_tolerance", 0.18
                )
            ),
        )
        self.transition_upper_floor_commit_max_down_range = max(
            0.10,
            float(
                rospy.get_param(
                    "~transition_upper_floor_commit_max_down_range", 0.40
                )
            ),
        )
        self.transition_upper_floor_commit_samples = max(
            2,
            int(
                rospy.get_param(
                    "~transition_upper_floor_commit_samples", 3
                )
            ),
        )
        self.transition_upper_floor_commit_sensor_timeout = rospy.Duration(
            max(
                0.20,
                float(
                    rospy.get_param(
                        "~transition_upper_floor_commit_sensor_timeout", 0.80
                    )
                ),
            )
        )
        self.transition_upper_floor_rescue_height_margin = max(
            0.20,
            float(
                rospy.get_param(
                    "~transition_upper_floor_rescue_height_margin", 0.80
                )
            ),
        )
        self.transition_upper_floor_rescue_min_probe_stages = max(
            1,
            int(
                rospy.get_param(
                    "~transition_upper_floor_rescue_min_probe_stages", 2
                )
            ),
        )
        self.transition_upper_floor_rescue_replan_limit = max(
            0,
            int(
                rospy.get_param(
                    "~transition_upper_floor_rescue_replan_limit", 5
                )
            ),
        )
        self.transition_upper_floor_rescue_dwell = rospy.Duration(
            max(
                1.0,
                float(
                    rospy.get_param(
                        "~transition_upper_floor_rescue_dwell_seconds", 5.20
                    )
                ),
            )
        )
        self.transition_upper_floor_rescue_goal_radius = max(
            self.transition_probe_continuation_max_goal_radius,
            float(
                rospy.get_param(
                    "~transition_upper_floor_rescue_goal_radius", 3.60
                )
            ),
        )
        self.transition_upper_floor_rescue_probe_radius = max(
            self.transition_terminal_probe_radius,
            min(
                self.transition_upper_floor_rescue_goal_radius,
                float(
                    rospy.get_param(
                        "~transition_upper_floor_rescue_probe_radius", 3.20
                    )
                ),
            ),
        )
        self.transition_upper_floor_rescue_path_radius = max(
            self.transition_upper_floor_rescue_goal_radius,
            float(
                rospy.get_param(
                    "~transition_upper_floor_rescue_path_radius", 4.20
                )
            ),
        )
        self.transition_upper_floor_rescue_landing_radius = max(
            self.transition_terminal_landing_radius,
            float(
                rospy.get_param(
                    "~transition_upper_floor_rescue_landing_radius", 3.60
                )
            ),
        )
        self.transition_upper_floor_rescue_max_corridor_cost = max(
            self.transition_terminal_max_corridor_cost,
            float(
                rospy.get_param(
                    "~transition_upper_floor_rescue_max_corridor_cost", 5.00
                )
            ),
        )
        self.stair_vertical_sample = max(
            0.08, float(rospy.get_param("~stair_vertical_sample", 0.16))
        )
        self.stair_vertical_preserve_min = max(
            0.5,
            float(rospy.get_param("~stair_vertical_preserve_min", 0.80)),
        )
        self.stair_vertical_preserve_xy = max(
            0.05,
            float(rospy.get_param("~stair_vertical_preserve_xy", 0.26)),
        )
        self.stair_probe_ceiling_clearance = max(
            0.25,
            float(rospy.get_param("~stair_probe_ceiling_clearance", 0.32)),
        )
        self.stair_probe_blacklist_radius = max(
            0.4,
            float(rospy.get_param("~stair_probe_blacklist_radius", 2.00)),
        )
        self.stair_probe_cross_source_blacklist_radius = min(
            self.stair_probe_blacklist_radius,
            max(
                0.0,
                float(
                    rospy.get_param(
                        "~stair_probe_cross_source_blacklist_radius", 0.30
                    )
                ),
            ),
        )
        self.bspline_enabled = bool(rospy.get_param("~bspline_enabled", True))
        self.bspline_spacing = float(rospy.get_param("~bspline_spacing", 0.12))
        self.bspline_corner_radius = float(
            rospy.get_param("~bspline_corner_radius", 0.10)
        )
        self.ground_max_accel = float(rospy.get_param("~ground_max_accel", 0.65))
        self.flight_max_accel = float(rospy.get_param("~flight_max_accel", 1.20))
        self.flight_max_lateral_accel = float(
            rospy.get_param("~flight_max_lateral_accel", 1.10)
        )
        self.waypoint_tolerance = rospy.get_param("~waypoint_tolerance", 0.14)
        self.flight_tolerance = rospy.get_param("~flight_tolerance", 0.17)
        self.transition_recovery_flight_tolerance = max(
            float(self.flight_tolerance),
            float(
                rospy.get_param(
                    "~transition_recovery_flight_tolerance", 0.22
                )
            ),
        )
        self.goal_tolerance = rospy.get_param("~goal_tolerance", 0.28)
        self.transition_terminal_landing_xy_tolerance = min(
            float(self.flight_tolerance),
            max(
                0.04,
                float(
                    rospy.get_param(
                        "~transition_terminal_landing_xy_tolerance", 0.12
                    )
                ),
            ),
        )
        self.transition_stall_timeout = rospy.Duration(
            max(4.0, float(rospy.get_param("~transition_stall_timeout", 8.0)))
        )
        self.transition_forward_max_execution_descent = max(
            0.0,
            float(
                rospy.get_param(
                    "~transition_forward_max_execution_descent", 0.04
                )
            ),
        )
        self.transition_stall_local_replan_limit = max(
            0,
            int(
                rospy.get_param(
                    "~transition_stall_local_replan_limit", 2
                )
            ),
        )
        self.transition_progress_distance = max(
            0.02,
            float(rospy.get_param("~transition_progress_distance", 0.06)),
        )
        self.transition_progress_yaw = max(
            0.04,
            float(rospy.get_param("~transition_progress_yaw", 0.12)),
        )
        self.navigation_stall_timeout = rospy.Duration(
            max(4.0, float(rospy.get_param("~navigation_stall_timeout", 12.0)))
        )
        self.navigation_stall_replan_limit = max(
            0, int(rospy.get_param("~navigation_stall_replan_limit", 2))
        )
        self.planning_timeout = rospy.Duration(
            max(1.0, float(rospy.get_param("~planning_timeout_seconds", 12.0)))
        )

        self.flight_levels = []
        height = self.min_flight_height
        while height <= self.max_flight_height + 1e-6:
            self.flight_levels.append(round(height, 4))
            height += self.flight_height_step

        self.lock = threading.RLock()
        self.map_msg = None
        self.map_msgs = {}
        self.cloud_msg = None
        self.free_cloud_msg = None
        self.floor_cloud_msg = None
        self.measured_floor_cloud_msg = None
        self.visual_stair_hint = None
        self.visual_stair_hint_received = rospy.Time(0)
        self.live_visual_stair_hint = None
        self.live_visual_stair_hint_received = rospy.Time(0)
        self.recent_visual_stair_confirmations = []
        self.mapping_completed = False
        self.planning = False
        self.planning_generation = 0
        self.planning_started_at = rospy.Time(0)
        self.planning_thread_context = threading.local()
        self.path_points = []
        self.path_levels = []
        self.path_speeds = []
        self.path_index = 0
        self.goal = None
        self.goal_yaw = 0.0
        self.goal_generation = 0
        self.internal_transition_request = False
        self.internal_escape_request = False
        self.active_route_kind = "navigation"
        # 与 control_active 分离：分段规划和悬停扫描时控制器可能暂时不走航点，
        # 但跨层事务仍然有效，复式管理器不得因此恢复一楼前沿控制。
        self.transition_execution_committed = False
        self.active_stair_corridor = []
        self.active_stair_corridor_trusted = False
        self.last_stair_detection = None
        # 不同空间位置的候选必须分别累计独立视角。单个 pending 状态会在真楼梯
        # 与墙角假候选交替成为最优解时反复归零，导致 NanoDet 已确认的真候选
        # 永远停在 1/3 或 2/3。
        self.transition_candidate_clusters = []
        self.pending_transition_candidate = None
        self.pending_transition_candidate_count = 0
        self.pending_transition_candidate_stamp = rospy.Time(0)
        self.pending_transition_candidate_viewpoints = []
        self.pending_transition_candidate_visual_confirmed = False
        self.pending_transition_candidate_confirmation_required = (
            self.transition_candidate_confirmation_count
        )
        # 达到无视觉响应门槛后，先回到首次证据朝向再做一次最终复核；在这之前
        # 不能把同一楼梯的 ToF 候选提前加入黑名单。
        self.pending_transition_visual_recheck = None
        self.last_trajectory_validation_failure = None
        self.last_transition_mode_text = "detected-shaft hybrid"
        self.rejected_stair_shafts = []
        self.active_transition_start_floor = 0
        self.transition_probe_active = False
        self.transition_probe_plan = False
        self.transition_probe_waiting = False
        self.transition_probe_wait_until = rospy.Time(0)
        self.transition_probe_scan_started = rospy.Time(0)
        self.transition_probe_scan_base_yaw = 0.0
        self.transition_probe_hover_pose = None
        self.transition_probe_ceiling_limited = False
        self.transition_probe_stages = 0
        self.transition_probe_empty_replans = 0
        self.transition_stall_local_replans = 0
        self.transition_verified_points = []
        self.transition_verified_levels = []
        self.transition_recovery = False
        self.transition_recovery_status = ""
        self.transition_confirmation_scan_active = False
        self.transition_confirmation_scan_target = None
        self.transition_confirmation_scan_reached = rospy.Time(0)
        self.transition_confirmation_scan_steps = 0
        self.transition_confirmation_scan_base_yaw = 0.0
        self.transition_confirmation_approach_plan = False
        self.transition_confirmation_approach_yaw = 0.0
        self.transition_confirmation_approach_detection = None
        self.execution_progress_index = 0
        self.execution_progress_pose = None
        self.execution_progress_time = rospy.Time(0)
        self.navigation_stall_replans = 0
        self.ceiling_scan = None
        self.down_scan = None
        self.down_scan_received = rospy.Time(0)
        self.down_scan_generation = 0
        self.upper_floor_commit_count = 0
        self.upper_floor_commit_last_down_generation = -1
        self.upper_floor_landing_committed = False
        self.upper_floor_rescue_replans = 0
        self.upper_floor_rescue_pending = False
        self.last_mode = "hold"
        self.battery_soc = 1.0

        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.path_pub = rospy.Publisher("/bimodal/global_path", Path, queue_size=1, latch=True)
        self.raw_path_pub = rospy.Publisher(
            "/bimodal/raw_path", Path, queue_size=1, latch=True
        )
        self.modes_pub = rospy.Publisher("/bimodal/path_modes", Int32MultiArray, queue_size=1, latch=True)
        self.markers_pub = rospy.Publisher("/bimodal/path_markers", MarkerArray, queue_size=1, latch=True)
        self.status_pub = rospy.Publisher("/bimodal/status", String, queue_size=1, latch=True)
        self.mode_pub = rospy.Publisher("/bimodal/mode", String, queue_size=1, latch=True)
        self.mode_command_pub = rospy.Publisher("/bimodal/mode_command", String, queue_size=1, latch=True)
        self.setpoint_pub = rospy.Publisher("/bimodal/setpoint", PoseStamped, queue_size=1, latch=True)
        self.active_pub = rospy.Publisher("/bimodal/control_active", Bool, queue_size=1, latch=True)
        self.planning_pub = rospy.Publisher(
            "/bimodal/planning_active", Bool, queue_size=1, latch=True
        )
        self.transition_committed_pub = rospy.Publisher(
            "/bimodal/transition_execution_committed",
            Bool,
            queue_size=1,
            latch=True,
        )
        self.succeeded_pub = rospy.Publisher("/bimodal/navigation_succeeded", Bool, queue_size=1, latch=True)
        self.metrics_pub = rospy.Publisher("/bimodal/route_metrics", String, queue_size=1, latch=True)
        self.speed_limit_pub = rospy.Publisher(
            "/bimodal/speed_limit", Float32, queue_size=1, latch=True
        )
        self.speed_profile_pub = rospy.Publisher(
            "/bimodal/speed_profile", Float32MultiArray, queue_size=1, latch=True
        )

        floor_map_topics = rospy.get_param(
            "~floor_map_topics", [self.ground_map_topic]
        )
        self.floor_map_subscribers = []
        for floor_index, topic in enumerate(floor_map_topics):
            self.floor_map_subscribers.append(
                rospy.Subscriber(
                    topic,
                    OccupancyGrid,
                    lambda message, index=floor_index: self.map_callback(message, index),
                    queue_size=1,
                )
            )
        rospy.Subscriber(
            rospy.get_param("~occupied_cloud_topic", "/octomap_point_cloud_centers"),
            PointCloud2,
            self.cloud_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param("~free_cloud_topic", "/self_map/free_voxels"),
            PointCloud2,
            self.free_cloud_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param("~floor_cloud_topic", "/self_map/floor_voxels"),
            PointCloud2,
            self.floor_cloud_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param(
                "~measured_floor_cloud_topic",
                "/self_map/measured_floor_voxels",
            ),
            PointCloud2,
            self.measured_floor_cloud_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param("~visual_stair_hint_topic", "/semantic/stair_hint"),
            String,
            self.visual_stair_hint_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param(
                "~live_visual_stair_hint_topic", "/semantic/stair_hint"
            ),
            String,
            self.live_visual_stair_hint_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param("~mapping_completed_topic", "/active_slam/completed"),
            Bool,
            self.completed_callback,
            queue_size=1,
        )
        rospy.Subscriber("/move_base_simple/goal", PoseStamped, self.goal_callback, queue_size=1)
        rospy.Subscriber(
            rospy.get_param(
                "~internal_transition_goal_topic",
                "/bimodal/internal_transition_goal",
            ),
            PoseStamped,
            self.internal_transition_goal_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param(
                "~internal_escape_goal_topic",
                "/bimodal/internal_escape_goal",
            ),
            PoseStamped,
            self.internal_escape_goal_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param("~battery_soc_topic", "/energy/state_of_charge"),
            Float32,
            self.battery_callback,
            queue_size=1,
        )
        rospy.Subscriber("/tof/up", LaserScan, self.ceiling_callback, queue_size=1)
        rospy.Subscriber("/tof/down", LaserScan, self.down_scan_callback, queue_size=1)
        self.timer = rospy.Timer(rospy.Duration(0.05), self.execution_update)
        self.active_pub.publish(False)
        self.planning_pub.publish(False)
        self.transition_committed_pub.publish(False)
        self.succeeded_pub.publish(False)
        self.mode_pub.publish("mapping")
        self.status_pub.publish("waiting for ground 3D mapping completion")

    def map_callback(self, msg, floor_index=0):
        with self.lock:
            self.map_msg = msg
            self.map_msgs[int(floor_index)] = msg

    def cloud_callback(self, msg):
        with self.lock:
            self.cloud_msg = msg

    def free_cloud_callback(self, msg):
        with self.lock:
            self.free_cloud_msg = msg

    def floor_cloud_callback(self, msg):
        with self.lock:
            self.floor_cloud_msg = msg

    def measured_floor_cloud_callback(self, msg):
        with self.lock:
            self.measured_floor_cloud_msg = msg

    def visual_stair_hint_callback(self, msg):
        hint = self.parse_visual_stair_hint(msg)
        if hint is None:
            return
        with self.lock:
            self.visual_stair_hint = hint
            self.visual_stair_hint_received = rospy.Time.now()

    def live_visual_stair_hint_callback(self, msg):
        """单独保留实时检测，避免高票历史误检永久盖住靠近后的正确检测。"""
        hint = self.parse_visual_stair_hint(msg)
        if hint is None:
            return
        with self.lock:
            self.live_visual_stair_hint = hint
            self.live_visual_stair_hint_received = rospy.Time.now()

    @staticmethod
    def parse_visual_stair_hint(msg):
        try:
            hint = json.loads(msg.data)
            values = [float(hint[name]) for name in ("x", "y", "confidence")]
            if not all(math.isfinite(value) for value in values):
                return None
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            rospy.logwarn_throttle(2.0, "invalid visual stair hint")
            return None
        return hint

    def current_visual_stair_hints(self):
        if not self.visual_stair_hint_enabled:
            return []
        with self.lock:
            candidates = (
                (
                    self.live_visual_stair_hint,
                    self.live_visual_stair_hint_received,
                ),
                (self.visual_stair_hint, self.visual_stair_hint_received),
            )
        now = rospy.Time.now()
        valid = []
        for hint, received in candidates:
            if (
                hint is not None
                and received != rospy.Time(0)
                and now - received <= self.visual_stair_hint_timeout
                and float(hint.get("confidence", 0.0))
                >= self.visual_stair_hint_min_confidence
            ):
                # 实时框排在前面；联合确认时仍会继续检查稳定登记点，避免某一帧
                # 远处误检恰好覆盖了已正确登记的楼梯候选。
                valid.append(hint)
        return valid

    def current_visual_stair_hint(self):
        hints = self.current_visual_stair_hints()
        return hints[0] if hints else None

    def inherit_visual_stair_direction(self, detection):
        """楼梯近距离离开画面后，把首次联合确认的方向传给后续分段规划。"""
        previous = getattr(self, "last_stair_detection", None) or {}
        if not detection or "visual_ascent_yaw" in detection:
            return False
        try:
            yaw = float(previous.get("visual_ascent_yaw"))
            confidence = float(
                previous.get(
                    "visual_direction_confidence",
                    previous.get("visual_confidence", 0.0),
                )
            )
        except (TypeError, ValueError):
            return False
        if not math.isfinite(yaw) or confidence < (
            self.visual_stair_direction_min_confidence
        ):
            return False
        detection["visual_ascent_yaw"] = math.atan2(
            math.sin(yaw), math.cos(yaw)
        )
        detection["visual_direction_confidence"] = confidence
        detection["visual_direction_recalled"] = True
        return True

    def annotate_visual_stair_evidence(self, detection):
        hint = next(
            (
                candidate
                for candidate in self.current_visual_stair_hints()
                if visual_stair_hint_matches(
                    detection,
                    candidate,
                    self.visual_stair_hint_radius,
                    self.visual_stair_hint_min_confidence,
                )
            ),
            None,
        )
        if hint is None:
            return False
        shaft = detection["shaft"]
        detection["visual_confirmed"] = True
        detection["visual_confidence"] = float(hint["confidence"])
        detection["visual_distance"] = math.hypot(
            float(shaft[0]) - float(hint["x"]),
            float(shaft[1]) - float(hint["y"]),
        )
        detection["visual_registered_observations"] = max(
            int(hint.get("observations", 0)),
            int(hint.get("registered_observations", 0)),
        )
        detection["visual_stable_registered_hint"] = (
            stable_registered_visual_hint(
                hint,
                self.visual_stair_registered_min_observations,
                self.visual_stair_hint_min_confidence,
            )
        )
        try:
            approach_yaw = float(hint.get("approach_yaw"))
        except (TypeError, ValueError):
            approach_yaw = float("nan")
        if math.isfinite(approach_yaw):
            detection["visual_ascent_yaw"] = math.atan2(
                math.sin(approach_yaw), math.cos(approach_yaw)
            )
            detection["visual_direction_confidence"] = float(
                hint["confidence"]
            )
        self.remember_visual_stair_confirmation(detection, hint)
        return True

    def remember_visual_stair_confirmation(self, detection, hint):
        """记录已被实时几何复核的视觉楼梯位置，供耗时接近阶段短期复用。"""
        shaft = detection.get("shaft")
        if shaft is None:
            return
        now = rospy.Time.now().to_sec()
        timeout = self.visual_stair_confirmation_memory_timeout.to_sec()
        radius = self.transition_candidate_confirmation_radius
        entry = {
            "x": float(shaft[0]),
            "y": float(shaft[1]),
            "stamp": now,
            "confidence": float(hint.get("confidence", 0.0)),
        }
        try:
            approach_yaw = float(hint.get("approach_yaw"))
        except (TypeError, ValueError):
            approach_yaw = float("nan")
        if math.isfinite(approach_yaw):
            entry["approach_yaw"] = math.atan2(
                math.sin(approach_yaw), math.cos(approach_yaw)
            )
        with self.lock:
            retained = [
                item
                for item in self.recent_visual_stair_confirmations
                if -1e-6 <= now - float(item.get("stamp", -float("inf")))
                <= timeout
            ]
            # 同一区域只保留最新一次联合确认，避免候选中心轻微漂移不断扩张缓存。
            retained = [
                item
                for item in retained
                if math.hypot(
                    entry["x"] - float(item.get("x", float("inf"))),
                    entry["y"] - float(item.get("y", float("inf"))),
                )
                > radius
            ]
            retained.append(entry)
            self.recent_visual_stair_confirmations = retained[-8:]

    def has_recent_visual_stair_confirmation(self, detection):
        """检查当前几何候选是否命中仍有效的联合视觉确认缓存。"""
        return self.recent_visual_stair_confirmation_confidence(detection) > 0.0

    def recent_visual_stair_confirmation_confidence(self, detection):
        """返回同一区域近期联合确认的最高置信度，未命中时返回 0。"""
        evidence = self.recent_visual_stair_confirmation_evidence(detection)
        return float(evidence.get("confidence", 0.0)) if evidence else 0.0

    def recent_visual_stair_confirmation_evidence(self, detection):
        """返回同一区域近期最强联合证据，同时恢复已登记的上升方向。"""
        now = rospy.Time.now().to_sec()
        timeout = self.visual_stair_confirmation_memory_timeout.to_sec()
        with self.lock:
            confirmations = list(self.recent_visual_stair_confirmations)
            self.recent_visual_stair_confirmations = [
                item
                for item in confirmations
                if -1e-6 <= now - float(item.get("stamp", -float("inf")))
                <= timeout
            ]
            confirmations = list(self.recent_visual_stair_confirmations)
        shaft = None if not detection else detection.get("shaft")
        if shaft is None:
            return {}
        best = None
        for confirmation in confirmations:
            try:
                age = now - float(confirmation["stamp"])
                distance = math.hypot(
                    float(shaft[0]) - float(confirmation["x"]),
                    float(shaft[1]) - float(confirmation["y"]),
                )
                candidate_confidence = float(
                    confirmation.get("confidence", 0.0)
                )
            except (KeyError, TypeError, ValueError):
                continue
            if (
                -1e-6 <= age <= timeout
                and distance <= self.transition_candidate_confirmation_radius
                and math.isfinite(candidate_confidence)
            ):
                if best is None or candidate_confidence > float(
                    best.get("confidence", 0.0)
                ):
                    best = dict(confirmation)
        return best or {}

    def battery_callback(self, msg):
        with self.lock:
            self.battery_soc = max(0.0, min(1.0, float(msg.data)))

    def ceiling_callback(self, msg):
        with self.lock:
            self.ceiling_scan = msg

    def down_scan_callback(self, msg):
        with self.lock:
            self.down_scan = msg
            self.down_scan_received = rospy.Time.now()
            self.down_scan_generation += 1

    def ceiling_clearance(self):
        with self.lock:
            scan = self.ceiling_scan
        if scan is None:
            return float("inf")
        values = [value for value in scan.ranges if math.isfinite(value)]
        return min(values) if values else float("inf")

    def completed_callback(self, msg):
        with self.lock:
            self.mapping_completed = bool(msg.data)
        if msg.data:
            self.status_pub.publish("mapping complete: click 2D Nav Goal for terrestrial-aerial planning")
            self.mode_pub.publish("ground-ready")

    def current_pose(self):
        airborne_transition = False
        try:
            transform = self.tf_buffer.lookup_transform(
                "map", "base_link", rospy.Time(0), rospy.Duration(0.10)
            )
        except Exception:
            return None
        translation = transform.transform.translation
        return translation.x, translation.y, translation.z, yaw_from_quaternion(transform.transform.rotation)

    def flight_levels_for_floor(self, floor_index):
        floor_height = self.ground_heights[floor_index]
        levels = []
        relative_height = self.min_flight_height
        while relative_height <= self.max_flight_height + 1e-6:
            levels.append(round(floor_height + relative_height, 4))
            relative_height += self.flight_height_step
        return levels

    def goal_callback(self, msg):
        self.accept_goal(
            msg,
            require_mapping_complete=True,
            internal_transition=False,
            internal_escape=False,
        )

    def internal_transition_goal_callback(self, msg):
        self.accept_goal(
            msg,
            require_mapping_complete=False,
            internal_transition=True,
            internal_escape=False,
        )

    def internal_escape_goal_callback(self, msg):
        self.accept_goal(
            msg,
            require_mapping_complete=False,
            internal_transition=False,
            internal_escape=True,
        )

    def accept_goal(
        self,
        msg,
        require_mapping_complete,
        internal_transition=False,
        internal_escape=False,
    ):
        with self.lock:
            if require_mapping_complete and not self.mapping_completed:
                self.status_pub.publish("goal rejected: autonomous ground mapping is not complete")
                return
            if self.map_msg is None or self.cloud_msg is None:
                self.status_pub.publish("goal rejected: waiting for ground map and OctoMap cloud")
                return
            if duplicate_transition_goal_should_be_ignored(
                internal_transition,
                self.internal_transition_request,
                self.planning,
                bool(self.path_points),
                self.transition_probe_waiting,
                self.transition_confirmation_scan_active,
                self.transition_recovery,
                self.transition_execution_committed,
            ):
                # 管理器为应对节点短暂断连会周期性重发同一个上楼目标。路线已经
                # 下发后必须把它视为同一执行事务，不能清空航点、阶段计数和已验证
                # 返航前缀后从当前位置重新开始寻找楼梯。
                self.status_pub.publish(
                    "duplicate transition goal ignored: committed ascent execution is still active"
                )
                return
            # 跨层管理器会周期性重发目标；规划线程仍活跃时不能再创建并发线程。
            if self.planning:
                self.status_pub.publish(
                    "transition planning already in progress"
                    if internal_transition
                    else (
                        "flight escape planning already in progress"
                        if internal_escape
                        else "goal rejected: planner is busy"
                    )
                )
                return
            self.goal_generation += 1
            generation = self.goal_generation
            self.goal = (msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
            self.goal_yaw = yaw_from_quaternion(msg.pose.orientation)
            self.internal_transition_request = bool(internal_transition)
            self.internal_escape_request = bool(internal_escape)
            self.transition_execution_committed = False
            self.active_route_kind = (
                "transition"
                if internal_transition
                else ("escape" if internal_escape else "navigation")
            )
            self.active_stair_corridor = []
            self.active_stair_corridor_trusted = False
            self.last_stair_detection = None
            self.last_transition_mode_text = "detected-shaft hybrid"
            if not internal_transition and not internal_escape:
                self.rejected_stair_shafts = []
            # 外部发来的每个跨层请求都是一次新的探测任务；任务内部的滚动重规划
            # 不经过 accept_goal，因此能保留已验证的返航轨迹和阶段计数。
            self.transition_probe_active = False
            self.transition_probe_plan = False
            self.transition_probe_waiting = False
            self.transition_probe_wait_until = rospy.Time(0)
            self.transition_probe_scan_started = rospy.Time(0)
            self.transition_probe_scan_base_yaw = 0.0
            self.transition_probe_hover_pose = None
            self.transition_probe_ceiling_limited = False
            self.transition_probe_stages = 0
            self.transition_probe_empty_replans = 0
            self.transition_stall_local_replans = 0
            self.transition_verified_points = []
            self.transition_verified_levels = []
            self.transition_recovery = False
            self.transition_recovery_status = ""
            self.upper_floor_commit_count = 0
            self.upper_floor_commit_last_down_generation = -1
            self.upper_floor_landing_committed = False
            self.upper_floor_rescue_replans = 0
            self.upper_floor_rescue_pending = False
            self.transition_confirmation_scan_active = False
            self.transition_confirmation_scan_target = None
            self.transition_confirmation_scan_reached = rospy.Time(0)
            self.transition_confirmation_scan_steps = 0
            self.transition_confirmation_scan_base_yaw = 0.0
            self.transition_confirmation_approach_plan = False
            self.transition_confirmation_approach_yaw = 0.0
            self.transition_confirmation_approach_detection = None
            self.planning = True
            self.planning_generation = generation
            self.planning_started_at = rospy.Time.now()
            self.path_points = []
            self.path_levels = []
            self.path_speeds = []
            self.path_index = 0
            self.execution_progress_index = 0
            self.execution_progress_pose = None
            self.execution_progress_time = rospy.Time(0)
            self.navigation_stall_replans = 0
            self.last_mode = ""
            self.succeeded_pub.publish(False)
            self.active_pub.publish(False)
            self.transition_committed_pub.publish(False)
            self.status_pub.publish(
                "building forced-flight escape graph"
                if internal_escape
                else "building terrestrial-aerial hybrid graph"
            )
            self.planning_pub.publish(True)
        self.clear_published_paths()
        thread = threading.Thread(target=self.plan_goal, args=(generation,))
        thread.daemon = True
        thread.start()

    def grid_params(self, cloud_msg, floor_index=0):
        flight_levels = self.flight_levels_for_floor(floor_index)
        params = {
            "resolution": self.resolution,
            "robot_radius": self.robot_radius,
            "vertical_margin": self.vertical_margin,
            "flight_levels": flight_levels,
            "max_occupancy_z": max(self.ground_heights) + self.max_flight_height + 0.5,
            "landing_surface_tolerance": self.landing_surface_tolerance,
            "abort_check": self.abort_if_planning_cancelled,
        }
        cloud_frame = cloud_msg.header.frame_id or "map"
        if cloud_frame != "map":
            transform = self.tf_buffer.lookup_transform(
                "map", cloud_frame, rospy.Time(0), rospy.Duration(1.0)
            ).transform
            params["cloud_translation"] = (
                transform.translation.x,
                transform.translation.y,
                transform.translation.z,
            )
            params["cloud_rotation"] = (
                transform.rotation.x,
                transform.rotation.y,
                transform.rotation.z,
                transform.rotation.w,
            )
        return params

    def abort_if_planning_cancelled(self):
        """供重循环调用；线程局部 generation 防止旧规划覆盖新状态。"""
        context = getattr(self, "planning_thread_context", None)
        generation = (
            getattr(context, "generation", None) if context is not None else None
        )
        if generation is None:
            return
        with self.lock:
            active = (
                self.planning
                and generation == self.goal_generation
                and generation == self.planning_generation
            )
        if not active or rospy.is_shutdown():
            raise PlanningCancelled()

    def plan_goal(self, generation):
        """在线程中执行规划，并把取消视为正常控制流而不是规划错误。"""
        self.planning_thread_context.generation = generation
        try:
            self.abort_if_planning_cancelled()
            self._plan_goal_impl(generation)
        except PlanningCancelled:
            rospy.logwarn("Bimodal planning generation %d cancelled", generation)
        finally:
            try:
                del self.planning_thread_context.generation
            except AttributeError:
                pass

    def _plan_goal_impl(self, generation):
        pose = self.current_pose()
        if pose is None:
            self.finish_failed(generation, "planning failed: map pose unavailable")
            return
        with self.lock:
            map_msgs = copy.deepcopy(self.map_msgs)
            fallback_map = copy.deepcopy(self.map_msg)
            cloud_msg = self.cloud_msg
            free_cloud_msg = self.free_cloud_msg
            floor_cloud_msg = self.floor_cloud_msg
            measured_floor_cloud_msg = self.measured_floor_cloud_msg
            goal = self.goal
            transition_only = self.internal_transition_request
            escape_only = self.internal_escape_request
            probe_active = self.transition_probe_active
            transition_origin_floor = self.active_transition_start_floor
        try:
            nearest_floor = min(
                range(len(self.ground_heights)),
                key=lambda index: abs(self.ground_heights[index] - pose[2]),
            )
            # 分段探测时机器人可能已经高于层间中线，但在安全落地前仍属于原楼层。
            # 若仅按高度切楼层，会错误地要求尚未建立的二楼地面图，并丢失返航路线。
            airborne_transition = bool(
                transition_only
                and probe_active
                and pose[2]
                > self.ground_heights[transition_origin_floor] + 0.20
            )
            start_floor = (
                transition_origin_floor if airborne_transition else nearest_floor
            )
            goal_floor = min(range(len(self.ground_heights)), key=lambda index: abs(self.ground_heights[index] - goal[2]))
            start_map = map_msgs.get(start_floor)
            if start_map is None and start_floor == 0:
                start_map = fallback_map
            if start_map is None:
                self.finish_failed(generation, "planning failed: current-floor map unavailable")
                return
            start_grid = HybridGrid(
                start_map, cloud_msg, self.grid_params(cloud_msg, start_floor)
            )
            start_xy = (
                None
                if airborne_transition
                else start_grid.nearest_ground(pose[0], pose[1], 0.8)
            )
            if start_xy is None and not airborne_transition:
                self.finish_failed(generation, "planning failed: robot is not on known free ground")
                return

            goal_map = map_msgs.get(goal_floor)
            goal_grid = None
            if goal_map is not None:
                goal_grid = HybridGrid(
                    goal_map, cloud_msg, self.grid_params(cloud_msg, goal_floor)
                )
            if start_floor != goal_floor:
                transition = self.plan_stair_transition(
                    start_grid,
                    goal_grid,
                    pose,
                    goal,
                    start_xy,
                    start_floor,
                    goal_floor,
                    free_cloud_msg=free_cloud_msg,
                    floor_cloud_msg=floor_cloud_msg,
                    measured_floor_cloud_msg=measured_floor_cloud_msg,
                    transition_only=transition_only,
                    airborne_start=airborne_transition,
                    generation=generation,
                )
                if transition is not None:
                    with self.lock:
                        self.active_transition_start_floor = start_floor
                    points, levels, total_cost, expansions = transition
                    self.finalize_plan(
                        generation,
                        points,
                        levels,
                        total_cost,
                        expansions,
                        {start_floor: start_grid, goal_floor: goal_grid},
                        self.last_transition_mode_text,
                    )
                    return
                if (
                    transition_only
                    and self.transition_confirmation_scan_active
                ):
                    # 候选已找到但需要新的独立视角；扫描控制器已经接管，不能再由
                    # 下面的通用失败路径清空 setpoint 或发布 active=False。
                    return
                if transition_only and airborne_transition:
                    if self.defer_or_abort_transition_probe(
                        generation, pose
                    ):
                        return
                debug = getattr(self, "last_stair_detection_debug", {})
                detail = ",".join(
                    "%s=%s" % (name, value)
                    for name, value in debug.items()
                )
                status = "planning failed: no safe stair transition"
                if detail:
                    status += " (" + detail + ")"
                self.finish_failed(generation, status)
                return

            grid = goal_grid or start_grid
            goal_xy = grid.nearest_ground(goal[0], goal[1], 0.8)
            if goal_xy is None:
                self.finish_failed(generation, "planning failed: no safe landing cell near goal")
                return
            if escape_only:
                escape = self.plan_forced_flight_escape(
                    grid,
                    pose,
                    start_xy,
                    goal_xy,
                    start_floor,
                    free_cloud_msg,
                )
                if escape is None:
                    self.finish_failed(
                        generation,
                        "flight escape failed: no observed free corridor to a safe landing",
                    )
                    return
                points, levels, total_cost, expansions = escape
                self.finalize_plan(
                    generation,
                    points,
                    levels,
                    total_cost,
                    expansions,
                    {start_floor: grid},
                    "forced-flight dead-end escape",
                )
                return
            states, total_cost, expansions = self.hybrid_astar(grid, start_xy, goal_xy, start_floor, goal_floor)
            if not states:
                self.finish_failed(generation, "planning failed: no terrestrial-aerial route")
                return
            states = self.simplify_states(states)
            points, levels = self.states_to_points(grid, states)
            points[0] = (pose[0], pose[1], self.ground_heights[start_floor])
            safe_goal_x, safe_goal_y = grid.world(goal_xy[0], goal_xy[1])
            points[-1] = (safe_goal_x, safe_goal_y, self.ground_heights[goal_floor])
            self.finalize_plan(
                generation,
                points,
                levels,
                total_cost,
                expansions,
                {start_floor: grid},
                "hybrid ground-flight" if any(level > 0 for level in levels) else "ground-only",
            )
        except PlanningCancelled:
            raise
        except Exception as exc:
            rospy.logerr("Bimodal planning error: %s", exc)
            if transition_only and airborne_transition:
                self.start_transition_probe_return(
                    generation,
                    pose,
                    "staged ascent replanning error: %s" % exc,
                )
                return
            self.finish_failed(generation, "planning error: %s" % exc)

    def states_to_points(self, grid, states):
        points = []
        levels = []
        for ix, iy, level in states:
            x, y = grid.world(ix, iy)
            z = self.ground_heights[-level] if level <= 0 else grid.flight_levels[level - 1]
            points.append((x, y, z))
            levels.append(level)
        return points, levels

    def ground_astar(self, grid, start, goal):
        if start == goal:
            return [start], 0.0, 0
        queue = [(0.0, 0.0, start)]
        costs = {start: 0.0}
        parents = {start: None}
        expansions = 0
        moves = (
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (-1, -1, math.sqrt(2.0)),
            (-1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)),
            (1, 1, math.sqrt(2.0)),
        )
        while queue and expansions < self.max_expansions:
            if expansions % 256 == 0:
                self.abort_if_planning_cancelled()
            _, current_cost, cell = heapq.heappop(queue)
            if current_cost > costs.get(cell, float("inf")) + 1e-9:
                continue
            if cell == goal:
                path = []
                cursor = cell
                while cursor is not None:
                    path.append(cursor)
                    cursor = parents[cursor]
                path.reverse()
                return path, current_cost, expansions
            expansions += 1
            for dx, dy, length in moves:
                next_cell = cell[0] + dx, cell[1] + dy
                if not grid.is_ground_free(next_cell[0], next_cell[1]):
                    continue
                if dx and dy and (
                    not grid.is_ground_free(cell[0] + dx, cell[1])
                    or not grid.is_ground_free(cell[0], cell[1] + dy)
                ):
                    continue
                edge = self.ground_edge_cost(
                    length * self.resolution,
                    grid.ground_risk(next_cell[0], next_cell[1]),
                )
                next_cost = current_cost + edge
                if next_cost + 1e-9 >= costs.get(next_cell, float("inf")):
                    continue
                costs[next_cell] = next_cost
                parents[next_cell] = cell
                heuristic = math.hypot(
                    goal[0] - next_cell[0], goal[1] - next_cell[1]
                ) * self.resolution
                heapq.heappush(
                    queue,
                    (
                        next_cost + self.ground_edge_cost(heuristic, 0.0),
                        next_cost,
                        next_cell,
                    ),
                )
        return [], float("inf"), expansions

    def ground_reachable_costs(self, grid, start):
        """一次计算所有可达地面单元，供多入口跨层搜索比较接近代价。"""
        queue = [(0.0, start)]
        costs = {start: 0.0}
        moves = (
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (-1, -1, math.sqrt(2.0)),
            (-1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)),
            (1, 1, math.sqrt(2.0)),
        )
        expansions = 0
        while queue and expansions < self.max_expansions:
            if expansions % 256 == 0:
                self.abort_if_planning_cancelled()
            current_cost, cell = heapq.heappop(queue)
            if current_cost > costs.get(cell, float("inf")) + 1e-9:
                continue
            expansions += 1
            for offset_x, offset_y, length in moves:
                following = cell[0] + offset_x, cell[1] + offset_y
                if not grid.is_ground_free(*following):
                    continue
                if offset_x and offset_y and (
                    not grid.is_ground_free(cell[0] + offset_x, cell[1])
                    or not grid.is_ground_free(cell[0], cell[1] + offset_y)
                ):
                    continue
                following_cost = (
                    current_cost + length * grid.resolution
                )
                if following_cost + 1e-9 >= costs.get(
                    following, float("inf")
                ):
                    continue
                costs[following] = following_cost
                heapq.heappush(queue, (following_cost, following))
        return costs

    def inferred_horizontal_surface_points(
        self, occupied_points, free_points, target_z
    ):
        """从占据点上方的自由观测推断水平承载面，补足尚未分类的上层地板。

        楼板第一次被斜向看到时，通常先进入占据点云，稍后才会被地板分类器接纳。
        这里要求同一 XY 邻域内确有多个上方自由点，再交给多象限支撑判据过滤墙面，
        避免为了等地板标签而形成“必须先上楼、但上楼前又必须先看到二楼”的循环。
        """
        if not occupied_points or not free_points:
            return []
        radius = self.inferred_surface_free_radius
        free_index = self.build_xy_point_index(free_points, radius)
        inferred = []
        for point_index, point in enumerate(occupied_points):
            if point_index % 256 == 0:
                self.abort_if_planning_cancelled()
            if abs(point[2] - target_z) > self.stair_floor_height_tolerance:
                continue
            free_above = 0
            for free_point in self.nearby_indexed_points(
                free_index,
                radius,
                point[0],
                point[1],
                radius,
            ):
                if point[2] + 0.06 <= free_point[2] <= point[2] + 0.55:
                    free_above += 1
                    if free_above >= self.inferred_surface_min_free_points:
                        inferred.append(point)
                        break
        return inferred

    def build_observed_air_graph(
        self, grid, free_points, minimum_z, maximum_z
    ):
        resolution = self.transition_corridor_resolution
        origin = (
            grid.origin_x,
            grid.origin_y,
            minimum_z - resolution,
        )
        traversable = build_observed_free_voxels(
            free_points,
            grid.air_points,
            origin,
            resolution,
            minimum_z,
            maximum_z,
            self.transition_corridor_horizontal_inflation,
            self.transition_corridor_vertical_inflation,
            abort_check=self.abort_if_planning_cancelled,
        )
        return traversable, origin, resolution

    def detect_observed_transition_corridor(
        self,
        lower_grid,
        upper_grid,
        start_xy,
        start_floor,
        free_points,
        floor_points,
        measured_floor_points=None,
        pose=None,
        airborne_start=False,
    ):
        """从传感器证据直接搜索跨层走廊，不读取楼梯坐标或场景标签。"""
        debug = {
            "source": "observed_free_voxel_corridor",
            "free_voxels": 0,
            "lower_sources": 0,
            "upper_goals": 0,
            "terminal_goal_radius_rejected": 0,
            "terminal_goal_blacklisted": 0,
            "nonlocal_portal_connectors": 0,
            "blocked_portal_connectors": 0,
            "expanded": 0,
        }
        self.last_stair_detection_debug = debug
        if (
            not self.transition_corridor_enabled
            or upper_grid is None
            or not free_points
        ):
            debug["reason"] = "disabled_or_missing_map_evidence"
            return None

        lower_z = min(self.ground_heights)
        upper_z = max(self.ground_heights)
        entry_z = lower_z + self.stair_entry_height
        exit_z = upper_z + self.transition_corridor_exit_height
        terminal_phase = bool(
            airborne_start
            and pose is not None
            and getattr(self, "transition_probe_stages", 0)
            >= getattr(self, "transition_terminal_min_probe_stages", 2)
            and upper_z - float(pose[2])
            <= getattr(self, "transition_terminal_max_floor_gap", 0.70)
            + 1e-9
        )
        debug["terminal_phase"] = terminal_phase
        support_points = list(floor_points)
        support_points.extend(
            self.inferred_horizontal_surface_points(
                lower_grid.air_points, free_points, upper_z
            )
        )
        if not support_points:
            debug["reason"] = "no_horizontal_support_evidence"
            return None

        support_cell_size = max(
            self.stair_floor_opening_radius,
            self.stair_portal_support_radius,
        )
        support_index = self.build_xy_point_index(
            support_points, support_cell_size
        )
        # 房间探索可以使用 K 近邻补全地面，但最终二楼落点必须由真实 ToF
        # 多帧命中支撑。录包中楼梯开口错误落点只有 6 个真实点、却有 20 个
        # 推断点；真实平台则有 89 个真实点。两者混用会把悬空位置当成楼板。
        measured_upper_support = list(measured_floor_points or ())
        if not measured_upper_support:
            measured_upper_support = list(floor_points)
        measured_upper_support_index = self.build_xy_point_index(
            measured_upper_support, support_cell_size
        )
        lower_supported = self.supported_ground_cells(
            lower_grid,
            lower_z,
            support_index,
            support_cell_size,
            True,
        )
        upper_supported = self.supported_ground_cells(
            upper_grid,
            upper_z,
            measured_upper_support_index,
            support_cell_size,
            False,
        )
        raw_upper_supported_count = len(upper_supported)
        upper_supported = self.interior_landing_support_cells(
            upper_grid,
            upper_z,
            measured_upper_support_index,
            support_cell_size,
            upper_supported,
        )
        debug["measured_upper_support_points"] = len(
            measured_upper_support
        )
        debug["raw_upper_support_cells"] = raw_upper_supported_count
        debug["interior_upper_support_cells"] = len(upper_supported)
        if (not airborne_start and not lower_supported) or not upper_supported:
            debug["reason"] = "missing_lower_or_upper_support"
            debug["lower_support_cells"] = len(lower_supported)
            debug["upper_support_cells"] = len(upper_supported)
            return None

        traversable, origin, resolution = self.build_observed_air_graph(
            lower_grid,
            free_points,
            lower_z + 0.18,
            exit_z + 0.30,
        )
        debug["free_voxels"] = len(traversable)
        if not traversable:
            debug["reason"] = "no_inflated_free_voxels"
            return None

        endpoint_radius = self.transition_corridor_endpoint_radius
        source_costs = {}
        source_cells = {}
        if airborne_start and pose is not None:
            key = nearest_observed_voxel(
                pose[:3],
                traversable,
                origin,
                resolution,
                endpoint_radius,
                endpoint_radius,
            )
            if key is not None:
                source_costs[key] = 0.0
                source_cells[key] = None
        else:
            reachable_costs = self.ground_reachable_costs(
                lower_grid, start_xy
            )
            for cell in lower_supported:
                if cell not in reachable_costs:
                    continue
                world_x, world_y = lower_grid.world(*cell)
                if not lower_grid.is_vertical_column_free(
                    world_x,
                    world_y,
                    lower_z,
                    entry_z,
                    self.stair_corridor_clearance,
                ):
                    continue
                key = nearest_observed_voxel(
                    (world_x, world_y, entry_z),
                    traversable,
                    origin,
                    resolution,
                    endpoint_radius,
                    endpoint_radius,
                )
                if key is None:
                    continue
                cost = reachable_costs[cell]
                if cost < source_costs.get(key, float("inf")):
                    source_costs[key] = cost
                    source_cells[key] = cell

        goal_cells = {}
        goal_connector_distances = {}
        upper_floor_rescue_active = bool(
            getattr(self, "upper_floor_rescue_replans", 0) > 0
        )
        terminal_landing_radius = (
            self.transition_upper_floor_rescue_landing_radius
            if upper_floor_rescue_active
            else self.transition_terminal_landing_radius
        )
        for cell in upper_supported:
            world_x, world_y = upper_grid.world(*cell)
            if self.stair_candidate_blacklisted(
                world_x,
                world_y,
                "observed_terminal_landing_corridor",
            ):
                # 轨迹后端已经证明某个落地区域需要横穿新出现的护栏或楼板边缘时，
                # 后续补扫不能继续选择同一片平台。这里只屏蔽终端落点，不会删除
                # 已验证的楼梯上升前缀，也不会影响相距较远的真实顶部平台。
                debug["terminal_goal_blacklisted"] += 1
                continue
            if (
                terminal_phase
                and math.hypot(world_x - pose[0], world_y - pose[1])
                > terminal_landing_radius + 1e-9
            ):
                # 已经接近楼顶时只允许落到当前楼梯末段附近。否则稀疏自由图可能
                # 绕到几米外的家具或外墙支撑面，虽然连通却不是本次上楼的落点。
                debug["terminal_goal_radius_rejected"] += 1
                continue
            if not upper_grid.is_vertical_column_free(
                world_x,
                world_y,
                upper_z,
                exit_z,
                self.stair_corridor_clearance,
            ):
                continue
            key = nearest_observed_voxel(
                (world_x, world_y, exit_z),
                traversable,
                origin,
                resolution,
                endpoint_radius,
                endpoint_radius,
            )
            if key is not None:
                observed_goal = voxel_center(key, origin, resolution)
                connector_radius = self.stair_portal_support_radius
                if not observed_portal_connector_is_local(
                    observed_goal,
                    (world_x, world_y),
                    connector_radius,
                ):
                    # nearest_observed_voxel 允许在目标体素周围搜索一格，但真实
                    # 距离还叠加了栅格中心量化误差。v12 中因此出现了约 40 cm
                    # 的斜向补线，绕过 A* 并切进楼板墙角。落点连接必须控制在
                    # 已验证承载半径内，超出后继续分段探测而不是猜测连通。
                    debug["nonlocal_portal_connectors"] += 1
                    continue
                upper_air = (world_x, world_y, exit_z)
                if not self.precise_air_segment_is_free(
                    lower_grid,
                    observed_goal,
                    upper_air,
                    self.stair_corridor_clearance,
                ):
                    debug["blocked_portal_connectors"] += 1
                    continue
                connector_distance = math.dist(observed_goal, upper_air)
                # 多个二楼地面栅格可能映射到同一个自由体素。不能依赖 set
                # 的遍历顺序随便留下第一个，而要选择补线最短的真实承载点。
                if connector_distance + 1e-9 < goal_connector_distances.get(
                    key, float("inf")
                ):
                    goal_cells[key] = cell
                    goal_connector_distances[key] = connector_distance

        debug["lower_sources"] = len(source_costs)
        debug["upper_goals"] = len(goal_cells)
        if not source_costs or not goal_cells:
            debug["reason"] = "no_supported_corridor_endpoints"
            return None

        voxel_path, selected_source, selected_goal, cost, expansions = (
            search_observed_corridor(
                traversable,
                source_costs,
                goal_cells,
                resolution,
                self.transition_corridor_max_expansions,
                abort_check=self.abort_if_planning_cancelled,
            )
        )
        debug["expanded"] = expansions
        if not voxel_path:
            debug["reason"] = "free_components_do_not_connect_floors"
            return None

        profile = stairlike_corridor_profile(
            voxel_path,
            resolution,
            self.transition_corridor_min_horizontal_travel,
            self.transition_corridor_min_horizontal_extent,
            self.transition_corridor_min_horizontal_levels,
            self.transition_corridor_min_horizontal_height_fraction,
            self.transition_corridor_max_vertical_run,
        )
        debug["profile_reason"] = profile["reason"]
        debug["horizontal_travel"] = round(
            profile.get("horizontal_travel", 0.0), 3
        )
        debug["horizontal_levels"] = profile.get("horizontal_levels", 0)
        debug["longest_vertical_run"] = round(
            profile.get("longest_vertical_run", 0.0), 3
        )
        path_centers = [
            voxel_center(key, origin, resolution) for key in voxel_path
        ]
        minimum_path_z = min(point[2] for point in path_centers)
        terminal_corridor_accepted = bool(
            terminal_phase
            and len(goal_cells)
            >= getattr(self, "transition_terminal_min_landing_goals", 4)
            and cost
            <= (
                self.transition_upper_floor_rescue_max_corridor_cost
                if upper_floor_rescue_active
                else self.transition_terminal_max_corridor_cost
            )
            + 1e-9
            and minimum_path_z
            >= float(pose[2])
            - getattr(self, "transition_terminal_max_descent", 0.18)
            - 1e-9
            and profile.get("longest_vertical_run", float("inf"))
            <= self.transition_corridor_max_vertical_run + 1e-9
        )
        debug["terminal_corridor_accepted"] = terminal_corridor_accepted
        debug["upper_floor_rescue_active"] = upper_floor_rescue_active
        debug["terminal_landing_radius"] = round(terminal_landing_radius, 3)
        debug["minimum_path_z"] = round(minimum_path_z, 3)
        debug["terminal_cost"] = round(cost, 3)
        if not profile["accepted"] and not terminal_corridor_accepted:
            debug["reason"] = "corridor_not_stairlike"
            return None

        lower_cell = source_cells[selected_source]
        upper_cell = goal_cells[selected_goal]
        lower_portal = (
            (pose[0], pose[1])
            if lower_cell is None and pose is not None
            else lower_grid.world(*lower_cell)
        )
        upper_portal = upper_grid.world(*upper_cell)
        corridor = []
        if airborne_start and pose is not None:
            corridor.append(tuple(pose[:3]))
        else:
            corridor.append((lower_portal[0], lower_portal[1], entry_z))
        for key in simplify_voxel_path(voxel_path):
            point = voxel_center(key, origin, resolution)
            if math.dist(corridor[-1], point) > 1e-6:
                corridor.append(point)
        upper_air = (upper_portal[0], upper_portal[1], exit_z)
        if math.dist(corridor[-1], upper_air) > 1e-6:
            corridor.append(upper_air)

        debug["reason"] = (
            "accepted_terminal_landing_corridor"
            if terminal_corridor_accepted and not profile["accepted"]
            else "accepted"
        )
        debug["waypoints"] = len(corridor)
        debug["cost"] = round(cost, 3)
        midpoint = corridor[len(corridor) // 2]
        corridor_source = (
            "observed_terminal_landing_corridor"
            if terminal_corridor_accepted and not profile["accepted"]
            else "observed_free_voxel_corridor"
        )
        if (
            not airborne_start
            and self.stair_candidate_blacklisted(
                midpoint[0], midpoint[1], corridor_source
            )
        ):
            # 同类严格三维走廊已被多视角视觉否决时，直接让后续分段 ToF
            # 支撑探测接手；不同来源只受很小的防抖圈影响。
            debug["reason"] = "corridor_candidate_blacklisted_for_source"
            return None
        return {
            "shaft": (midpoint[0], midpoint[1]),
            "lower_portal": lower_portal,
            "upper_portal": upper_portal,
            "entry_z": entry_z,
            "exit_z": exit_z,
            "evidence_fraction": 1.0,
            "source": corridor_source,
            "corridor": corridor,
            "search_cost": cost,
            "search_expansions": expansions,
        }

    def detect_observed_transition_probe(
        self,
        lower_grid,
        pose,
        start_xy,
        start_floor,
        free_points,
        floor_points,
        airborne_start=False,
    ):
        """在二楼落点尚不可见时，寻找下一段有台阶/坡面支撑的安全高处视角。"""
        debug = {
            "source": "observed_supported_ascent_probe",
            "free_voxels": 0,
            "raw_supported_probe_goals": 0,
            "probe_goals": 0,
            "coherent_probe_goals": 0,
            "lower_sources": 0,
            "expanded": 0,
        }
        self.last_stair_detection_debug = debug
        if not self.transition_probe_enabled or not free_points:
            debug["reason"] = "probe_disabled_or_missing_free_evidence"
            return None

        lower_z = self.ground_heights[start_floor]
        upper_z = max(self.ground_heights)
        entry_z = lower_z + self.stair_entry_height
        maximum_z = upper_z + self.transition_corridor_exit_height + 0.20
        traversable, origin, resolution = self.build_observed_air_graph(
            lower_grid,
            free_points,
            lower_z + 0.18,
            maximum_z,
        )
        debug["free_voxels"] = len(traversable)
        if not traversable:
            debug["reason"] = "no_inflated_free_voxels"
            return None

        endpoint_radius = self.transition_corridor_endpoint_radius
        source_costs = {}
        source_cells = {}
        if airborne_start:
            start_key = nearest_observed_voxel(
                pose[:3],
                traversable,
                origin,
                resolution,
                endpoint_radius,
                endpoint_radius,
            )
            if start_key is not None:
                source_costs[start_key] = 0.0
                source_cells[start_key] = None
        else:
            support_cell_size = max(
                self.stair_floor_opening_radius,
                self.stair_portal_support_radius,
            )
            support_index = self.build_xy_point_index(
                floor_points, support_cell_size
            )
            lower_supported = self.supported_ground_cells(
                lower_grid,
                lower_z,
                support_index,
                support_cell_size,
                True,
            )
            reachable_costs = self.ground_reachable_costs(
                lower_grid, start_xy
            )
            for cell in lower_supported:
                if cell not in reachable_costs:
                    continue
                world_x, world_y = lower_grid.world(*cell)
                if not lower_grid.is_vertical_column_free(
                    world_x,
                    world_y,
                    lower_z,
                    entry_z,
                    self.stair_corridor_clearance,
                ):
                    continue
                key = nearest_observed_voxel(
                    (world_x, world_y, entry_z),
                    traversable,
                    origin,
                    resolution,
                    endpoint_radius,
                    endpoint_radius,
                )
                if key is None:
                    continue
                cost = reachable_costs[cell]
                if cost < source_costs.get(key, float("inf")):
                    source_costs[key] = cost
                    source_cells[key] = cell
        debug["lower_sources"] = len(source_costs)
        if not source_costs:
            debug["reason"] = "no_observed_probe_source"
            return None

        # 首段至少到达正常起飞高度；后续每段只比当前悬停点高一小截，以便新点云
        # 滚动进入地图，同时避免一次飞进尚未观测的楼板背面。
        probe_reference_z = (
            pose[2]
            if airborne_start
            else entry_z - self.transition_probe_min_vertical_gain
        )
        candidate_supports = supported_probe_goals(
            traversable,
            lower_grid.air_points,
            origin,
            resolution,
            lower_z,
            probe_reference_z,
            self.transition_probe_min_surface_rise,
            self.transition_probe_min_support_drop,
            self.transition_probe_max_support_drop,
            self.transition_probe_support_radius,
            self.transition_probe_min_vertical_gain,
            self.transition_probe_max_vertical_gain,
            abort_check=self.abort_if_planning_cancelled,
        )
        debug["raw_supported_probe_goals"] = len(candidate_supports)
        strict_profile_scores = coherent_ascent_profile_scores(
            candidate_supports,
            origin,
            resolution,
            self.transition_probe_profile_radius,
            self.transition_probe_profile_min_cells,
            self.transition_probe_profile_min_levels,
            0.10,
            self.transition_probe_profile_min_span,
            0.12,
            1.00,
            self.transition_probe_profile_max_residual,
            self.transition_probe_profile_min_width_stddev,
            abort_check=self.abort_if_planning_cancelled,
            minimum_longitudinal_extent=(
                self.transition_probe_profile_min_longitudinal_extent
            ),
            minimum_longitudinal_bins=(
                self.transition_probe_profile_min_longitudinal_bins
            ),
            minimum_samples_per_longitudinal_bin=(
                self.transition_probe_profile_min_samples_per_longitudinal_bin
            ),
            maximum_height_reversal=(
                self.transition_probe_profile_max_height_reversal
            ),
            minimum_well_supported_levels=(
                self.transition_probe_profile_min_well_supported_levels
            ),
            minimum_samples_per_height_level=(
                self.transition_probe_profile_min_samples_per_height_level
            ),
            maximum_height_level_fraction=(
                self.transition_probe_profile_max_height_level_fraction
            ),
            minimum_height_level_entropy=(
                self.transition_probe_profile_min_height_level_entropy
            ),
        )
        linear_profile_scores = {}
        if self.transition_probe_linear_profile_enabled:
            linear_profile_scores = coherent_linear_ascent_profile_scores(
                candidate_supports,
                origin,
                resolution,
                neighborhood_radius=self.transition_probe_profile_radius,
                minimum_cells=(
                    self.transition_probe_linear_profile_min_cells
                ),
                minimum_levels=self.transition_probe_profile_min_levels,
                minimum_height_span=(
                    self.transition_probe_linear_profile_min_span
                ),
                maximum_residual=(
                    self.transition_probe_profile_max_residual
                ),
                maximum_transverse_stddev=(
                    self.transition_probe_linear_profile_max_width_stddev
                ),
                minimum_longitudinal_extent=(
                    self.transition_probe_linear_profile_min_longitudinal_extent
                ),
                minimum_longitudinal_bins=(
                    self.transition_probe_profile_min_longitudinal_bins
                ),
                minimum_samples_per_longitudinal_bin=(
                    self.transition_probe_linear_profile_min_samples_per_longitudinal_bin
                ),
                maximum_height_reversal=(
                    self.transition_probe_linear_profile_max_height_reversal
                ),
                minimum_longitudinal_gain=(
                    self.transition_probe_linear_profile_min_longitudinal_gain
                ),
                minimum_well_supported_levels=(
                    self.transition_probe_profile_min_well_supported_levels
                ),
                minimum_samples_per_height_level=1,
                maximum_height_level_fraction=(
                    self.transition_probe_profile_max_height_level_fraction
                ),
                minimum_height_level_entropy=(
                    self.transition_probe_profile_min_height_level_entropy
                ),
                abort_check=self.abort_if_planning_cancelled,
            )
        terminal_phase = bool(
            airborne_start
            and getattr(self, "transition_probe_stages", 0)
            >= self.transition_terminal_min_probe_stages
            and upper_z - float(pose[2])
            <= self.transition_terminal_max_floor_gap + 1e-9
        )
        upper_floor_rescue_active = bool(
            getattr(self, "upper_floor_rescue_replans", 0) > 0
        )
        terminal_probe_radius = terminal_probe_search_radius(
            self.transition_terminal_probe_radius,
            self.transition_upper_floor_rescue_probe_radius,
            upper_floor_rescue_active,
        )
        previous_detection = getattr(self, "last_stair_detection", None) or {}
        terminal_profile_scores = {}
        if terminal_phase:
            terminal_profile_scores = terminal_ascent_probe_scores(
                candidate_supports,
                origin,
                resolution,
                pose,
                previous_detection.get("support_z"),
                upper_z,
                maximum_horizontal_distance=(
                    terminal_probe_radius
                ),
                minimum_support_gain=(
                    self.transition_terminal_probe_min_support_gain
                ),
                neighborhood_radius=(
                    self.transition_terminal_probe_neighborhood_radius
                ),
                minimum_neighbor_columns=(
                    self.transition_terminal_probe_min_neighbors
                ),
                minimum_xy_extent=(
                    self.transition_terminal_probe_min_extent
                ),
                maximum_support_span=(
                    self.transition_terminal_probe_max_support_span
                ),
                goal_below_floor_tolerance=(
                    self.transition_terminal_probe_below_floor_tolerance
                ),
                goal_above_floor_tolerance=(
                    self.transition_terminal_probe_above_floor_tolerance
                ),
                abort_check=self.abort_if_planning_cancelled,
            )
        verified_continuation_phase = bool(
            airborne_start
            and (
                getattr(self, "transition_probe_stages", 0)
                >= self.transition_terminal_min_probe_stages
                or getattr(self, "transition_stall_local_replans", 0) >= 1
            )
        )
        verified_continuation_scores = {}
        if verified_continuation_phase and not terminal_profile_scores:
            verified_continuation_scores = (
                verified_ascent_continuation_scores(
                    candidate_supports,
                    origin,
                    resolution,
                    pose,
                    previous_detection.get("support_z"),
                    upper_z,
                    maximum_horizontal_distance=(
                        terminal_probe_radius
                    ),
                    minimum_support_gain=(
                        self.transition_terminal_probe_min_support_gain
                    ),
                    minimum_support_above_current=(
                        self.transition_continuation_min_support_above_current
                    ),
                    neighborhood_radius=(
                        self.transition_terminal_probe_neighborhood_radius
                    ),
                    minimum_neighbor_columns=(
                        self.transition_terminal_probe_min_neighbors
                    ),
                    minimum_xy_extent=(
                        self.transition_terminal_probe_min_extent
                    ),
                    maximum_support_span=(
                        self.transition_terminal_probe_max_support_span
                    ),
                    minimum_support_levels=(
                        self.transition_continuation_min_support_levels
                    ),
                    minimum_local_support_span=(
                        self.transition_continuation_min_support_span
                    ),
                    support_level_resolution=(
                        self.transition_continuation_support_level_resolution
                    ),
                    goal_above_floor_tolerance=(
                        self.transition_terminal_probe_above_floor_tolerance
                    ),
                    abort_check=self.abort_if_planning_cancelled,
                )
            )
        # 临近楼顶时，上一段真实支撑和机器人已经完成的多段爬升比远处重新
        # 出现的“完整斜坡”更可信，因此只在当前已验证路线附近选择末段观察点。
        # 中间平台转向时也允许局部连续支撑，但只在至少两段真实爬升后启用，
        # 并额外要求多个高度层，不能用于首段楼梯发现或降低三视角确认门槛。
        if terminal_profile_scores:
            profile_scores = dict(terminal_profile_scores)
            profile_modes = {
                key: "terminal_continuation"
                for key in terminal_profile_scores
            }
        elif verified_continuation_scores:
            profile_scores = dict(verified_continuation_scores)
            profile_modes = {
                key: "verified_continuation"
                for key in verified_continuation_scores
            }
        else:
            profile_scores = dict(linear_profile_scores)
            profile_modes = {
                key: "linear_sparse" for key in linear_profile_scores
            }
            for key, score in strict_profile_scores.items():
                profile_scores[key] = score
                profile_modes[key] = "strict_surface"
        goal_rewards = {}
        visual_hint = self.current_visual_stair_hint()
        profile_scores, visual_gate_mode = visual_gate_probe_profiles(
            profile_scores,
            strict_profile_scores,
            origin,
            resolution,
            visual_hint,
            self.visual_stair_hint_radius,
            self.visual_stair_gate_when_available,
            airborne_start,
            self.visual_stair_aggressive_confidence,
        )
        # 错误的历史登记点只能触发一次“严格几何纠错接近”，不能降低视觉确认
        # 门槛。靠近后必须由 /semantic/stair_hint 的实时框与几何重新对齐才会起飞。
        visual_geometry_recovery = (
            visual_gate_mode == "strict_geometry_recovery"
        )
        local_continuation_required = bool(
            airborne_start
            and (
                getattr(self, "transition_probe_stages", 0) >= 1
                or getattr(self, "transition_stall_local_replans", 0) >= 1
            )
        )
        continuation_retry_count = max(
            0,
            int(getattr(self, "transition_probe_empty_replans", 0))
            + int(getattr(self, "transition_stall_local_replans", 0)),
        )
        maximum_continuation_goal_radius = (
            self.transition_upper_floor_rescue_goal_radius
            if upper_floor_rescue_active
            else self.transition_probe_continuation_max_goal_radius
        )
        maximum_continuation_path_radius = (
            self.transition_upper_floor_rescue_path_radius
            if upper_floor_rescue_active
            else self.transition_probe_continuation_max_path_radius
        )
        continuation_goal_radius = adaptive_probe_continuation_radius(
            self.transition_probe_continuation_goal_radius,
            continuation_retry_count,
            self.transition_probe_retry_radius_growth,
            maximum_continuation_goal_radius,
        )
        continuation_path_radius = adaptive_probe_continuation_radius(
            self.transition_probe_continuation_path_radius,
            continuation_retry_count,
            self.transition_probe_retry_radius_growth,
            maximum_continuation_path_radius,
        )
        for key, support_z in candidate_supports.items():
            if key not in profile_scores:
                continue
            point = voxel_center(key, origin, resolution)
            if point[2] > maximum_z + 1e-9:
                continue
            if self.stair_candidate_blacklisted(
                point[0], point[1], "observed_supported_ascent_probe"
            ):
                continue
            if (
                visual_hint is not None
                and self.visual_stair_gate_when_available
                and not airborne_start
                and not visual_geometry_recovery
                and math.hypot(
                    point[0] - float(visual_hint["x"]),
                    point[1] - float(visual_hint["y"]),
                )
                > self.visual_stair_hint_radius
            ):
                # 首段上楼已有稳定视觉位置时，只搜索附近的真实上升支撑，避免
                # 家具或破碎墙面凭更高几何得分抢在楼梯前面成为候选。
                continue
            if (
                local_continuation_required
                and math.hypot(point[0] - pose[0], point[1] - pose[1])
                > continuation_goal_radius + 1e-9
            ):
                # 视觉提示只能确认相机附近存在楼梯，不能替远处家具支撑背书。
                # 完成首段爬升后，候选必须由当前悬停点的新点云局部续接。
                continue
            # 支撑面越高越像连续上升结构；自由体素本身的高度作为次要收益。
            reward = (
                support_z - lower_z
                + 0.35 * (point[2] - probe_reference_z)
                + 0.45 * profile_scores[key]
            )
            if visual_hint is not None:
                hint_distance = math.hypot(
                    point[0] - float(visual_hint["x"]),
                    point[1] - float(visual_hint["y"]),
                )
                reward += self.visual_stair_probe_bonus * max(
                    0.0, 1.0 - hint_distance / self.visual_stair_hint_radius
                )
            goal_rewards[key] = reward
        try:
            committed_yaw = float(
                previous_detection.get("visual_ascent_yaw")
            )
            committed_confidence = float(
                previous_detection.get(
                    "visual_direction_confidence",
                    previous_detection.get("visual_confidence", 0.0),
                )
            )
        except (TypeError, ValueError):
            committed_yaw = float("nan")
            committed_confidence = 0.0

        directional_commitment_rewards = {}
        if (
            not goal_rewards
            and visual_direction_commitment_allowed(
                airborne_start,
                self.visual_stair_direction_commitment_enabled,
                getattr(self, "transition_probe_stages", 0),
                self.transition_turn_commitment_min_probe_stages,
            )
        ):
            if (
                math.isfinite(committed_yaw)
                and committed_confidence
                >= self.visual_stair_direction_min_confidence
            ):
                directional_commitment_rewards = (
                    directional_stair_probe_rewards(
                        traversable,
                        origin,
                        resolution,
                        pose,
                        committed_yaw,
                        self.visual_stair_direction_min_forward,
                        self.visual_stair_direction_max_forward,
                        self.visual_stair_direction_max_lateral,
                        self.visual_stair_direction_min_vertical_gain,
                        self.visual_stair_direction_max_vertical_gain,
                        self.visual_stair_direction_desired_forward,
                        self.visual_stair_direction_desired_vertical_gain,
                    )
                )
                # 只接受仍位于当前楼层高度范围内的自由体素；视觉方向负责决定
                # “往哪边继续”，实时体素与控制器安全传感器仍决定“能不能走”。
                directional_commitment_rewards = {
                    key: reward
                    for key, reward in directional_commitment_rewards.items()
                    if voxel_center(key, origin, resolution)[2]
                    <= maximum_z + 1e-9
                }
                if directional_commitment_rewards:
                    goal_rewards.update(directional_commitment_rewards)
                    profile_modes.update(
                        {
                            key: "visual_direction_commitment"
                            for key in directional_commitment_rewards
                        }
                    )
        turn_commitment_rewards = {}
        if (
            not goal_rewards
            and airborne_start
            and self.transition_turn_commitment_enabled
            and self.active_stair_corridor_trusted
            and getattr(self, "transition_probe_stages", 0)
            >= self.transition_turn_commitment_min_probe_stages
            and committed_confidence
            >= self.transition_turn_commitment_min_confidence
        ):
            # 入口处的视觉方向只适用于第一跑楼梯。经过多段真实爬升后若完整
            # 剖面暂时断开，允许在当前局部真实支撑点中寻找折返后的下一跑。
            turn_commitment_rewards = turn_aware_supported_ascent_rewards(
                candidate_supports,
                origin,
                resolution,
                pose,
                self.transition_turn_commitment_min_horizontal,
                min(
                    continuation_goal_radius,
                    self.transition_turn_commitment_max_horizontal,
                ),
                self.transition_turn_commitment_min_vertical_gain,
                self.transition_turn_commitment_max_vertical_gain,
                self.transition_turn_commitment_desired_horizontal,
                self.transition_turn_commitment_desired_vertical_gain,
                self.transition_turn_commitment_min_support_relative_height,
            )
            turn_commitment_rewards = {
                key: reward
                for key, reward in turn_commitment_rewards.items()
                if voxel_center(key, origin, resolution)[2]
                <= maximum_z + 1e-9
            }
            if turn_commitment_rewards:
                goal_rewards.update(turn_commitment_rewards)
                profile_modes.update(
                    {
                        key: "turn_aware_commitment"
                        for key in turn_commitment_rewards
                    }
                )
        debug["probe_goals"] = len(goal_rewards)
        debug["strict_coherent_probe_goals"] = len(strict_profile_scores)
        debug["linear_coherent_probe_goals"] = len(linear_profile_scores)
        debug["terminal_phase"] = terminal_phase
        debug["terminal_probe_goals"] = len(terminal_profile_scores)
        debug["verified_continuation_phase"] = verified_continuation_phase
        debug["verified_continuation_goals"] = len(
            verified_continuation_scores
        )
        debug["coherent_probe_goals"] = len(profile_scores)
        debug["visual_gate_mode"] = visual_gate_mode
        debug["directional_commitment_goals"] = len(
            directional_commitment_rewards
        )
        debug["turn_commitment_goals"] = len(turn_commitment_rewards)
        debug["transition_committed_confidence"] = round(
            committed_confidence, 3
        )
        debug["local_continuation_required"] = local_continuation_required
        debug["continuation_retry_count"] = continuation_retry_count
        debug["upper_floor_rescue_active"] = upper_floor_rescue_active
        debug["terminal_probe_radius"] = round(terminal_probe_radius, 3)
        debug["continuation_goal_radius"] = round(
            continuation_goal_radius, 3
        )
        debug["continuation_path_radius"] = round(
            continuation_path_radius, 3
        )
        if not goal_rewards:
            debug["reason"] = "no_coherent_ascending_support_profile"
            return None

        minimum_horizontal_before_ascent = (
            self.transition_ceiling_escape_min_horizontal
            if airborne_start
            and getattr(self, "transition_probe_ceiling_limited", False)
            else 0.0
        )
        voxel_path, selected_source, selected_goal, cost, expansions = (
            search_best_observed_probe(
                traversable,
                source_costs,
                goal_rewards,
                resolution,
                self.transition_corridor_max_expansions,
                path_cost_weight=self.transition_probe_path_cost_weight,
                minimum_horizontal_before_ascent=(
                    minimum_horizontal_before_ascent
                ),
                abort_check=self.abort_if_planning_cancelled,
            )
        )
        debug["expanded"] = expansions
        debug["minimum_horizontal_before_ascent"] = round(
            minimum_horizontal_before_ascent, 3
        )
        if not voxel_path:
            debug["reason"] = "supported_probe_not_reachable"
            return None

        path_centers = [
            voxel_center(key, origin, resolution) for key in voxel_path
        ]
        if local_continuation_required and not probe_continuation_route_is_local(
            pose,
            path_centers,
            continuation_path_radius,
            self.transition_probe_continuation_max_descent,
        ):
            # v7 录包曾出现从楼梯中段下降 0.39 m 后横穿约 7.9 m 去追逐
            # 远处墙面支撑的路线。局部目标过滤仍不足以约束搜索绕路，因此对
            # 最终体素路径再做一次硬校验；失败后沿既有逻辑原地扫描重规划。
            debug["reason"] = "probe_continuation_left_local_neighborhood"
            debug["continuation_path_radius"] = round(
                continuation_path_radius, 3
            )
            debug["continuation_max_descent"] = round(
                self.transition_probe_continuation_max_descent, 3
            )
            return None

        source_cell = source_cells[selected_source]
        lower_portal = (
            (pose[0], pose[1])
            if source_cell is None
            else lower_grid.world(*source_cell)
        )
        corridor = [
            tuple(pose[:3])
            if airborne_start
            else (lower_portal[0], lower_portal[1], entry_z)
        ]
        for key in simplify_voxel_path(voxel_path):
            point = voxel_center(key, origin, resolution)
            if math.dist(corridor[-1], point) > 1e-6:
                corridor.append(point)
        probe_goal = corridor[-1]
        selected_profile_mode = profile_modes[selected_goal]
        selected_support_z = candidate_supports.get(
            selected_goal,
            max(
                lower_z,
                probe_goal[2] - self.transition_probe_min_support_drop,
            ),
        )
        debug["reason"] = "accepted_partial_probe"
        debug["profile_mode"] = selected_profile_mode
        debug["waypoints"] = len(corridor)
        debug["probe_z"] = round(probe_goal[2], 3)
        debug["support_z"] = round(selected_support_z, 3)
        debug["cost"] = round(cost, 3)
        result = {
            "shaft": (probe_goal[0], probe_goal[1]),
            "lower_portal": lower_portal,
            "upper_portal": (probe_goal[0], probe_goal[1]),
            "entry_z": corridor[0][2],
            "exit_z": probe_goal[2],
            "evidence_fraction": 1.0,
            "source": "observed_supported_ascent_probe",
            "corridor": corridor,
            "partial_probe": True,
            "probe_profile_mode": selected_profile_mode,
            "visual_geometry_recovery": visual_geometry_recovery,
            "requires_full_confirmation": (
                selected_profile_mode == "linear_sparse"
            ),
            "support_z": selected_support_z,
            "search_cost": cost,
            "search_expansions": expansions,
        }
        if selected_profile_mode == "visual_direction_commitment":
            result["visual_direction_committed_probe"] = True
        elif selected_profile_mode == "turn_aware_commitment":
            result["turn_aware_committed_probe"] = True
        for name in (
            "visual_ascent_yaw",
            "visual_direction_confidence",
            "visual_confidence",
            "aggressive_visual_confirmation",
        ):
            if name in previous_detection:
                result[name] = previous_detection[name]
        return result

    def plan_forced_flight_escape(
        self, grid, pose, start_xy, goal_xy, floor_index, free_cloud_msg
    ):
        """强制使用一次起飞和落地，从无法掉头的前沿内部飞回已知安全点。"""
        free_points = self.cloud_points_in_map(free_cloud_msg)
        if not free_points:
            return None
        floor_z = self.ground_heights[floor_index]
        start_x, start_y = grid.world(*start_xy)
        goal_x, goal_y = grid.world(*goal_xy)
        flight_z = floor_z + self.escape_flight_height
        if not grid.is_vertical_column_free(
            start_x,
            start_y,
            floor_z,
            flight_z,
            self.stair_corridor_clearance,
        ) or not grid.is_vertical_column_free(
            goal_x,
            goal_y,
            floor_z,
            flight_z,
            self.stair_corridor_clearance,
        ):
            return None

        traversable, origin, resolution = self.build_observed_air_graph(
            grid,
            free_points,
            floor_z + 0.18,
            floor_z + self.max_flight_height + 0.25,
        )
        endpoint_radius = self.transition_corridor_endpoint_radius
        start_key = nearest_observed_voxel(
            (start_x, start_y, flight_z),
            traversable,
            origin,
            resolution,
            endpoint_radius,
            endpoint_radius,
        )
        goal_key = nearest_observed_voxel(
            (goal_x, goal_y, flight_z),
            traversable,
            origin,
            resolution,
            endpoint_radius,
            endpoint_radius,
        )
        if start_key is None or goal_key is None:
            return None
        voxel_path, _, _, search_cost, expansions = search_observed_corridor(
            traversable,
            {start_key: 0.0},
            {goal_key},
            resolution,
            self.transition_corridor_max_expansions,
            abort_check=self.abort_if_planning_cancelled,
        )
        if not voxel_path:
            return None

        air_points = [(start_x, start_y, voxel_center(start_key, origin, resolution)[2])]
        for key in simplify_voxel_path(voxel_path):
            point = voxel_center(key, origin, resolution)
            if math.dist(air_points[-1], point) > 1e-6:
                air_points.append(point)
        landing_air = (goal_x, goal_y, air_points[-1][2])
        if math.dist(air_points[-1], landing_air) > 1e-6:
            air_points.append(landing_air)

        points = [(pose[0], pose[1], floor_z)] + air_points + [
            (goal_x, goal_y, floor_z)
        ]
        levels = [-floor_index] + [1] * len(air_points) + [-floor_index]
        self.active_stair_corridor = list(air_points)
        # 路线的每个体素都具有真实自由观测，允许轨迹平滑器忽略台阶边缘造成的薄片膨胀。
        self.active_stair_corridor_trusted = True
        metrics = self.path_metrics(points, levels)
        total_cost = self.objective_cost(
            metrics["duration_s"],
            metrics["energy_wh"],
            0.16,
            metrics["switches"],
        )
        return points, levels, total_cost + 0.01 * search_cost, expansions

    def cloud_points_in_map(self, cloud_msg):
        if cloud_msg is None:
            return []
        if isinstance(cloud_msg, (list, tuple)):
            return [tuple(float(value) for value in point) for point in cloud_msg]
        frame = cloud_msg.header.frame_id or "map"
        translation = (0.0, 0.0, 0.0)
        rotation = (0.0, 0.0, 0.0, 1.0)
        if frame != "map":
            transform = self.tf_buffer.lookup_transform(
                "map", frame, rospy.Time(0), rospy.Duration(1.0)
            ).transform
            translation = (
                transform.translation.x,
                transform.translation.y,
                transform.translation.z,
            )
            rotation = (
                transform.rotation.x,
                transform.rotation.y,
                transform.rotation.z,
                transform.rotation.w,
            )
        points = []
        for point_index, point in enumerate(point_cloud2.read_points(
            cloud_msg, field_names=("x", "y", "z"), skip_nans=True
        )):
            if point_index % 256 == 0:
                self.abort_if_planning_cancelled()
            rotated = rotate_vector(rotation, point)
            points.append(
                (
                    rotated[0] + translation[0],
                    rotated[1] + translation[1],
                    rotated[2] + translation[2],
                )
            )
        return points

    @staticmethod
    def build_xy_point_index(points, cell_size):
        index = {}
        for point in points:
            key = (
                int(math.floor(point[0] / cell_size)),
                int(math.floor(point[1] / cell_size)),
            )
            index.setdefault(key, []).append(point)
        return index

    @staticmethod
    def nearby_indexed_points(index, cell_size, x, y, radius):
        center_x = int(math.floor(x / cell_size))
        center_y = int(math.floor(y / cell_size))
        cell_radius = int(math.ceil(radius / cell_size))
        radius_squared = radius * radius
        for offset_x in range(-cell_radius, cell_radius + 1):
            for offset_y in range(-cell_radius, cell_radius + 1):
                for point in index.get(
                    (center_x + offset_x, center_y + offset_y), ()
                ):
                    if (
                        (point[0] - x) ** 2 + (point[1] - y) ** 2
                        <= radius_squared
                    ):
                        yield point

    def supported_ground_cells(
        self, grid, floor_z, point_index, point_cell_size, require_grid_free
    ):
        # 支撑判据与候选楼梯井无关，先按楼层预计算一次，避免对每个井点重复扫描地板点云。
        supported_cells = set()
        for cell_y in range(grid.height):
            self.abort_if_planning_cancelled()
            for cell_x in range(grid.width):
                if require_grid_free and not grid.is_ground_free(cell_x, cell_y):
                    continue
                world_x, world_y = grid.world(cell_x, cell_y)
                support_points = [
                    point
                    for point in self.nearby_indexed_points(
                        point_index,
                        point_cell_size,
                        world_x,
                        world_y,
                        self.stair_portal_support_radius,
                    )
                    if abs(point[2] - floor_z)
                    <= self.stair_floor_height_tolerance
                ]
                support_quadrants = {}
                for point in support_points:
                    quadrant = (
                        point[0] >= world_x,
                        point[1] >= world_y,
                    )
                    support_quadrants[quadrant] = (
                        support_quadrants.get(quadrant, 0) + 1
                    )
                if support_points:
                    support_center_x = sum(
                        point[0] for point in support_points
                    ) / len(support_points)
                    support_center_y = sum(
                        point[1] for point in support_points
                    ) / len(support_points)
                    support_bias = math.hypot(
                        support_center_x - world_x,
                        support_center_y - world_y,
                    )
                else:
                    support_bias = float("inf")
                if (
                    len(support_points) >= self.stair_portal_min_support_points
                    and len(support_quadrants)
                    >= self.stair_portal_min_support_quadrants
                    and min(support_quadrants.values(), default=0)
                    >= self.stair_portal_min_points_per_quadrant
                    and support_bias <= self.stair_portal_max_support_bias
                ):
                    supported_cells.add((cell_x, cell_y))
        return supported_cells

    def interior_landing_support_cells(
        self,
        grid,
        floor_z,
        point_index,
        point_cell_size,
        candidate_cells,
    ):
        """从普通支撑栅格中保留具有宽阔真实测量面的最终落点。"""
        interior_cells = set()
        for cell_index, cell in enumerate(candidate_cells):
            if cell_index % 128 == 0:
                self.abort_if_planning_cancelled()
            world_x, world_y = grid.world(*cell)
            support_points = [
                point
                for point in self.nearby_indexed_points(
                    point_index,
                    point_cell_size,
                    world_x,
                    world_y,
                    self.transition_terminal_landing_support_radius,
                )
                if abs(point[2] - floor_z)
                <= self.stair_floor_height_tolerance
            ]
            if landing_support_patch_is_interior(
                support_points,
                world_x,
                world_y,
                self.transition_terminal_landing_min_support_points,
                self.transition_terminal_landing_min_support_quadrants,
                self.transition_terminal_landing_min_points_per_quadrant,
                self.transition_terminal_landing_max_support_bias,
            ):
                interior_cells.add(cell)
        return interior_cells

    def precise_air_segment_is_free(self, grid, start, end, clearance=None):
        clearance = self.stair_shaft_clearance if clearance is None else clearance
        distance = math.dist(start, end)
        steps = max(1, int(math.ceil(distance / self.stair_vertical_sample)))
        for step in range(steps + 1):
            ratio = float(step) / steps
            point = tuple(
                start[axis] + ratio * (end[axis] - start[axis])
                for axis in range(3)
            )
            if not grid.is_air_point_free_precise(
                point[0],
                point[1],
                point[2],
                clearance,
                self.vertical_margin,
            ):
                return False
        return True

    def nearest_supported_ground(
        self,
        grid,
        x,
        y,
        floor_z,
        point_index,
        point_cell_size,
        max_radius,
        min_radius=0.0,
        preferred_direction=None,
        minimum_alignment=-1.0,
        require_grid_free=True,
        supported_cells=None,
    ):
        center = grid.index(x, y)
        max_cells = int(math.ceil(max_radius / grid.resolution))
        best = None
        for radius in range(max_cells + 1):
            for offset_y in range(-radius, radius + 1):
                for offset_x in range(-radius, radius + 1):
                    if max(abs(offset_x), abs(offset_y)) != radius:
                        continue
                    cell = center[0] + offset_x, center[1] + offset_y
                    if not grid.in_bounds(cell[0], cell[1]):
                        continue
                    if require_grid_free and not grid.is_ground_free(
                        cell[0], cell[1]
                    ):
                        continue
                    if supported_cells is not None:
                        if cell not in supported_cells:
                            continue
                        support_points = None
                    else:
                        support_points = []
                    world_x, world_y = grid.world(cell[0], cell[1])
                    distance = math.hypot(world_x - x, world_y - y)
                    if distance + 1e-9 < min_radius:
                        continue
                    if preferred_direction is not None and distance > 1e-9:
                        preferred_norm = math.hypot(
                            preferred_direction[0], preferred_direction[1]
                        )
                        if preferred_norm > 1e-9:
                            alignment = (
                                (world_x - x) * preferred_direction[0]
                                + (world_y - y) * preferred_direction[1]
                            ) / (distance * preferred_norm)
                            if alignment < minimum_alignment:
                                continue
                    if support_points is None:
                        supported = True
                    else:
                        support_points = [
                            point
                            for point in self.nearby_indexed_points(
                                point_index,
                                point_cell_size,
                                world_x,
                                world_y,
                                self.stair_portal_support_radius,
                            )
                            if abs(point[2] - floor_z)
                            <= self.stair_floor_height_tolerance
                        ]
                    support_quadrants = {}
                    if support_points is not None:
                        for point in support_points:
                            quadrant = (
                                point[0] >= world_x,
                                point[1] >= world_y,
                            )
                            support_quadrants[quadrant] = (
                                support_quadrants.get(quadrant, 0) + 1
                            )
                        if support_points:
                            support_center_x = sum(
                                point[0] for point in support_points
                            ) / len(support_points)
                            support_center_y = sum(
                                point[1] for point in support_points
                            ) / len(support_points)
                            support_bias = math.hypot(
                                support_center_x - world_x,
                                support_center_y - world_y,
                            )
                        else:
                            support_bias = float("inf")
                        supported = (
                            len(support_points)
                            >= self.stair_portal_min_support_points
                            and len(support_quadrants)
                            >= self.stair_portal_min_support_quadrants
                            and min(support_quadrants.values(), default=0)
                            >= self.stair_portal_min_points_per_quadrant
                            and support_bias <= self.stair_portal_max_support_bias
                        )
                    if not supported:
                        continue
                    if best is None or distance < best[0]:
                        best = distance, cell
            if best is not None:
                return best[1]
        return None

    @staticmethod
    def rejected_stair_candidate_fields(entry):
        """兼容旧的 ``(x, y)`` 记录，并读取新的来源感知记录。"""
        if isinstance(entry, dict):
            return (
                float(entry["x"]),
                float(entry["y"]),
                str(entry.get("source") or "vertical_shaft"),
            )
        if len(entry) >= 3:
            return float(entry[0]), float(entry[1]), str(entry[2])
        return float(entry[0]), float(entry[1]), "vertical_shaft"

    def stair_candidate_blacklisted(
        self, x, y, candidate_source="vertical_shaft"
    ):
        same_source_radius = getattr(
            self, "stair_probe_blacklist_radius", 1.20
        )
        cross_source_radius = getattr(
            self, "stair_probe_cross_source_blacklist_radius", 0.30
        )
        for entry in getattr(self, "rejected_stair_shafts", ()):
            try:
                rejected_x, rejected_y, rejected_source = (
                    self.rejected_stair_candidate_fields(entry)
                )
            except (KeyError, TypeError, ValueError, IndexError):
                continue
            if stair_blacklist_applies(
                rejected_source,
                candidate_source,
                math.hypot(float(x) - rejected_x, float(y) - rejected_y),
                same_source_radius,
                cross_source_radius,
            ):
                return True
        return False

    def remember_rejected_stair_candidate(self, x, y, source):
        """登记被否决候选；同来源去重不能受跨来源的小防抖圈干扰。"""
        source = str(source or "vertical_shaft")
        radius = getattr(self, "stair_probe_blacklist_radius", 1.20)
        with self.lock:
            for entry in getattr(self, "rejected_stair_shafts", ()):
                try:
                    rejected_x, rejected_y, rejected_source = (
                        self.rejected_stair_candidate_fields(entry)
                    )
                except (KeyError, TypeError, ValueError, IndexError):
                    continue
                if (
                    rejected_source == source
                    and math.hypot(
                        float(x) - rejected_x, float(y) - rejected_y
                    )
                    <= radius + 1e-9
                ):
                    return False
            self.rejected_stair_shafts.append(
                (float(x), float(y), source)
            )
        return True

    def blacklist_active_stair_detection(self):
        detection = getattr(self, "last_stair_detection", None)
        if detection is None:
            return False
        shaft = tuple(detection["shaft"])
        return self.remember_rejected_stair_candidate(
            shaft[0], shaft[1], detection.get("source", "vertical_shaft")
        )

    def transition_candidate_confirmed(self, detection, pose):
        """要求独立几何视角达标，且部署视觉时至少确认过一次楼梯。"""
        now = rospy.Time.now()
        shaft = tuple(detection["shaft"])
        source = detection.get("source", "vertical_shaft")
        observation_pose = (float(pose[0]), float(pose[1]), float(pose[3]))
        current_visual_confirmed = bool(
            detection.get("visual_confirmed", False)
        )
        current_visual_confidence = (
            float(detection.get("visual_confidence", 0.0))
            if current_visual_confirmed
            else 0.0
        )
        recalled_visual_evidence = (
            {}
            if current_visual_confirmed
            else self.recent_visual_stair_confirmation_evidence(detection)
        )
        recalled_visual_confidence = float(
            recalled_visual_evidence.get("confidence", 0.0)
        )
        recalled_visual_confirmation = bool(
            recalled_visual_confidence > 0.0
        )
        visual_confirmed = bool(
            current_visual_confirmed or recalled_visual_confirmation
        )
        visual_confidence = max(
            current_visual_confidence, recalled_visual_confidence
        )
        detection["visual_confirmation_recalled"] = (
            recalled_visual_confirmation
        )
        if "visual_ascent_yaw" not in detection:
            try:
                recalled_yaw = float(
                    recalled_visual_evidence.get("approach_yaw")
                )
            except (TypeError, ValueError):
                recalled_yaw = float("nan")
            if math.isfinite(recalled_yaw):
                detection["visual_ascent_yaw"] = math.atan2(
                    math.sin(recalled_yaw), math.cos(recalled_yaw)
                )
                detection["visual_direction_confidence"] = (
                    recalled_visual_confidence
                )
        with self.lock:
            retained_clusters = []
            for cluster in getattr(self, "transition_candidate_clusters", ()):
                stamp = cluster.get("stamp", rospy.Time(0))
                age = (
                    float("inf")
                    if stamp == rospy.Time(0)
                    else (now - stamp).to_sec()
                )
                # 仿真时钟回跳代表上一轮运行留下的状态，不能跨轮复用。
                if (
                    -1e-6 <= age
                    <= self.transition_candidate_confirmation_timeout.to_sec()
                ):
                    retained_clusters.append(cluster)
            self.transition_candidate_clusters = retained_clusters
            cluster_index = matching_transition_candidate_cluster(
                self.transition_candidate_clusters,
                source,
                shaft[0],
                shaft[1],
                self.transition_candidate_confirmation_radius,
            )
            if cluster_index is None:
                cluster = {
                    "source": source,
                    "x": float(shaft[0]),
                    "y": float(shaft[1]),
                    "stamp": now,
                    "viewpoints": [observation_pose],
                    "visual_confirmed": visual_confirmed,
                    "visual_confidence": visual_confidence,
                }
                self.transition_candidate_clusters.append(cluster)
                cluster_index = len(self.transition_candidate_clusters) - 1
            else:
                cluster = self.transition_candidate_clusters[cluster_index]
                cluster["visual_confirmed"] = bool(
                    cluster.get("visual_confirmed", False)
                    or visual_confirmed
                )
                cluster["visual_confidence"] = max(
                    float(cluster.get("visual_confidence", 0.0)),
                    visual_confidence,
                )
                viewpoints = cluster.setdefault("viewpoints", [])
                independent = all(
                    independent_candidate_observation(
                        previous_pose,
                        observation_pose,
                        self.transition_candidate_min_viewpoint_translation,
                        self.transition_candidate_min_viewpoint_yaw,
                    )
                    for previous_pose in viewpoints
                )
                if independent:
                    viewpoints.append(observation_pose)
                    # 使用独立观测位置的均值，减少稀疏 ToF 引起的候选中心漂移。
                    count = float(len(viewpoints))
                    cluster["x"] += (float(shaft[0]) - cluster["x"]) / count
                    cluster["y"] += (float(shaft[1]) - cluster["y"]) / count
                    cluster["stamp"] = now

            # 下面的 pending 字段保留为当前候选的状态/调试接口；真正的累计数据
            # 已存入每个空间簇，切换到其他候选不会再清除这里对应的历史。
            self.pending_transition_candidate = (
                cluster["source"],
                cluster["x"],
                cluster["y"],
            )
            self.pending_transition_candidate_viewpoints = list(
                cluster.get("viewpoints", ())
            )
            self.pending_transition_candidate_count = len(
                self.pending_transition_candidate_viewpoints
            )
            self.pending_transition_candidate_stamp = cluster.get(
                "stamp", now
            )
            self.pending_transition_candidate_visual_confirmed = bool(
                cluster.get("visual_confirmed", False)
            )
            clustered_visual_confidence = float(
                cluster.get("visual_confidence", 0.0)
            )
            regular_required = transition_confirmation_requirement(
                self.transition_candidate_confirmation_count,
                self.pending_transition_candidate_visual_confirmed,
                self.visual_stair_confirmation_count,
                detection.get("requires_full_confirmation", False),
            )
            required = aggressive_visual_transition_confirmation_requirement(
                regular_required,
                self.pending_transition_candidate_visual_confirmed,
                clustered_visual_confidence,
                self.visual_stair_aggressive_confidence,
                detection.get("requires_full_confirmation", False),
                self.visual_stair_aggressive_confirmation_count,
                self.visual_stair_aggressive_sparse_confirmation_count,
            )
            aggressive_confirmation = required < regular_required
            if (
                detection.get("visual_stable_registered_hint", False)
                and not detection.get("requires_full_confirmation", False)
            ):
                # 多帧登记视觉 + 严格二维 ToF 上升剖面已经是两套独立证据。
                # 这里只取消重复原地规划次数，不绕过走廊、净空和碰撞检查。
                required = 1
            detection["visual_confirmation_confidence"] = (
                clustered_visual_confidence
            )
            detection["aggressive_visual_confirmation"] = bool(
                aggressive_confirmation
            )
            self.pending_transition_candidate_confirmation_required = required
            confirmed = transition_candidate_ready(
                self.pending_transition_candidate_count,
                required,
                self.pending_transition_candidate_visual_confirmed,
                self.transition_candidate_require_visual_confirmation,
            )
            visual_rejection_required = (
                transition_visual_rejection_requirement(
                    self.transition_candidate_visual_rejection_count,
                    self.transition_strict_geometry_visual_rejection_count,
                    source,
                    detection.get("visual_geometry_recovery", False),
                )
            )
            detection["visual_rejection_required"] = (
                visual_rejection_required
            )
            reject_without_visual = (
                transition_candidate_should_reject_without_visual(
                    self.pending_transition_candidate_count,
                    visual_rejection_required,
                    self.pending_transition_candidate_visual_confirmed,
                    self.transition_candidate_require_visual_confirmation,
                )
            )
            visual_recheck_action = transition_visual_recheck_action(
                reject_without_visual,
                visual_confirmed,
                self.pending_transition_visual_recheck,
                source,
                shaft[0],
                shaft[1],
                self.transition_candidate_confirmation_radius,
            )
            if visual_recheck_action == "clear":
                self.pending_transition_visual_recheck = None
                cluster.pop("visual_recheck_requested", None)
            if reject_without_visual:
                rejected_count = self.pending_transition_candidate_count
                rejected_candidate = self.pending_transition_candidate
                rejected_shaft = (
                    (rejected_candidate[1], rejected_candidate[2])
                    if rejected_candidate is not None
                    else shaft
                )
                if visual_recheck_action in ("request", "wait"):
                    if visual_recheck_action == "request":
                        self.pending_transition_visual_recheck = {
                            "source": source,
                            "x": float(rejected_shaft[0]),
                            "y": float(rejected_shaft[1]),
                            "phase": "pending",
                            "stamp": now,
                        }
                    cluster["visual_recheck_requested"] = True
                    detection["visual_recheck_requested"] = True
                    detection["visual_rejection_observation_count"] = (
                        rejected_count
                    )
                    # 这是“待回正复核”而不是最终否决。保留空间簇和 ToF 候选，
                    # 使回正后新恢复的视觉框能在下一次规划中完成联合确认。
                    return False
                self.remember_rejected_stair_candidate(
                    rejected_shaft[0],
                    rejected_shaft[1],
                    source,
                )
                # 只删除被视觉否决的空间簇，其他位置（尤其已获视觉确认的真楼梯）
                # 继续保留自己的多视角累计。
                if 0 <= cluster_index < len(self.transition_candidate_clusters):
                    self.transition_candidate_clusters.pop(cluster_index)
                self.pending_transition_candidate = None
                self.pending_transition_candidate_count = 0
                self.pending_transition_candidate_viewpoints = []
                self.pending_transition_candidate_stamp = rospy.Time(0)
                self.pending_transition_candidate_visual_confirmed = False
                self.pending_transition_visual_recheck = None
                detection["visual_rejected"] = True
                detection["visual_rejection_observation_count"] = rejected_count
                confirmed = False
        return confirmed

    def detect_stairwell(
        self,
        lower_grid,
        upper_grid,
        pose,
        goal,
        start_floor,
        transition_only,
        free_cloud_msg=None,
        free_points=None,
        floor_cloud_msg=None,
        floor_points=None,
    ):
        debug = {
            "samples": 0,
            "upper_floor": 0,
            "blacklisted": 0,
            "upper_portal": 0,
            "upper_bootstrap": 0,
            "lower_portal": 0,
            "vertical": 0,
            "lower_link": 0,
            "upper_link": 0,
            "upper_free": 0,
            "upper_approach": 0,
            "evidence": 0,
            "accepted": 0,
        }
        self.last_stair_detection_debug = debug
        if not getattr(self, "stair_detection_enabled", True) or upper_grid is None:
            debug["reason"] = "disabled_or_no_upper_grid"
            return None
        if free_points is None:
            free_points = self.cloud_points_in_map(free_cloud_msg)
        if floor_points is None:
            floor_points = self.cloud_points_in_map(floor_cloud_msg)
        if not free_points or not floor_points:
            debug["reason"] = "missing_free_or_floor_cloud"
            return None
        lower_z = min(self.ground_heights[start_floor], self.ground_heights[1 - start_floor])
        upper_z = max(self.ground_heights[start_floor], self.ground_heights[1 - start_floor])
        entry_z = lower_z + self.stair_entry_height
        exit_z = upper_z + self.stair_exit_height
        if exit_z <= entry_z:
            debug["reason"] = "invalid_vertical_range"
            return None

        evidence_cell = max(self.stair_detection_stride, self.stair_free_evidence_radius)
        evidence_index = self.build_xy_point_index(free_points, evidence_cell)
        floor_cell = max(
            self.stair_floor_opening_radius, self.stair_portal_support_radius
        )
        floor_index = self.build_xy_point_index(floor_points, floor_cell)
        lower_supported_cells = self.supported_ground_cells(
            lower_grid, lower_z, floor_index, floor_cell, True
        )
        upper_supported_free_cells = self.supported_ground_cells(
            upper_grid, upper_z, floor_index, floor_cell, True
        )
        # 楼板开口判断始终需要连续支撑面；是否允许在尚未形成二维自由栅格时
        # 使用观测平台，只影响上层入口选择，不应改变楼板本身的判定。
        upper_supported_observed_cells = self.supported_ground_cells(
            upper_grid, upper_z, floor_index, floor_cell, False
        )
        x_min = max(lower_grid.origin_x, upper_grid.origin_x)
        y_min = max(lower_grid.origin_y, upper_grid.origin_y)
        x_max = min(
            lower_grid.origin_x + lower_grid.width * lower_grid.resolution,
            upper_grid.origin_x + upper_grid.width * upper_grid.resolution,
        )
        y_max = min(
            lower_grid.origin_y + lower_grid.height * lower_grid.resolution,
            upper_grid.origin_y + upper_grid.height * upper_grid.resolution,
        )
        if x_max <= x_min or y_max <= y_min:
            debug["reason"] = "maps_do_not_overlap"
            return None

        z_samples = max(
            2, int(math.ceil((exit_z - entry_z) / self.stair_vertical_sample))
        )
        candidates = []
        x = x_min + 0.5 * self.stair_detection_stride
        while x < x_max:
            self.abort_if_planning_cancelled()
            y = y_min + 0.5 * self.stair_detection_stride
            while y < y_max:
                if debug["samples"] % 256 == 0:
                    self.abort_if_planning_cancelled()
                debug["samples"] += 1
                if self.stair_candidate_blacklisted(
                    x, y, "vertical_shaft"
                ):
                    debug["blacklisted"] += 1
                    y += self.stair_detection_stride
                    continue
                # 单个栏杆或高台阶点不能代表连续楼板；只有满足多象限支撑的
                # 平面单元才封闭候选开口，避免把 U 形楼梯整体误判成楼板。
                upper_floor_cell = upper_grid.index(x, y)
                upper_floor_present = (
                    upper_floor_cell in upper_supported_observed_cells
                )
                if upper_floor_present:
                    debug["upper_floor"] += 1
                    y += self.stair_detection_stride
                    continue
                upper_portal_cell = self.nearest_supported_ground(
                    upper_grid,
                    x,
                    y,
                    upper_z,
                    floor_index,
                    floor_cell,
                    self.stair_portal_search_radius,
                    self.stair_portal_min_offset,
                    supported_cells=upper_supported_free_cells,
                )
                if (
                    upper_portal_cell is None
                    and getattr(
                        self, "stair_allow_observed_upper_portal", True
                    )
                ):
                    upper_portal_cell = self.nearest_supported_ground(
                        upper_grid,
                        x,
                        y,
                        upper_z,
                        floor_index,
                        floor_cell,
                        self.stair_portal_search_radius,
                        self.stair_portal_min_offset,
                        require_grid_free=False,
                        supported_cells=upper_supported_observed_cells,
                    )
                    if upper_portal_cell is not None:
                        debug["upper_bootstrap"] += 1
                if upper_portal_cell is None:
                    debug["upper_portal"] += 1
                    y += self.stair_detection_stride
                    continue
                upper_portal = upper_grid.world(*upper_portal_cell)
                if not upper_grid.is_vertical_column_free(
                    upper_portal[0],
                    upper_portal[1],
                    upper_z,
                    exit_z,
                    self.stair_corridor_clearance,
                ):
                    debug["upper_link"] += 1
                    y += self.stair_detection_stride
                    continue
                preferred_direction = upper_portal[0] - x, upper_portal[1] - y
                lower_portal_cell = self.nearest_supported_ground(
                    lower_grid,
                    x,
                    y,
                    lower_z,
                    floor_index,
                    floor_cell,
                    self.stair_portal_search_radius,
                    self.stair_portal_min_offset,
                    preferred_direction,
                    self.stair_portal_alignment_cos,
                    supported_cells=lower_supported_cells,
                )
                if lower_portal_cell is None:
                    debug["lower_portal"] += 1
                    y += self.stair_detection_stride
                    continue
                lower_portal = lower_grid.world(*lower_portal_cell)
                shaft_bottom = (x, y, entry_z)
                shaft_top = (x, y, exit_z)
                lower_air = (lower_portal[0], lower_portal[1], entry_z)
                upper_air = (upper_portal[0], upper_portal[1], exit_z)
                if not self.precise_air_segment_is_free(
                    lower_grid, shaft_bottom, shaft_top
                ):
                    debug["vertical"] += 1
                    y += self.stair_detection_stride
                    continue
                if not self.precise_air_segment_is_free(
                    lower_grid, lower_air, shaft_bottom
                ):
                    debug["lower_link"] += 1
                    y += self.stair_detection_stride
                    continue
                if not self.precise_air_segment_is_free(
                    lower_grid, shaft_top, upper_air
                ):
                    debug["upper_link"] += 1
                    y += self.stair_detection_stride
                    continue
                nearby_free = list(
                    self.nearby_indexed_points(
                        evidence_index,
                        evidence_cell,
                        x,
                        y,
                        self.stair_free_evidence_radius,
                    )
                )
                observed_bins = set()
                upper_observed_bins = set()
                upper_approach_bins = set()
                for point in nearby_free:
                    if entry_z - self.stair_vertical_sample <= point[2] <= exit_z + self.stair_vertical_sample:
                        vertical_bin = min(
                            z_samples,
                            max(
                                0,
                                int(
                                    round(
                                        (point[2] - entry_z)
                                        / max(self.stair_vertical_sample, 1e-3)
                                    )
                                ),
                            ),
                        )
                        observed_bins.add(vertical_bin)
                        if point[2] >= upper_z + self.stair_upper_free_min_height:
                            upper_observed_bins.add(vertical_bin)
                        if point[2] >= upper_z - self.stair_upper_approach_margin:
                            upper_approach_bins.add(vertical_bin)
                if (
                    len(upper_observed_bins) < self.stair_min_upper_free_bins
                    and len(upper_approach_bins) < self.stair_min_upper_free_bins
                ):
                    debug["upper_free"] += 1
                    y += self.stair_detection_stride
                    continue
                if len(upper_observed_bins) < self.stair_min_upper_free_bins:
                    # 首次跨层前通常只能看到楼板底面；结合井口缺板和双平台支撑，
                    # 接近上层楼板的自由射线足以证明安全通道，而不会形成循环依赖。
                    debug["upper_approach"] += 1
                evidence_fraction = len(observed_bins) / float(z_samples + 1)
                if evidence_fraction < self.stair_min_free_bin_fraction:
                    debug["evidence"] += 1
                    y += self.stair_detection_stride
                    continue
                if start_floor == 0:
                    start_portal = lower_portal
                    goal_portal = upper_portal
                else:
                    start_portal = upper_portal
                    goal_portal = lower_portal
                approach_distance = math.hypot(
                    pose[0] - start_portal[0], pose[1] - start_portal[1]
                )
                goal_distance = 0.0 if transition_only else math.hypot(
                    goal[0] - goal_portal[0], goal[1] - goal_portal[1]
                )
                portal_distance = math.hypot(
                    lower_portal[0] - x, lower_portal[1] - y
                ) + math.hypot(upper_portal[0] - x, upper_portal[1] - y)
                score = (
                    4.0 * evidence_fraction
                    - 0.22 * portal_distance
                    - 0.04 * approach_distance
                    - 0.02 * goal_distance
                )
                candidates.append(
                    (
                        score,
                        {
                            "shaft": (x, y),
                            "lower_portal": lower_portal,
                            "upper_portal": upper_portal,
                            "lower_portal_cell": lower_portal_cell,
                            "upper_portal_cell": upper_portal_cell,
                            "entry_z": entry_z,
                            "exit_z": exit_z,
                            "evidence_fraction": evidence_fraction,
                            "source": "vertical_shaft",
                        },
                    )
                )
                debug["accepted"] += 1
                y += self.stair_detection_stride
            x += self.stair_detection_stride
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        detection = candidates[0][1]
        detection["score"] = candidates[0][0]
        return detection

    def plan_stair_transition(
        self,
        start_grid,
        goal_grid,
        pose,
        goal,
        start_xy,
        start_floor,
        goal_floor,
        free_cloud_msg=None,
        floor_cloud_msg=None,
        measured_floor_cloud_msg=None,
        transition_only=False,
        airborne_start=False,
        generation=None,
    ):
        if {start_floor, goal_floor} != {0, 1}:
            return None
        lower_grid = start_grid if start_floor == 0 else goal_grid
        upper_grid = goal_grid if goal_floor == 1 else start_grid
        # 自由/地板点云体量较大，跨层规划只转换一次，竖井与通用三维走廊搜索共享结果。
        free_points = self.cloud_points_in_map(free_cloud_msg)
        floor_points = self.cloud_points_in_map(floor_cloud_msg)
        measured_floor_points = self.cloud_points_in_map(
            measured_floor_cloud_msg
        )
        self.abort_if_planning_cancelled()
        detection = None
        if (
            not airborne_start
            and self.vertical_shaft_transition_enabled
        ):
            detection = self.detect_stairwell(
                lower_grid,
                upper_grid,
                pose,
                goal,
                start_floor,
                transition_only,
                free_points=free_points,
                floor_points=floor_points,
            )
        if detection is None and start_floor == 0:
            detection = self.detect_observed_transition_corridor(
                lower_grid,
                upper_grid,
                start_xy,
                start_floor,
                free_points,
                floor_points,
                measured_floor_points=measured_floor_points,
                pose=pose,
                airborne_start=airborne_start,
            )
        if (
            detection is None
            and start_floor == 0
            and transition_only
        ):
            detection = self.detect_observed_transition_probe(
                lower_grid,
                pose,
                start_xy,
                start_floor,
                free_points,
                floor_points,
                airborne_start=airborne_start,
            )
        if detection is not None:
            if airborne_start:
                self.inherit_visual_stair_direction(detection)
            visual_hint = self.current_visual_stair_hint()
            visual_confirmed = self.annotate_visual_stair_evidence(detection)
            shaft = detection.get("shaft")
            if shaft is not None:
                # 状态里记录在线候选位置和视觉匹配结果，便于区分“没识别到楼梯”
                # 与“已找到路线、正在等待多视角确认”，不参与任何坐标先验判断。
                self.last_stair_detection_debug["candidate_x"] = round(
                    float(shaft[0]), 3
                )
                self.last_stair_detection_debug["candidate_y"] = round(
                    float(shaft[1]), 3
                )
            self.last_stair_detection_debug["visual_confirmed"] = bool(
                visual_confirmed
            )
            if (
                visual_hint is not None
                and self.visual_stair_gate_when_available
                and not visual_confirmed
                and not detection.get("visual_geometry_recovery", False)
            ):
                # 模型已经在当前视野指出楼梯时，远处的纯几何候选更可能是桌柜或破面。
                # 暂不飞行，继续移动观察，等待两种证据在空间上达成一致。
                self.last_stair_detection_debug["reason"] = (
                    "geometry_visual_disagreement"
                )
                self.status_pub.publish(
                    "stair geometry disagrees with current visual hint; continuing mapping"
                )
                return None
            if (
                transition_only
                and not airborne_start
                and not self.transition_candidate_confirmed(detection, pose)
            ):
                visual_rejected = bool(detection.get("visual_rejected", False))
                visual_recheck_requested = bool(
                    detection.get("visual_recheck_requested", False)
                )
                self.last_stair_detection_debug["reason"] = (
                    "candidate_rejected_without_visual_confirmation"
                    if visual_rejected
                    else (
                        "candidate_waiting_for_final_visual_recheck"
                        if visual_recheck_requested
                        else "candidate_waiting_for_confirmation"
                    )
                )
                self.last_stair_detection_debug["confirmation_count"] = (
                    detection.get(
                        "visual_rejection_observation_count",
                        self.pending_transition_candidate_count,
                    )
                )
                self.last_stair_detection_debug["confirmation_required"] = (
                    getattr(
                        self,
                        "pending_transition_candidate_confirmation_required",
                        self.transition_candidate_confirmation_count,
                    )
                )
                self.last_stair_detection_debug["candidate_source"] = (
                    detection.get("source", "vertical_shaft")
                )
                self.last_stair_detection_debug[
                    "visual_rejection_required"
                ] = detection.get(
                    "visual_rejection_required",
                    self.transition_candidate_visual_rejection_count,
                )
                self.last_stair_detection_debug["visual_confirmation_seen"] = bool(
                    getattr(
                        self,
                        "pending_transition_candidate_visual_confirmed",
                        False,
                    )
                )
                self.last_stair_detection_debug["visual_confirmation_required"] = bool(
                    self.transition_candidate_require_visual_confirmation
                )
                self.last_stair_detection_debug["visual_confirmation_recalled"] = bool(
                    detection.get("visual_confirmation_recalled", False)
                )
                if visual_rejected:
                    self.status_pub.publish(
                        "geometric stair candidate (%s) rejected after %d independent views without NanoDet confirmation; searching elsewhere"
                        % (
                            detection.get("source", "vertical_shaft"),
                            detection["visual_rejection_observation_count"],
                        )
                    )
                    # 已经完成回正后的最后一次复核，不再重复旋转并重新开放该
                    # 候选；让本轮规划退出后搜索其他空间位置。
                    return None
                if visual_recheck_requested:
                    self.status_pub.publish(
                        "geometric stair candidate (%s) reached %d independent views without NanoDet response; returning for one final front-view recheck"
                        % (
                            detection.get("source", "vertical_shaft"),
                            detection["visual_rejection_observation_count"],
                        )
                    )
                confirmation_approach = (
                    None
                    if (
                        visual_recheck_requested
                        or detection.get(
                            "aggressive_visual_confirmation", False
                        )
                    )
                    else self.plan_transition_confirmation_approach(
                        lower_grid,
                        start_xy,
                        pose,
                        detection,
                        start_floor,
                    )
                )
                if confirmation_approach is not None:
                    return confirmation_approach
                if self.start_transition_confirmation_scan(
                    generation,
                    pose,
                    detection,
                    final_visual_recheck=visual_recheck_requested,
                ):
                    return None
                self.last_stair_detection_debug["reason"] = (
                    "confirmation_scan_exhausted"
                )
                return None
            lower_portal = detection["lower_portal"]
            upper_portal = detection["upper_portal"]
            shaft_x, shaft_y = detection["shaft"]
            corridor_up = detection.get("corridor") or [
                (lower_portal[0], lower_portal[1], detection["entry_z"]),
                (shaft_x, shaft_y, detection["entry_z"]),
                (shaft_x, shaft_y, detection["exit_z"]),
                (upper_portal[0], upper_portal[1], detection["exit_z"]),
            ]
            self.last_stair_detection = detection
            observed_corridor = detection.get("source") in (
                "observed_free_voxel_corridor",
                "observed_terminal_landing_corridor",
                "observed_supported_ascent_probe",
            )
            partial_probe = bool(detection.get("partial_probe", False))
            self.active_stair_corridor_trusted = observed_corridor
            self.transition_probe_plan = partial_probe
            if partial_probe:
                self.transition_probe_active = True
            profile_mode = detection.get("probe_profile_mode")
            if profile_mode == "visual_direction_commitment":
                self.last_transition_mode_text = (
                    "vision-directed committed ascent"
                )
            elif profile_mode == "turn_aware_commitment":
                self.last_transition_mode_text = (
                    "turn-aware committed ascent"
                )
            elif profile_mode == "terminal_continuation":
                self.last_transition_mode_text = (
                    "terminal staged-ascent continuation"
                )
            elif profile_mode == "verified_continuation":
                self.last_transition_mode_text = (
                    "verified staged-ascent continuation"
                )
            elif partial_probe:
                self.last_transition_mode_text = "supported staged-ascent probe"
            elif detection.get("source") == "observed_terminal_landing_corridor":
                self.last_transition_mode_text = (
                    "observed terminal landing corridor"
                )
            elif observed_corridor:
                self.last_transition_mode_text = (
                    "observed free-space stair corridor"
                )
            else:
                self.last_transition_mode_text = "detected-shaft hybrid"
            if hasattr(self, "status_pub"):
                visual_prefix = (
                    "high-confidence vision + ToF: "
                    if detection.get(
                        "aggressive_visual_confirmation", False
                    )
                    else ("vision + ToF: " if visual_confirmed else "")
                )
                if partial_probe:
                    if (
                        detection.get("probe_profile_mode")
                        == "visual_direction_commitment"
                    ):
                        self.status_pub.publish(
                            "high-confidence stair direction committed; following observed free voxels upward to z %.2f"
                            % detection["exit_z"]
                        )
                    elif (
                        detection.get("probe_profile_mode")
                        == "turn_aware_commitment"
                    ):
                        self.status_pub.publish(
                            "high-confidence stair execution committed; using local ToF support to follow the turn upward to z %.2f"
                            % detection["exit_z"]
                        )
                    elif (
                        detection.get("probe_profile_mode")
                        == "terminal_continuation"
                    ):
                        self.status_pub.publish(
                            "%sverified stair tail is shorter than a full profile; probing local terminal support at z %.2f"
                            % (visual_prefix, detection["exit_z"])
                        )
                    elif (
                        detection.get("probe_profile_mode")
                        == "verified_continuation"
                    ):
                        self.status_pub.publish(
                            "%sverified stair turns after the intermediate landing; continuing on local rising support at z %.2f"
                            % (visual_prefix, detection["exit_z"])
                        )
                    else:
                        self.status_pub.publish(
                            "%supper landing not visible; probing observed support at z %.2f"
                            % (
                                visual_prefix,
                                detection["exit_z"],
                            )
                        )
                elif observed_corridor:
                    if (
                        detection.get("source")
                        == "observed_terminal_landing_corridor"
                    ):
                        self.status_pub.publish(
                            "%slocal upper-floor support connected to the verified ascent; completing landing"
                            % visual_prefix
                        )
                    else:
                        self.status_pub.publish(
                            "%scross-floor corridor found from %d observed free voxels"
                            % (
                                visual_prefix
                                if visual_prefix
                                else "prior-free ",
                                self.last_stair_detection_debug.get(
                                    "free_voxels", 0
                                ),
                            )
                        )
                else:
                    self.status_pub.publish(
                        "stairwell detected at %.2f, %.2f with %.0f%% vertical free evidence"
                        % (
                            shaft_x,
                            shaft_y,
                            100.0 * detection["evidence_fraction"],
                        )
                    )
        else:
            return None
        self.active_stair_corridor = list(corridor_up)

        start_portal = lower_portal if start_floor == 0 else upper_portal
        if airborne_start:
            stair_x, stair_y = pose[0], pose[1]
            points = [tuple(pose[:3])]
            levels = [1]
            approach_expansions = 0
        else:
            stair_xy = start_grid.nearest_ground(
                start_portal[0],
                start_portal[1],
                self.stair_portal_search_radius,
            )
            if stair_xy is None:
                return None
            approach_cells, _, approach_expansions = self.ground_astar(
                start_grid, start_xy, stair_xy
            )
            if not approach_cells:
                return None
            approach_states = [
                (cell[0], cell[1], -start_floor) for cell in approach_cells
            ]
            approach_states = self.simplify_states(approach_states)
            points, levels = self.states_to_points(
                start_grid, approach_states
            )
            points[0] = (
                pose[0],
                pose[1],
                self.ground_heights[start_floor],
            )
            stair_x, stair_y = start_grid.world(stair_xy[0], stair_xy[1])
            points[-1] = (
                stair_x,
                stair_y,
                self.ground_heights[start_floor],
            )
            if start_floor == 0 and observed_corridor:
                original_ground_endpoint = points[-1]
                points = trim_ground_approach_for_takeoff(
                    points,
                    self.transition_ground_takeoff_standoff,
                )
                levels = [-start_floor] * len(points)
                stair_x, stair_y = points[-1][0], points[-1][1]
                applied_standoff = math.hypot(
                    original_ground_endpoint[0] - stair_x,
                    original_ground_endpoint[1] - stair_y,
                )
                self.last_stair_detection_debug[
                    "ground_takeoff_standoff"
                ] = round(applied_standoff, 3)
                self.last_stair_detection_debug[
                    "ground_takeoff_standoff_applied"
                ] = bool(applied_standoff > 1e-6)

        corridor = (
            list(corridor_up)
            if start_floor == 0
            else list(reversed(corridor_up))
        )
        if not corridor:
            return None
        first_air = (stair_x, stair_y, corridor[0][2])
        if math.dist(points[-1], first_air) > 1e-6:
            points.append(first_air)
            levels.append(1)
        for corridor_point in corridor:
            if math.dist(points[-1], corridor_point) < 1e-6:
                continue
            points.append(corridor_point)
            levels.append(1)
        if detection.get("partial_probe", False):
            metrics = self.path_metrics(points, levels)
            total_cost = self.objective_cost(
                metrics["duration_s"],
                metrics["energy_wh"],
                0.18,
                metrics["switches"],
            )
            return (
                points,
                levels,
                total_cost + 0.01 * detection.get("search_cost", 0.0),
                approach_expansions
                + detection.get("search_expansions", 0),
            )

        self.transition_probe_plan = False
        target_portal = upper_portal if goal_floor == 1 else lower_portal
        landing_portal = target_portal[0], target_portal[1]
        if math.hypot(
            points[-1][0] - landing_portal[0],
            points[-1][1] - landing_portal[1],
        ) > 1e-6:
            points.append((landing_portal[0], landing_portal[1], points[-1][2]))
            levels.append(1)
        points.append(
            (
                landing_portal[0],
                landing_portal[1],
                self.ground_heights[goal_floor],
            )
        )
        levels.append(-goal_floor)
        points, levels, ascent_approach_raised = (
            raise_observed_ascent_approaches(
                points,
                levels,
                detection.get("source", ""),
            )
        )
        self.last_stair_detection_debug["ascent_approach_raised"] = bool(
            ascent_approach_raised
        )
        if ascent_approach_raised and hasattr(self, "status_pub"):
            self.status_pub.publish(
                "observed ascent route will climb before crossing a supported edge"
            )
        points, levels, terminal_hover_climb_raised = (
            raise_terminal_clearance_from_verified_hover(
                points,
                levels,
                detection.get("source", ""),
                self.transition_terminal_hover_climb_clearance,
                self.transition_terminal_hover_climb_max_horizontal,
            )
        )
        self.last_stair_detection_debug[
            "terminal_hover_climb_raised"
        ] = bool(terminal_hover_climb_raised)
        if terminal_hover_climb_raised and hasattr(self, "status_pub"):
            self.status_pub.publish(
                "terminal landing will climb above the floor edge from the verified hover column"
            )

        goal_expansions = 0
        requires_goal_leg = not transition_only and math.hypot(
            goal[0] - landing_portal[0], goal[1] - landing_portal[1]
        ) > self.goal_tolerance
        if requires_goal_leg and goal_grid is None:
            return None
        if requires_goal_leg and goal_grid is not None:
            upper_start = goal_grid.nearest_ground(
                landing_portal[0], landing_portal[1], 1.2
            )
            goal_xy = goal_grid.nearest_ground(goal[0], goal[1], 0.9)
            if upper_start is not None and goal_xy is not None:
                goal_cells, _, goal_expansions = self.ground_astar(
                    goal_grid, upper_start, goal_xy
                )
                if goal_cells:
                    goal_states = [
                        (cell[0], cell[1], -goal_floor)
                        for cell in goal_cells
                    ]
                    goal_points, goal_levels = self.states_to_points(
                        goal_grid, self.simplify_states(goal_states)
                    )
                    points.extend(goal_points[1:])
                    levels.extend(goal_levels[1:])
                    safe_goal_x, safe_goal_y = goal_grid.world(goal_xy[0], goal_xy[1])
                    points[-1] = (
                        safe_goal_x,
                        safe_goal_y,
                        self.ground_heights[goal_floor],
                    )
                elif requires_goal_leg:
                    return None
            elif requires_goal_leg:
                return None
        metrics = self.path_metrics(points, levels)
        transition_risk = 0.12 if detection is not None else 0.25
        total_cost = self.objective_cost(
            metrics["duration_s"],
            metrics["energy_wh"],
            transition_risk,
            metrics["switches"],
        )
        return points, levels, total_cost, approach_expansions + goal_expansions

    def plan_transition_confirmation_approach(
        self,
        lower_grid,
        start_xy,
        pose,
        detection,
        start_floor,
    ):
        """先沿已知自由地面接近候选，再做视觉和 ToF 独立视角确认。

        从房间另一端原地旋转时，楼梯在 320x320 图像中可能过小。这里复用正式
        上楼路线相同的地面 A* 接近逻辑，只走到楼梯下平台附近，不起飞、不越过
        未确认结构；抵达后再旋转扫描，因此不会把几何候选直接当成楼梯。
        """
        if lower_grid is None or start_xy is None:
            return None
        lower_portal = detection.get("lower_portal")
        shaft = detection.get("shaft")
        if lower_portal is None or shaft is None:
            return None
        observation_xy = lower_grid.nearest_ground(
            lower_portal[0], lower_portal[1], self.stair_portal_search_radius
        )
        if observation_xy is None:
            return None
        observation_x, observation_y = lower_grid.world(
            observation_xy[0], observation_xy[1]
        )
        if math.hypot(
            observation_x - pose[0], observation_y - pose[1]
        ) < self.transition_confirmation_approach_distance:
            return None
        approach_cells, approach_cost, approach_expansions = self.ground_astar(
            lower_grid, start_xy, observation_xy
        )
        if len(approach_cells) < 2:
            return None
        approach_states = [
            (cell[0], cell[1], -start_floor) for cell in approach_cells
        ]
        approach_states = self.simplify_states(approach_states)
        points, levels = self.states_to_points(lower_grid, approach_states)
        floor_z = self.ground_heights[start_floor]
        points[0] = (pose[0], pose[1], floor_z)
        points[-1] = (observation_x, observation_y, floor_z)
        observation_yaw = math.atan2(
            float(shaft[1]) - observation_y,
            float(shaft[0]) - observation_x,
        )
        metrics = self.path_metrics(points, levels)
        total_cost = self.objective_cost(
            metrics["duration_s"],
            metrics["energy_wh"],
            0.08,
            metrics["switches"],
        )
        with self.lock:
            self.transition_confirmation_approach_plan = True
            self.transition_confirmation_approach_yaw = observation_yaw
            self.transition_confirmation_approach_detection = dict(detection)
            self.last_transition_mode_text = (
                "stair candidate observation approach"
            )
        self.status_pub.publish(
            "strict stair geometry found; approaching its lower platform for visual confirmation"
        )
        return (
            points,
            levels,
            total_cost + 0.01 * approach_cost,
            approach_expansions,
        )

    @staticmethod
    def bspline_point(control_points, parameter):
        degree = min(3, len(control_points) - 1)
        last = len(control_points) - 1
        if degree <= 0:
            return tuple(control_points[0])
        knots = [0.0] * (degree + 1)
        interior_count = last - degree
        knots.extend(
            float(index) / (interior_count + 1)
            for index in range(1, interior_count + 1)
        )
        knots.extend([1.0] * (degree + 1))
        if parameter >= 1.0:
            span = last
        else:
            span = degree
            while span < last and not (
                knots[span] <= parameter < knots[span + 1]
            ):
                span += 1
        values = [
            list(control_points[span - degree + index])
            for index in range(degree + 1)
        ]
        for recursion in range(1, degree + 1):
            for index in range(degree, recursion - 1, -1):
                knot_index = span - degree + index
                denominator = knots[knot_index + degree - recursion + 1] - knots[knot_index]
                alpha = (
                    0.0
                    if abs(denominator) < 1e-9
                    else (parameter - knots[knot_index]) / denominator
                )
                values[index] = [
                    (1.0 - alpha) * values[index - 1][axis]
                    + alpha * values[index][axis]
                    for axis in range(3)
                ]
        return tuple(values[degree])

    def smooth_run(self, points):
        if len(points) < 2:
            return list(points)
        length = sum(
            math.sqrt(
                (current[0] - previous[0]) ** 2
                + (current[1] - previous[1]) ** 2
                + (current[2] - previous[2]) ** 2
            )
            for previous, current in zip(points, points[1:])
        )
        sample_count = max(
            len(points) * 2,
            int(math.ceil(length / max(0.04, self.bspline_spacing))) + 1,
        )
        return [
            self.bspline_point(points, float(index) / (sample_count - 1))
            for index in range(sample_count)
        ]

    def smooth_constrained_run(self, points):
        if len(points) < 3:
            return self.smooth_run(points)
        output = [points[0]]
        for index in range(1, len(points) - 1):
            previous = points[index - 1]
            current = points[index]
            following = points[index + 1]
            incoming_length = math.dist(previous, current)
            outgoing_length = math.dist(current, following)
            if min(incoming_length, outgoing_length) < 1e-6:
                continue
            corner_distance = min(
                self.bspline_corner_radius,
                0.30 * incoming_length,
                0.30 * outgoing_length,
            )
            entry = tuple(
                current[axis]
                + (previous[axis] - current[axis])
                * corner_distance
                / incoming_length
                for axis in range(3)
            )
            exit_point = tuple(
                current[axis]
                + (following[axis] - current[axis])
                * corner_distance
                / outgoing_length
                for axis in range(3)
            )
            straight = self.smooth_run([output[-1], entry])
            output.extend(straight[1:])
            corner = self.smooth_run([entry, current, exit_point])
            output.extend(corner[1:])
        straight = self.smooth_run([output[-1], points[-1]])
        output.extend(straight[1:])
        return output

    def smooth_air_run(self, points):
        preserve_min = getattr(self, "stair_vertical_preserve_min", 0.80)
        preserve_xy = getattr(self, "stair_vertical_preserve_xy", 0.26)
        vertical_segments = [
            index
            for index, (start, end) in enumerate(zip(points, points[1:]))
            if abs(end[2] - start[2]) >= preserve_min
            and math.hypot(end[0] - start[0], end[1] - start[1])
            <= preserve_xy
        ]
        if not vertical_segments:
            return self.smooth_constrained_run(points)
        output = []
        cursor = 0
        for segment_index in vertical_segments:
            before = self.smooth_constrained_run(points[cursor : segment_index + 1])
            if output and before and math.dist(output[-1], before[0]) < 1e-6:
                before = before[1:]
            output.extend(before)
            vertical_end = points[segment_index + 1]
            if not output or math.dist(output[-1], vertical_end) >= 1e-6:
                output.append(vertical_end)
            cursor = segment_index + 1
        after = self.smooth_constrained_run(points[cursor:])
        if output and after and math.dist(output[-1], after[0]) < 1e-6:
            after = after[1:]
        output.extend(after)
        return output

    def smooth_path(
        self,
        points,
        levels,
        grids=None,
        preserve_air_geometry=False,
    ):
        if not self.bspline_enabled or len(points) < 3:
            return list(points), list(levels), False
        smoothed_points = []
        smoothed_levels = []
        smoothing_applied = False
        run_start = 0
        for index in range(1, len(points) + 1):
            previous_level = levels[index - 1]
            previous_key = (previous_level > 0, -previous_level if previous_level <= 0 else 0)
            current_key = None
            if index < len(points):
                current_level = levels[index]
                current_key = (current_level > 0, -current_level if current_level <= 0 else 0)
            if index < len(points) and current_key == previous_key:
                continue
            run_points = points[run_start:index]
            run_level = levels[run_start]
            if run_level > 0 and preserve_air_geometry:
                # 已观测楼梯走廊由实时 ToF 自由体素和承载面验证。这里保留竖升柱、
                # 平台转向和楼板横移的硬拐点，避免 B 样条圆角把路线带向栏杆或
                # 楼板边缘；随后仍会线性加密并执行碰撞复核。
                output = list(run_points)
            else:
                output = (
                    self.smooth_air_run(run_points)
                    if run_level > 0
                    else self.smooth_constrained_run(run_points)
                )
            output_levels = [run_level] * len(output)
            if grids is not None and not self.validate_smoothed_path(
                output, output_levels, grids
            ):
                output = list(run_points)
                output_levels = [run_level] * len(output)
            else:
                smoothing_applied |= len(output) > len(run_points)
            if smoothed_points and output and math.dist(smoothed_points[-1], output[0]) < 1e-6:
                output = output[1:]
                output_levels = output_levels[1:]
            smoothed_points.extend(output)
            smoothed_levels.extend(output_levels)
            run_start = index
        return smoothed_points, smoothed_levels, smoothing_applied

    def densify_path(self, points, levels):
        if len(points) < 2:
            return list(points), list(levels)
        dense_points = [points[0]]
        dense_levels = [levels[0]]
        spacing = max(0.04, self.bspline_spacing)
        for index in range(1, len(points)):
            previous = points[index - 1]
            current = points[index]
            distance = math.dist(previous, current)
            steps = max(1, int(math.ceil(distance / spacing)))
            for step in range(1, steps + 1):
                ratio = float(step) / steps
                dense_points.append(
                    tuple(
                        previous[axis] + ratio * (current[axis] - previous[axis])
                        for axis in range(3)
                    )
                )
                if levels[index - 1] <= 0 and levels[index] > 0:
                    dense_levels.append(levels[index])
                elif levels[index - 1] > 0 and levels[index] <= 0 and step < steps:
                    dense_levels.append(levels[index - 1])
                else:
                    dense_levels.append(levels[index])
        return dense_points, dense_levels

    @staticmethod
    def point_curvature(previous, current, following):
        side_a = math.dist(previous, current)
        side_b = math.dist(current, following)
        side_c = math.dist(previous, following)
        if min(side_a, side_b, side_c) < 1e-6:
            return 0.0
        vector_a = tuple(current[index] - previous[index] for index in range(3))
        vector_b = tuple(following[index] - previous[index] for index in range(3))
        cross = (
            vector_a[1] * vector_b[2] - vector_a[2] * vector_b[1],
            vector_a[2] * vector_b[0] - vector_a[0] * vector_b[2],
            vector_a[0] * vector_b[1] - vector_a[1] * vector_b[0],
        )
        twice_area = math.sqrt(sum(value * value for value in cross))
        return 2.0 * twice_area / (side_a * side_b * side_c)

    def validate_smoothed_path(self, points, levels, grids):
        self.last_trajectory_validation_failure = None
        clearance_grid = next((grid for grid in grids.values() if grid is not None), None)
        for index, (point, level) in enumerate(zip(points, levels)):
            if index in (0, len(points) - 1):
                continue
            if level <= 0:
                floor_index = -level
                grid = grids.get(floor_index)
                if grid is None:
                    continue
                cell = grid.index(point[0], point[1])
                if not grid.is_ground_free(cell[0], cell[1]):
                    self.last_trajectory_validation_failure = {
                        "index": index,
                        "point": tuple(point),
                        "reason": "ground_cell_not_free",
                    }
                    return False
            elif clearance_grid is None or not clearance_grid.is_air_point_free(
                point[0], point[1], point[2], require_known=False
            ):
                floor_transition = self.air_collision_is_floor_transition(
                    index, points, levels, grids
                )
                precise_stair_clearance = (
                    clearance_grid is not None
                    and self.point_follows_stair_corridor(point)
                    and (
                        getattr(self, "active_stair_corridor_trusted", False)
                        or clearance_grid.is_air_point_free_precise(
                            point[0],
                            point[1],
                            point[2],
                            self.stair_corridor_clearance,
                            self.vertical_margin,
                        )
                    )
                )
                if not floor_transition and not precise_stair_clearance:
                    self.last_trajectory_validation_failure = {
                        "index": index,
                        "point": tuple(point),
                        "reason": (
                            "air_clearance_grid_unavailable"
                            if clearance_grid is None
                            else "air_point_not_free"
                        ),
                    }
                    return False
        return True

    @staticmethod
    def point_segment_distance(point, start, end):
        delta = tuple(end[axis] - start[axis] for axis in range(3))
        length_squared = sum(value * value for value in delta)
        if length_squared <= 1e-9:
            return math.dist(point, start)
        ratio = sum(
            (point[axis] - start[axis]) * delta[axis] for axis in range(3)
        ) / length_squared
        ratio = max(0.0, min(1.0, ratio))
        projection = tuple(
            start[axis] + ratio * delta[axis] for axis in range(3)
        )
        return math.dist(point, projection)

    def point_follows_stair_corridor(self, point):
        corridor = getattr(self, "active_stair_corridor", None) or []
        return any(
            self.point_segment_distance(point, start, end)
            <= self.stair_corridor_validation_tolerance
            for start, end in zip(
                corridor, corridor[1:]
            )
        )

    def air_collision_is_floor_transition(self, index, points, levels, grids):
        maximum_distance = max(
            self.floor_takeoff_clearance, self.floor_landing_window
        ) + 0.25
        for direction in (-1, 1):
            cursor = index
            travelled = 0.0
            while 0 <= cursor + direction < len(points):
                next_cursor = cursor + direction
                travelled += math.dist(points[cursor], points[next_cursor])
                if travelled > maximum_distance:
                    break
                cursor = next_cursor
                if levels[cursor] > 0:
                    continue
                floor_index = -levels[cursor]
                if not (0 <= floor_index < len(self.ground_heights)):
                    break
                floor_height = self.ground_heights[floor_index]
                if not (
                    floor_height - 0.05
                    <= points[index][2]
                    <= floor_height + maximum_distance
                ):
                    break
                if math.hypot(
                    points[index][0] - points[cursor][0],
                    points[index][1] - points[cursor][1],
                ) > self.transition_support_radius:
                    break
                grid = grids.get(floor_index)
                if grid is not None:
                    cell = grid.index(points[cursor][0], points[cursor][1])
                    if grid.is_ground_free(cell[0], cell[1]):
                        return True
                detection = getattr(self, "last_stair_detection", None)
                if detection is not None:
                    portal_name = (
                        "lower_portal" if floor_index == 0 else "upper_portal"
                    )
                    portal = detection.get(portal_name)
                    if portal is not None and math.hypot(
                        points[cursor][0] - portal[0],
                        points[cursor][1] - portal[1],
                    ) <= max(0.65, self.transition_support_radius):
                        return True
                break
        return False

    def time_parameterize(self, points, levels):
        if not points:
            return [], 0.0, 0.0
        speeds = []
        max_curvature = 0.0
        for index, point in enumerate(points):
            air = levels[index] > 0
            limit = self.flight_speed if air else self.ground_speed
            if 0 < index < len(points) - 1:
                curvature = self.point_curvature(points[index - 1], point, points[index + 1])
                max_curvature = max(max_curvature, curvature)
                if air and curvature > 1e-5:
                    limit = min(
                        limit,
                        math.sqrt(self.flight_max_lateral_accel / curvature),
                    )
            if air and index + 1 < len(points):
                delta = tuple(points[index + 1][axis] - point[axis] for axis in range(3))
                distance = math.sqrt(sum(value * value for value in delta))
                if distance > 1e-6:
                    horizontal_fraction = math.hypot(delta[0], delta[1]) / distance
                    vertical_fraction = abs(delta[2]) / distance
                    if horizontal_fraction > 1e-6:
                        limit = min(limit, self.flight_speed / horizontal_fraction)
                    if vertical_fraction > 1e-6:
                        limit = min(limit, self.vertical_speed / vertical_fraction)
            speeds.append(max(0.08, limit))
        speeds[0] = 0.0
        speeds[-1] = 0.0
        for index in range(1, len(points)):
            if (levels[index] > 0) != (levels[index - 1] > 0):
                speeds[index - 1] = 0.0
                speeds[index] = 0.0
        for index in range(1, len(points)):
            distance = math.dist(points[index - 1], points[index])
            acceleration = self.flight_max_accel if levels[index] > 0 else self.ground_max_accel
            speeds[index] = min(
                speeds[index],
                math.sqrt(max(0.0, speeds[index - 1] ** 2 + 2.0 * acceleration * distance)),
            )
        for index in range(len(points) - 2, -1, -1):
            distance = math.dist(points[index], points[index + 1])
            acceleration = self.flight_max_accel if levels[index] > 0 else self.ground_max_accel
            speeds[index] = min(
                speeds[index],
                math.sqrt(max(0.0, speeds[index + 1] ** 2 + 2.0 * acceleration * distance)),
            )
        duration = 0.0
        for index in range(1, len(points)):
            distance = math.dist(points[index - 1], points[index])
            average_speed = 0.5 * (speeds[index - 1] + speeds[index])
            duration += distance / max(0.08, average_speed)
            if (levels[index] > 0) != (levels[index - 1] > 0):
                duration += (
                    self.takeoff_settle_s if levels[index] > 0 else self.landing_settle_s
                )
        return speeds, max_curvature, duration

    def finalize_plan(
        self, generation, raw_points, raw_levels, total_cost, expansions, grids, mode_text
    ):
        # 发布也是锁存状态的一部分，必须和 generation 检查在同一把锁内；否则超时
        # 清空 RViz 后，旧线程仍可能在最后一刻把过期路径重新发布出来。
        with self.lock:
            self.abort_if_planning_cancelled()
            self.publish_raw_path(raw_points)
        detection = getattr(self, "last_stair_detection", None) or {}
        preserve_terminal_geometry = terminal_landing_requires_exact_air_geometry(
            detection.get("source", ""),
            getattr(self, "internal_transition_request", False),
        )
        preserve_transition_geometry = (
            observed_transition_requires_exact_air_geometry(
                detection.get("source", ""),
                getattr(self, "internal_transition_request", False),
            )
        )
        points, levels, smoothing_applied = self.smooth_path(
            raw_points,
            raw_levels,
            grids=grids,
            preserve_air_geometry=preserve_transition_geometry,
        )
        self.abort_if_planning_cancelled()
        points, levels = self.densify_path(points, levels)
        if not self.validate_smoothed_path(points, levels, grids):
            points, levels = self.densify_path(raw_points, raw_levels)
            smoothing_applied = False
            if not self.validate_smoothed_path(points, levels, grids):
                detection = getattr(self, "last_stair_detection", None)
                validation_failure = getattr(
                    self, "last_trajectory_validation_failure", None
                )
                suffix = (
                    " at shaft %.2f, %.2f" % tuple(detection["shaft"])
                    if detection is not None
                    else ""
                )
                if validation_failure is not None:
                    failed_point = validation_failure["point"]
                    suffix += (
                        " near waypoint %d (%.2f, %.2f, %.2f; %s)"
                        % (
                            validation_failure["index"],
                            failed_point[0],
                            failed_point[1],
                            failed_point[2],
                            validation_failure["reason"],
                        )
                    )
                    # 终端走廊只在在线点云组合恰好失败时出现，保留短原始航点和
                    # 精确失败点，便于区分“平台没找到”与“找到了但轨迹复核过严”。
                    rospy.logwarn(
                        "Observed transition trajectory rejected: source=%s%s raw=%s",
                        detection.get("source", "") if detection else "",
                        suffix,
                        [tuple(round(value, 3) for value in point) for point in raw_points],
                    )
                pose = self.current_pose()
                start_floor = min(
                    max(
                        0,
                        int(
                            getattr(
                                self, "active_transition_start_floor", 0
                            )
                        ),
                    ),
                    len(self.ground_heights) - 1,
                )
                if (
                    pose is not None
                    and airborne_transition_failure_requires_recovery(
                        getattr(self, "internal_transition_request", False),
                        getattr(self, "transition_probe_active", False),
                        pose[2],
                        self.ground_heights[start_floor],
                    )
                ):
                    if (
                        detection is not None
                        and detection.get("source")
                        == "observed_terminal_landing_corridor"
                    ):
                        upper_portal = detection.get("upper_portal")
                        if upper_portal is not None:
                            self.remember_rejected_stair_candidate(
                                upper_portal[0],
                                upper_portal[1],
                                "observed_terminal_landing_corridor",
                            )
                    # 终端路线碰撞通常来自刚补入的楼板边缘体素。先在已验证悬停点
                    # 等待新点云并尝试另一条在线走廊；同时排除刚被后端明确否决的
                    # 落地区域，避免有限补扫次数全部浪费在同一条撞护栏路线。重复
                    # 失败后 defer 仍会沿完整已验证路线返航。
                    self.status_pub.publish(
                        "terminal transition trajectory rejected%s; holding for a fresh observed-route replan"
                        % suffix
                    )
                    if self.defer_or_abort_transition_probe(generation, pose):
                        return
                if getattr(self, "internal_transition_request", False):
                    self.blacklist_active_stair_detection()
                self.finish_failed(
                    generation,
                    "planning failed: trajectory backend found a collision" + suffix,
                )
                return
        speeds, max_curvature, trajectory_duration = self.time_parameterize(points, levels)
        metrics = self.path_metrics(points, levels)
        if not self.route_feasible(metrics):
            self.finish_failed(generation, "planning failed: battery reserve would be violated")
            return
        metrics["score"] = round(total_cost, 5)
        metrics["expanded"] = expansions
        metrics["raw_waypoints"] = len(raw_points)
        metrics["trajectory_waypoints"] = len(points)
        metrics["bspline_applied"] = smoothing_applied
        metrics["terminal_geometry_preserved"] = preserve_terminal_geometry
        metrics["observed_transition_geometry_preserved"] = (
            preserve_transition_geometry
        )
        metrics["max_curvature"] = round(max_curvature, 4)
        metrics["trajectory_duration_s"] = round(trajectory_duration, 3)
        with self.lock:
            self.abort_if_planning_cancelled()
            self.path_points = points
            self.path_levels = levels
            self.path_speeds = speeds
            self.path_index = 1 if len(points) > 1 else 0
            self.execution_progress_index = self.path_index
            self.execution_progress_pose = None
            self.execution_progress_time = rospy.Time.now()
            self.planning = False
            self.planning_generation = 0
            self.planning_started_at = rospy.Time(0)
            if self.internal_transition_request:
                self.transition_execution_committed = True
                self.transition_committed_pub.publish(True)
            self.planning_pub.publish(False)
            self.publish_path(points, levels)
            self.speed_profile_pub.publish(Float32MultiArray(data=speeds))
            self.metrics_pub.publish(json.dumps(metrics, separators=(",", ":")))
            self.active_pub.publish(True)
            self.status_pub.publish(
                "%s path ready: %d→%d waypoints, %.1f s, %.3f Wh, score %.3f"
                % (
                    mode_text,
                    len(raw_points),
                    len(points),
                    metrics["duration_s"],
                    metrics["energy_wh"],
                    total_cost,
                )
            )

    def path_metrics(self, points, levels):
        duration = 0.0
        energy_wh = 0.0
        switches = 0
        ground_distance = 0.0
        flight_distance = 0.0
        for index in range(1, len(points)):
            previous = points[index - 1]
            current = points[index]
            previous_air = levels[index - 1] > 0
            current_air = levels[index] > 0
            horizontal = math.hypot(current[0] - previous[0], current[1] - previous[1])
            vertical = abs(current[2] - previous[2])
            if not previous_air and not current_air:
                segment_duration = horizontal / max(self.ground_speed, 1e-3)
                segment_energy = segment_duration * self.ground_move_w / 3600.0
                ground_distance += horizontal
            elif previous_air and current_air:
                segment_duration = max(
                    horizontal / max(self.flight_speed, 1e-3),
                    vertical / max(self.vertical_speed, 1e-3),
                )
                segment_energy = segment_duration * self.flight_move_w / 3600.0
                flight_distance += math.sqrt(horizontal * horizontal + vertical * vertical)
            else:
                switches += 1
                settle = self.takeoff_settle_s if current_air else self.landing_settle_s
                movement = vertical / max(self.vertical_speed, 1e-3)
                segment_duration = movement + settle
                segment_energy = (
                    movement * self.flight_move_w + settle * self.hover_w
                ) / 3600.0
                flight_distance += vertical
            duration += segment_duration
            energy_wh += segment_energy
        return {
            "duration_s": round(duration, 3),
            "energy_wh": round(energy_wh, 5),
            "battery_fraction": round(energy_wh / max(self.battery_wh, 1e-3), 6),
            "switches": switches,
            "ground_distance_m": round(ground_distance, 3),
            "flight_distance_m": round(flight_distance, 3),
            "uses_flight": any(level > 0 for level in levels),
            "flight_ground_energy_per_meter_ratio": round(
                (self.flight_move_w / max(self.flight_speed, 1e-3))
                / (self.ground_move_w / max(self.ground_speed, 1e-3)),
                3,
            ),
        }

    def finish_failed(self, generation, status):
        with self.lock:
            if generation != self.goal_generation:
                return
            self.planning = False
            self.planning_generation = 0
            self.planning_started_at = rospy.Time(0)
            self.path_points = []
            self.path_levels = []
            self.path_speeds = []
            self.transition_execution_committed = False
            self.clear_published_paths()
            self.planning_pub.publish(False)
            self.transition_committed_pub.publish(False)
            self.active_pub.publish(False)
            self.speed_limit_pub.publish(Float32(data=0.0))
            self.mode_command_pub.publish("hold")
            self.mode_pub.publish("failed")
            self.status_pub.publish(status)

    @staticmethod
    def simplify_states(states):
        if len(states) < 3:
            return states
        def direction(delta):
            divisor = 0
            for value in delta:
                divisor = math.gcd(divisor, abs(value))
            if divisor == 0:
                return delta
            return tuple(value // divisor for value in delta)

        simplified = [states[0]]
        for index in range(1, len(states) - 1):
            previous = simplified[-1]
            current = states[index]
            following = states[index + 1]
            if previous[2] != current[2] or current[2] != following[2]:
                simplified.append(current)
                continue
            incoming = (
                current[0] - previous[0],
                current[1] - previous[1],
                current[2] - previous[2],
            )
            outgoing = (
                following[0] - current[0],
                following[1] - current[1],
                following[2] - current[2],
            )
            if direction(incoming) != direction(outgoing):
                simplified.append(current)
        simplified.append(states[-1])
        return simplified

    def heuristic(self, state, goal_xy, flight_levels=None):
        dx = state[0] - goal_xy[0]
        dy = state[1] - goal_xy[1]
        distance = math.hypot(dx, dy) * self.resolution
        duration = distance / max(self.ground_speed, 1e-3)
        energy_wh = duration * self.ground_move_w / 3600.0
        estimate = self.objective_cost(duration, energy_wh, 0.0, 0)
        levels = flight_levels or self.flight_levels
        if state[2] > 0 and state[2] <= len(levels):
            flight_z = levels[state[2] - 1]
            landing_vertical = min(
                abs(flight_z - floor_height) for floor_height in self.ground_heights
            )
            estimate += self.transition_cost(False, landing_vertical)
        return estimate

    def objective_cost(self, duration_s, energy_wh, risk, switches):
        battery_soc = getattr(self, "battery_soc", 1.0)
        low_soc_pressure = 1.0 + 2.0 * max(0.0, (0.35 - battery_soc) / 0.35)
        return (
            self.time_weight * duration_s / 60.0
            + self.energy_weight * low_soc_pressure * energy_wh / max(self.energy_reference_wh, 1e-3)
            + self.risk_weight * risk * duration_s / 60.0
            + self.switch_weight * switches
        )

    def route_feasible(self, metrics):
        battery_soc = getattr(self, "battery_soc", 1.0)
        usable_wh = max(0.0, battery_soc - self.reserve_soc) * self.battery_wh
        metrics["start_soc"] = round(battery_soc, 5)
        metrics["reserve_soc"] = round(self.reserve_soc, 5)
        metrics["usable_energy_wh"] = round(usable_wh, 5)
        metrics["battery_feasible"] = metrics["energy_wh"] <= usable_wh + 1e-9
        return metrics["battery_feasible"]

    def ground_edge_cost(self, distance, risk):
        duration = distance / max(self.ground_speed, 1e-3)
        return self.objective_cost(
            duration, duration * self.ground_move_w / 3600.0, risk, 0
        )

    def flight_edge_cost(self, horizontal, vertical, risk):
        duration = max(
            horizontal / max(self.flight_speed, 1e-3),
            vertical / max(self.vertical_speed, 1e-3),
        )
        return self.objective_cost(
            duration, duration * self.flight_move_w / 3600.0, risk, 0
        )

    def transition_cost(self, takeoff, vertical):
        movement = vertical / max(self.vertical_speed, 1e-3)
        settle = self.takeoff_settle_s if takeoff else self.landing_settle_s
        energy_wh = (
            movement * self.flight_move_w + settle * self.hover_w
        ) / 3600.0
        return self.objective_cost(movement + settle, energy_wh, 0.25, 1)

    def hybrid_astar(self, grid, start_xy, goal_xy, start_floor=0, goal_floor=0):
        start = (start_xy[0], start_xy[1], -start_floor)
        goal = (goal_xy[0], goal_xy[1], -goal_floor)
        queue = [(self.heuristic(start, goal_xy, grid.flight_levels), 0.0, start)]
        costs = {start: 0.0}
        parents = {start: None}
        expansions = 0
        ground_moves = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
        ]
        air_moves = []
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    air_moves.append((dx, dy, dz, math.sqrt(dx * dx + dy * dy + dz * dz)))

        while queue and expansions < self.max_expansions:
            if expansions % 256 == 0:
                self.abort_if_planning_cancelled()
            _, current_cost, state = heapq.heappop(queue)
            if current_cost > costs.get(state, float("inf")) + 1e-9:
                continue
            if state == goal:
                path = []
                cursor = state
                while cursor is not None:
                    path.append(cursor)
                    cursor = parents[cursor]
                path.reverse()
                return path, current_cost, expansions
            expansions += 1
            ix, iy, level = state
            neighbors = []
            if level <= 0:
                floor_index = -level
                for dx, dy, length in ground_moves:
                    nx, ny = ix + dx, iy + dy
                    if not grid.is_ground_free(nx, ny):
                        continue
                    if dx != 0 and dy != 0:
                        if not grid.is_ground_free(ix + dx, iy) or not grid.is_ground_free(ix, iy + dy):
                            continue
                    distance = length * self.resolution
                    neighbors.append(
                        ((nx, ny, level), self.ground_edge_cost(distance, grid.ground_risk(nx, ny)))
                    )
                target_height = self.ground_heights[floor_index] + self.floor_takeoff_clearance
                takeoff_level = min(range(1, len(grid.flight_levels) + 1), key=lambda item: abs(grid.flight_levels[item - 1] - target_height))
                if grid.is_air_free(ix, iy, takeoff_level):
                    target_z = grid.flight_levels[takeoff_level - 1] - self.ground_heights[floor_index]
                    neighbors.append(
                        ((ix, iy, takeoff_level), self.transition_cost(True, max(0.0, target_z)))
                    )
            else:
                for dx, dy, dz, length in air_moves:
                    next_level = level + dz
                    nx, ny = ix + dx, iy + dy
                    if not grid.is_air_free(nx, ny, next_level):
                        continue
                    if dx != 0 and dy != 0:
                        if not grid.is_air_free(ix + dx, iy, level) or not grid.is_air_free(ix, iy + dy, level):
                            continue
                    horizontal = math.hypot(dx, dy) * self.resolution
                    vertical = abs(
                        grid.flight_levels[next_level - 1] - grid.flight_levels[level - 1]
                    )
                    edge = self.flight_edge_cost(
                        horizontal, vertical, grid.air_risk(nx, ny, next_level)
                    )
                    neighbors.append(((nx, ny, next_level), edge))
                flight_z = grid.flight_levels[level - 1]
                for floor_index in sorted({start_floor, goal_floor}):
                    floor_z = self.ground_heights[floor_index]
                    if floor_z <= flight_z <= floor_z + self.floor_landing_window:
                        if grid.is_landing_free(
                            ix,
                            iy,
                            floor_index,
                            self.ground_heights,
                            self.floor_takeoff_clearance,
                            flight_z,
                        ):
                            vertical = max(0.0, flight_z - floor_z)
                            neighbors.append(
                                ((ix, iy, -floor_index), self.transition_cost(False, vertical))
                            )

            for next_state, edge_cost in neighbors:
                next_cost = current_cost + edge_cost
                if next_cost + 1e-9 >= costs.get(next_state, float("inf")):
                    continue
                costs[next_state] = next_cost
                parents[next_state] = state
                priority = next_cost + self.heuristic(
                    next_state, goal_xy, grid.flight_levels
                )
                heapq.heappush(queue, (priority, next_cost, next_state))
        return [], float("inf"), expansions

    def path_message(self, points):
        stamp = rospy.Time.now()
        path = Path()
        path.header.stamp = stamp
        path.header.frame_id = "map"
        for index, point in enumerate(points):
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = point[0]
            pose.pose.position.y = point[1]
            pose.pose.position.z = point[2]
            if index + 1 < len(points):
                next_point = points[index + 1]
                yaw = math.atan2(next_point[1] - point[1], next_point[0] - point[0])
            else:
                yaw = self.goal_yaw
            pose.pose.orientation = quaternion_from_yaw(yaw)
            path.poses.append(pose)
        return path

    def clear_published_paths(self):
        """清空 ROS 锁存路径，并显式删除 RViz 中仍保留的线段 Marker。"""
        empty_path = self.path_message([])
        self.path_pub.publish(empty_path)
        self.raw_path_pub.publish(empty_path)
        self.modes_pub.publish(Int32MultiArray(data=[]))
        delete_all = Marker()
        delete_all.header = empty_path.header
        delete_all.action = Marker.DELETEALL
        self.markers_pub.publish(MarkerArray(markers=[delete_all]))

    def publish_raw_path(self, points):
        self.raw_path_pub.publish(self.path_message(points))

    def publish_path(self, points, levels):
        path = self.path_message(points)
        self.path_pub.publish(path)
        self.modes_pub.publish(Int32MultiArray(data=[AIR if level > 0 else GROUND for level in levels]))

        markers = MarkerArray()
        for marker_id, mode in enumerate((GROUND, AIR)):
            marker = Marker()
            marker.header = path.header
            marker.ns = "bimodal_path"
            marker.id = marker_id
            marker.type = Marker.LINE_LIST
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            # 线宽只影响 RViz。地面段略细、空中段稍粗，既能区分模式，也不会
            # 在俯视视角下遮住楼梯踏步、门洞和局部体素。
            marker.scale.x = 0.018 if mode == GROUND else 0.028
            if mode == GROUND:
                marker.color.r, marker.color.g, marker.color.b = 0.12, 0.85, 0.25
            else:
                route_kind = getattr(self, "active_route_kind", "navigation")
                if route_kind == "escape":
                    # 橙色专门表示同层飞行脱困，避免和蓝色楼梯探测混淆。
                    marker.color.r, marker.color.g, marker.color.b = 1.0, 0.45, 0.05
                elif route_kind == "transition":
                    marker.color.r, marker.color.g, marker.color.b = 0.05, 0.70, 1.0
                else:
                    marker.color.r, marker.color.g, marker.color.b = 0.62, 0.30, 0.95
            marker.color.a = 0.95
            for index in range(len(points) - 1):
                segment_air = levels[index] > 0 or levels[index + 1] > 0
                if segment_air != (mode == AIR):
                    continue
                for value in (points[index], points[index + 1]):
                    marker.points.append(Point(x=value[0], y=value[1], z=value[2] + 0.04))
            markers.markers.append(marker)
        self.markers_pub.publish(markers)

    def waypoint_mode(self, index, levels):
        level = levels[index]
        previous = levels[index - 1] if index > 0 else levels[0]
        if level > 0 and previous <= 0:
            return "takeoff"
        if level <= 0 and previous > 0:
            return "landing"
        return "flight" if level > 0 else "ground"

    def publish_transition_probe_hover(self, pose, status=None, target_yaw=None):
        """在新点云融合期间保持当前位置，不把探测段误报成跨层成功。"""
        setpoint = PoseStamped()
        setpoint.header.stamp = rospy.Time.now()
        setpoint.header.frame_id = "map"
        setpoint.pose.position.x = pose[0]
        setpoint.pose.position.y = pose[1]
        setpoint.pose.position.z = pose[2]
        setpoint.pose.orientation = quaternion_from_yaw(
            pose[3] if target_yaw is None else target_yaw
        )
        self.setpoint_pub.publish(setpoint)
        self.speed_limit_pub.publish(Float32(data=0.08))
        self.mode_command_pub.publish("flight")
        self.mode_pub.publish("transition-probe-hover")
        self.active_pub.publish(True)
        self.succeeded_pub.publish(False)
        if status:
            self.status_pub.publish(status)

    def transition_target_floor_index(self):
        """返回当前跨层目标最接近的楼层，不使用任何楼梯固定坐标。"""
        with self.lock:
            goal = self.goal
            start_floor = min(
                max(0, int(self.active_transition_start_floor)),
                len(self.ground_heights) - 1,
            )
        if goal is not None:
            return min(
                range(len(self.ground_heights)),
                key=lambda index: abs(self.ground_heights[index] - goal[2]),
            )
        if len(self.ground_heights) <= 1:
            return start_floor
        return 1 - start_floor

    def upper_floor_support_ready(self, pose):
        """只对新的下视 ToF 帧累计确认，避免一帧数据被定时器重复计数。"""
        target_floor = self.transition_target_floor_index()
        target_z = self.ground_heights[target_floor]
        now = rospy.Time.now()
        with self.lock:
            scan = self.down_scan
            received = self.down_scan_received
            generation = self.down_scan_generation
            last_generation = self.upper_floor_commit_last_down_generation
        if (
            scan is None
            or received == rospy.Time(0)
            or now - received > self.transition_upper_floor_commit_sensor_timeout
        ):
            with self.lock:
                self.upper_floor_commit_count = 0
            return False
        if generation == last_generation:
            return False
        observed = upper_platform_support_observed(
            pose[2],
            target_z,
            scan.ranges,
            self.transition_upper_floor_commit_height_tolerance,
            self.transition_upper_floor_commit_max_down_range,
        )
        with self.lock:
            self.upper_floor_commit_last_down_generation = generation
            self.upper_floor_commit_count = (
                self.upper_floor_commit_count + 1 if observed else 0
            )
            return (
                self.upper_floor_commit_count
                >= self.transition_upper_floor_commit_samples
            )

    def upper_floor_support_confirmation_progress(self):
        """返回当前平台连续确认进度，供执行器在首帧命中后先刹停再复核。"""
        with self.lock:
            return (
                int(self.upper_floor_commit_count),
                int(self.transition_upper_floor_commit_samples),
            )

    def defer_upper_floor_rescue(self, generation, pose, reason):
        """进入楼顶承诺区后悬停全周扫描，有限次局部续接后才允许返航。

        旧逻辑在最后一小段点云暂时缺失时会立刻反转全部已验证路线。对60°窄视场
        ToF而言，楼顶出口经常要等机器人转过一个完整角度才会出现；因此在已经完成
        多段真实爬升且接近目标楼层时，优先保住当前高度并扩大局部搜索范围。
        """
        target_floor = self.transition_target_floor_index()
        target_z = self.ground_heights[target_floor]
        with self.lock:
            if generation != self.goal_generation:
                return False
            start_floor = min(
                max(0, int(self.active_transition_start_floor)),
                len(self.ground_heights) - 1,
            )
            allowed = upper_floor_rescue_allowed(
                pose[2],
                self.ground_heights[start_floor],
                target_z,
                self.transition_probe_stages,
                self.transition_upper_floor_rescue_min_probe_stages,
                self.active_stair_corridor_trusted,
                self.transition_upper_floor_rescue_height_margin,
                self.upper_floor_rescue_replans,
                self.transition_upper_floor_rescue_replan_limit,
            )
            if not allowed:
                return False
            now = rospy.Time.now()
            self.upper_floor_rescue_replans += 1
            attempt = self.upper_floor_rescue_replans
            self.upper_floor_rescue_pending = True
            self.planning = False
            self.planning_generation = 0
            self.planning_started_at = rospy.Time(0)
            self.transition_probe_active = True
            self.transition_probe_plan = False
            self.transition_probe_waiting = True
            self.transition_probe_wait_until = (
                now + self.transition_upper_floor_rescue_dwell
            )
            self.transition_probe_scan_started = now
            self.transition_probe_scan_base_yaw = float(pose[3])
            self.transition_probe_hover_pose = tuple(pose)
            # 接近楼顶后优先寻找水平出口，避免继续对着楼板下表面竖升。
            self.transition_probe_ceiling_limited = True
            # 让自适应局部半径直接进入楼顶扩大档位。候选、完整路径和平台落点
            # 仍分别受 rescue probe/goal/path/landing 半径约束，并继续禁止明显下降，
            # 因而不会把几米外的家具支撑误当成二楼出口。
            self.transition_probe_empty_replans = max(
                self.transition_probe_empty_replans,
                self.transition_probe_no_progress_replans + attempt,
            )
            self.path_points = []
            self.path_levels = []
            self.path_speeds = []
            self.path_index = 0
            self.execution_progress_index = 0
            self.execution_progress_pose = tuple(pose)
            self.execution_progress_time = now
            self.last_mode = "flight"
        self.clear_published_paths()
        self.planning_pub.publish(False)
        self.publish_transition_probe_hover(
            pose,
            (
                "%s; upper-floor commitment zone active, holding altitude and scanning "
                "for the landing exit (%d/%d)"
            )
            % (
                reason,
                attempt,
                self.transition_upper_floor_rescue_replan_limit,
            ),
        )
        return True

    def commit_upper_floor_landing(self, pose):
        """脚下平台连续确认后生成单向落地段，禁止再次构造回一楼的反向路线。"""
        target_floor = self.transition_target_floor_index()
        target_z = self.ground_heights[target_floor]
        landing_point = (float(pose[0]), float(pose[1]), float(target_z))
        points = [tuple(pose[:3]), landing_point]
        levels = [1, -target_floor]
        speeds, _, _ = self.time_parameterize(points, levels)
        with self.lock:
            self.planning = False
            self.planning_generation = 0
            self.planning_started_at = rospy.Time(0)
            self.path_points = points
            self.path_levels = levels
            self.path_speeds = speeds
            self.path_index = 1
            self.transition_probe_active = False
            self.transition_probe_plan = False
            self.transition_probe_waiting = False
            self.transition_probe_wait_until = rospy.Time(0)
            self.transition_recovery = False
            self.transition_recovery_status = ""
            self.upper_floor_landing_committed = True
            self.upper_floor_rescue_replans = 0
            self.upper_floor_rescue_pending = False
            self.execution_progress_index = 1
            self.execution_progress_pose = tuple(pose)
            self.execution_progress_time = rospy.Time.now()
            self.last_mode = ""
        self.planning_pub.publish(False)
        self.active_pub.publish(True)
        self.publish_path(points, levels)
        self.status_pub.publish(
            "upper-floor platform confirmed by height and down-facing ToF; committing landing"
        )
        return True

    def publish_transition_confirmation_setpoint(self, pose, target_yaw):
        """由双模控制器执行地面原地扫描，避免重新开放 ``cmd_vel`` 产生抢权。"""
        setpoint = PoseStamped()
        setpoint.header.stamp = rospy.Time.now()
        setpoint.header.frame_id = "map"
        setpoint.pose.position.x = pose[0]
        setpoint.pose.position.y = pose[1]
        setpoint.pose.position.z = self.ground_heights[
            min(
                max(0, int(self.active_transition_start_floor)),
                len(self.ground_heights) - 1,
            )
        ]
        setpoint.pose.orientation = quaternion_from_yaw(target_yaw)
        self.setpoint_pub.publish(setpoint)
        # 原地转向不需要平移速度，但控制器的偏航通道仍按正常角加速度工作。
        self.speed_limit_pub.publish(Float32(data=0.0))
        self.mode_command_pub.publish("ground")
        self.mode_pub.publish("stair-confirmation-scan")
        self.active_pub.publish(True)
        self.succeeded_pub.publish(False)

    def start_transition_confirmation_scan(
        self,
        generation,
        pose,
        detection,
        final_visual_recheck=False,
    ):
        """在候选附近主动转到新朝向，取得真正独立的视觉和 ToF 观测。"""
        if generation is None:
            return False
        with self.lock:
            if (
                generation != self.goal_generation
                or not self.internal_transition_request
                or self.transition_confirmation_scan_steps
                >= self.transition_confirmation_scan_max_steps
            ):
                return False
            self.transition_confirmation_scan_steps += 1
            step = self.transition_confirmation_scan_steps
            if step == 1:
                self.transition_confirmation_scan_base_yaw = float(pose[3])
            target_yaw = stair_confirmation_scan_target_yaw(
                pose[3],
                self.transition_confirmation_scan_yaw_step,
                self.transition_confirmation_scan_base_yaw,
                final_visual_recheck,
            )
            if final_visual_recheck:
                pending_recheck = self.pending_transition_visual_recheck
                shaft = detection.get("shaft", (float("inf"), float("inf")))
                if (
                    transition_visual_recheck_action(
                        True,
                        False,
                        pending_recheck,
                        detection.get("source", "vertical_shaft"),
                        shaft[0],
                        shaft[1],
                        self.transition_candidate_confirmation_radius,
                    )
                    == "wait"
                ):
                    pending_recheck["phase"] = "returning"
                    pending_recheck["stamp"] = rospy.Time.now()
            self.planning = False
            self.planning_generation = 0
            self.planning_started_at = rospy.Time(0)
            self.path_points = []
            self.path_levels = []
            self.path_speeds = []
            self.path_index = 0
            self.transition_confirmation_scan_active = True
            self.transition_confirmation_scan_target = (
                float(pose[0]),
                float(pose[1]),
                self.ground_heights[
                    min(
                        max(0, int(self.active_transition_start_floor)),
                        len(self.ground_heights) - 1,
                    )
                ],
                target_yaw,
            )
            self.transition_confirmation_scan_reached = rospy.Time(0)
            self.execution_progress_pose = tuple(pose)
            self.execution_progress_time = rospy.Time.now()
            self.last_mode = "ground"
        self.clear_published_paths()
        self.planning_pub.publish(False)
        self.publish_transition_confirmation_setpoint(pose, target_yaw)
        shaft = detection.get("shaft", (float("nan"), float("nan")))
        if final_visual_recheck:
            status = (
                "unconfirmed stair geometry at %.2f, %.2f; returning to the original evidence heading for a final visual recheck (%d/%d)"
                % (
                    float(shaft[0]),
                    float(shaft[1]),
                    step,
                    self.transition_confirmation_scan_max_steps,
                )
            )
        elif detection.get("aggressive_visual_confirmation", False):
            status = (
                "high-confidence vision + ToF stair at %.2f, %.2f; taking one fast independent view before immediate takeoff (%d/%d)"
                % (
                    float(shaft[0]),
                    float(shaft[1]),
                    self.pending_transition_candidate_count,
                    self.pending_transition_candidate_confirmation_required,
                )
            )
        else:
            status = (
                "stair candidate at %.2f, %.2f needs an independent view; rotating in place (%d/%d)"
                % (
                    float(shaft[0]),
                    float(shaft[1]),
                    step,
                    self.transition_confirmation_scan_max_steps,
                )
            )
        self.status_pub.publish(status)
        return True

    def start_transition_confirmation_replan(self, pose):
        """新朝向稳定后立即从最新点云重规划，不再依赖管理器重复同一目标。"""
        with self.lock:
            if self.planning or not self.transition_confirmation_scan_active:
                return False
            self.goal_generation += 1
            generation = self.goal_generation
            self.planning = True
            self.planning_generation = generation
            self.planning_started_at = rospy.Time.now()
            self.transition_confirmation_scan_active = False
            self.transition_confirmation_scan_target = None
            self.transition_confirmation_scan_reached = rospy.Time(0)
            pending_recheck = self.pending_transition_visual_recheck
            if (
                pending_recheck is not None
                and pending_recheck.get("phase") == "returning"
            ):
                # 只有控制器确实到达原始证据朝向并完成驻留后，下一次无视觉
                # 结果才有资格成为最终否决，避免并发重规划提前拉黑真楼梯。
                pending_recheck["phase"] = "ready"
                pending_recheck["stamp"] = rospy.Time.now()
            self.path_points = []
            self.path_levels = []
            self.path_speeds = []
            self.path_index = 0
            self.execution_progress_index = 0
            self.execution_progress_pose = tuple(pose)
            self.execution_progress_time = rospy.Time.now()
            # 重规划开始前控制器会被显式切到 hold。若这里继续保留扫描阶段的
            # ``last_mode=ground``，新路线首个地面航点会误以为模式无需更新，
            # 导致控制器始终悬停并在数秒后触发假停滞。
            self.last_mode = ""
        self.active_pub.publish(False)
        self.speed_limit_pub.publish(Float32(data=0.0))
        self.mode_command_pub.publish("hold")
        self.mode_pub.publish("planning")
        self.planning_pub.publish(True)
        self.status_pub.publish(
            "independent stair view captured; rebuilding the cross-floor route"
        )
        thread = threading.Thread(target=self.plan_goal, args=(generation,))
        thread.daemon = True
        thread.start()
        return True

    def append_verified_transition_route(self, points, levels):
        """保存实际验证过的完整路线，供任一后续阶段原路撤回。"""
        with self.lock:
            (
                self.transition_verified_points,
                self.transition_verified_levels,
            ) = merge_verified_route(
                self.transition_verified_points,
                self.transition_verified_levels,
                points,
                levels,
            )

    def transition_probe_wait_duration(self, retry=False):
        """高置信度联合确认后更快刷新下一段，其余候选保持保守等待。"""
        detection = getattr(self, "last_stair_detection", None) or {}
        if detection.get("aggressive_visual_confirmation", False):
            return self.transition_probe_aggressive_dwell
        return (
            self.transition_probe_retry_dwell
            if retry
            else self.transition_probe_dwell
        )

    def complete_transition_probe_stage(
        self,
        pose,
        points,
        levels,
        status_text=None,
        ceiling_limited=False,
    ):
        self.append_verified_transition_route(points, levels)
        now = rospy.Time.now()
        dwell = self.transition_probe_wait_duration(retry=False)
        with self.lock:
            self.transition_probe_active = True
            self.transition_probe_plan = False
            self.transition_probe_waiting = True
            self.transition_probe_wait_until = (
                now + dwell
            )
            self.transition_probe_scan_started = now
            self.transition_probe_scan_base_yaw = float(pose[3])
            self.transition_probe_hover_pose = tuple(pose)
            self.transition_probe_ceiling_limited = bool(ceiling_limited)
            self.transition_probe_stages += 1
            self.transition_probe_empty_replans = 0
            self.transition_stall_local_replans = 0
            stage = self.transition_probe_stages
            self.path_points = []
            self.path_levels = []
            self.path_speeds = []
            self.execution_progress_pose = tuple(pose)
            self.execution_progress_time = rospy.Time.now()
            self.last_mode = "flight"
        self.publish_transition_probe_hover(
            pose,
            status_text
            or (
                "staged ascent probe %d reached z %.2f; waiting for fresh upper-floor evidence"
                % (stage, pose[2])
            ),
        )

    def start_transition_probe_replan(self, pose):
        with self.lock:
            if self.planning or not self.transition_probe_waiting:
                return False
            rescue_plan = bool(self.upper_floor_rescue_pending)
            if (
                self.transition_probe_stages >= self.transition_probe_max_stages
                and not rescue_plan
            ):
                generation = self.goal_generation
                exhausted = True
            else:
                self.goal_generation += 1
                generation = self.goal_generation
                self.planning = True
                self.planning_generation = generation
                self.planning_started_at = rospy.Time.now()
                self.transition_probe_waiting = False
                self.transition_probe_wait_until = rospy.Time(0)
                self.upper_floor_rescue_pending = False
                self.path_points = []
                self.path_levels = []
                self.path_speeds = []
                self.path_index = 0
                self.execution_progress_index = 0
                self.execution_progress_pose = tuple(pose)
                self.execution_progress_time = rospy.Time.now()
                exhausted = False
        if exhausted:
            return self.start_transition_probe_return(
                generation,
                pose,
                "staged ascent reached its safety stage limit",
            )
        self.clear_published_paths()
        self.planning_pub.publish(True)
        self.publish_transition_probe_hover(
            pose, "replanning cross-floor route from the new probe viewpoint"
        )
        thread = threading.Thread(target=self.plan_goal, args=(generation,))
        thread.daemon = True
        thread.start()
        return True

    def defer_or_abort_transition_probe(self, generation, pose):
        """新证据暂时不足时再等一个点云周期；重复失败后沿完整路线撤回。"""
        retry_dwell = self.transition_probe_wait_duration(retry=True)
        with self.lock:
            if generation != self.goal_generation:
                return True
            self.transition_probe_empty_replans += 1
            empty_attempt = self.transition_probe_empty_replans
            can_wait = (
                self.transition_probe_stages < self.transition_probe_max_stages
                and empty_attempt <= self.transition_probe_no_progress_replans
            )
            if can_wait:
                now = rospy.Time.now()
                self.planning = False
                self.planning_generation = 0
                self.planning_started_at = rospy.Time(0)
                self.transition_probe_waiting = True
                self.transition_probe_wait_until = (
                    now + retry_dwell
                )
                self.transition_probe_scan_started = now
                self.transition_probe_scan_base_yaw = float(pose[3])
                self.transition_probe_hover_pose = tuple(pose)
        if can_wait:
            self.planning_pub.publish(False)
            debug = dict(getattr(self, "last_stair_detection_debug", {}) or {})
            self.publish_transition_probe_hover(
                pose,
                (
                    "upper landing still incomplete; holding for another map update "
                    "(%d/%d, reason=%s raw=%s coherent=%s turn=%s)"
                )
                % (
                    empty_attempt,
                    self.transition_probe_no_progress_replans,
                    debug.get("reason", "unknown"),
                    debug.get("raw_supported_probe_goals", 0),
                    debug.get("coherent_probe_goals", 0),
                    debug.get("turn_commitment_goals", 0),
                ),
            )
            return True
        return self.start_transition_probe_return(
            generation,
            pose,
            "no further supported ascent or upper landing became observable",
        )

    def start_transition_probe_return(self, generation, pose, reason):
        """从悬停点沿所有已验证分段反向落回原楼层。"""
        if self.defer_upper_floor_rescue(generation, pose, reason):
            return True
        with self.lock:
            if generation != self.goal_generation:
                return True
            verified_points = list(self.transition_verified_points)
            verified_levels = list(self.transition_verified_levels)
            active_detection = self.last_stair_detection or {}
            preserve_retry_candidate = (
                trusted_transition_failure_preserves_candidate(
                    self.transition_probe_stages,
                    active_detection.get("source", ""),
                )
            )
            start_floor = min(
                max(0, int(self.active_transition_start_floor)),
                len(self.ground_heights) - 1,
            )
        recovery_points, recovery_levels = build_verified_return_route(
            pose,
            verified_points,
            verified_levels,
            self.ground_heights[start_floor],
            -start_floor,
        )
        recovery_speeds, _, _ = self.time_parameterize(
            recovery_points, recovery_levels
        )
        # 连续完成两段真实支撑爬升后，即使上层尚未扫全，也不能把整座楼梯当成
        # 一次性漂浮噪点永久拉黑；返回一楼补图后仍应允许再次尝试。
        if not preserve_retry_candidate:
            self.blacklist_active_stair_detection()
        with self.lock:
            self.planning = False
            self.planning_generation = 0
            self.planning_started_at = rospy.Time(0)
            self.transition_probe_waiting = False
            self.transition_probe_plan = False
            self.transition_probe_scan_started = rospy.Time(0)
            self.transition_probe_hover_pose = None
            self.transition_probe_ceiling_limited = False
            self.path_points = recovery_points
            self.path_levels = recovery_levels
            self.path_speeds = recovery_speeds
            self.path_index = 1 if len(recovery_points) > 1 else 0
            self.transition_recovery = True
            self.transition_recovery_status = (
                "%s; returned along the fully verified ascent route" % reason
            )
            self.execution_progress_index = self.path_index
            self.execution_progress_pose = tuple(pose)
            self.execution_progress_time = rospy.Time.now()
            self.last_mode = ""
        self.planning_pub.publish(False)
        self.publish_path(recovery_points, recovery_levels)
        self.speed_profile_pub.publish(
            Float32MultiArray(data=recovery_speeds)
        )
        self.active_pub.publish(True)
        self.succeeded_pub.publish(False)
        self.status_pub.publish(
            "%s; reversing all verified probe stages" % reason
        )
        return True

    def stair_probe_is_blocked(self, pose, target, index, levels):
        if (
            not getattr(self, "internal_transition_request", False)
            or getattr(self, "transition_recovery", False)
            or getattr(self, "last_stair_detection", None) is None
            or index >= len(levels)
            or levels[index] <= 0
        ):
            return False
        vertical_remaining = target[2] - pose[2]
        if vertical_remaining <= 0.05:
            return False
        horizontal_error = math.hypot(target[0] - pose[0], target[1] - pose[1])
        if horizontal_error > 1.5 * self.flight_tolerance:
            return False
        required_clearance = (
            vertical_remaining
            + getattr(self, "stair_probe_ceiling_clearance", 0.32)
        )
        return self.ceiling_clearance() < required_clearance

    def start_stair_probe_recovery(
        self, pose, points=None, levels=None, index=None
    ):
        detection = getattr(self, "last_stair_detection", None)
        if detection is None:
            return False
        if points is not None and levels is not None and index is not None:
            start_floor = min(
                max(
                    0,
                    int(getattr(self, "active_transition_start_floor", 0)),
                ),
                len(self.ground_heights) - 1,
            )
            floor_z = self.ground_heights[start_floor]
            detection_source = detection.get("source", "")
            can_continue_probe = ceiling_block_can_continue_observed_ascent(
                getattr(self, "transition_probe_plan", False),
                getattr(self, "active_stair_corridor_trusted", False),
                getattr(self, "transition_probe_stages", 0),
                detection_source,
            )
            if (
                can_continue_probe
                and pose[2] >= floor_z + self.stair_entry_height - 1e-6
            ):
                # 上视 ToF 在楼梯下方可能先看到楼板底面。此时不能继续竖直升高，
                # 但已经到达的中段位姿仍是安全的新观察点；先悬停扫描，再尝试
                # 规划水平绕出楼板，避免把正常低净空楼梯永久加入黑名单。
                verified_points, verified_levels = (
                    build_ceiling_limited_probe_prefix(
                        pose, points, levels, index
                    )
                )
                self.complete_transition_probe_stage(
                    pose,
                    verified_points,
                    verified_levels,
                    (
                        "upward ToF rejected a premature observed corridor at z %.2f; rescanning for the real upper exit"
                        if not getattr(self, "transition_probe_plan", False)
                        else "upward ToF limited ascent at z %.2f; holding and scanning for a horizontal continuation"
                    )
                    % pose[2],
                    ceiling_limited=True,
                )
                return True
            return self.start_stalled_transition_recovery(
                pose,
                points,
                levels,
                index,
                reason="ceiling blocked the staged stair probe",
            )
        shaft = tuple(detection["shaft"])
        with self.lock:
            self.blacklist_active_stair_detection()
            start_floor = min(
                max(0, int(getattr(self, "active_transition_start_floor", 0))),
                len(self.ground_heights) - 1,
            )
            floor_z = self.ground_heights[start_floor]
            self.path_points = [
                (pose[0], pose[1], pose[2]),
                (pose[0], pose[1], floor_z),
            ]
            self.path_levels = [1, -start_floor]
            self.path_speeds = [self.vertical_speed, 0.0]
            self.path_index = 1
            self.transition_recovery = True
            self.transition_recovery_status = (
                "stair probe rejected blocked shaft at %.2f, %.2f; landed for retry"
                % shaft
            )
            self.last_mode = ""
        # 顶部 ToF 已证明候选井口上方是楼板；先沿已验证的原垂直柱体下降。
        self.publish_path(self.path_points, self.path_levels)
        self.speed_profile_pub.publish(
            Float32MultiArray(data=self.path_speeds)
        )
        self.succeeded_pub.publish(False)
        self.active_pub.publish(True)
        self.status_pub.publish(
            "ceiling detected during stair probe; descending and blacklisting candidate"
        )
        return True

    def start_local_transition_stall_rescan(
        self,
        pose,
        points,
        levels,
        index,
        reason,
    ):
        """楼梯中段执行停滞时保留当前位置，先环视并从最新体素局部续接。"""
        with self.lock:
            start_floor = min(
                max(0, int(self.active_transition_start_floor)),
                len(self.ground_heights) - 1,
            )
            floor_z = self.ground_heights[start_floor]
            detection = dict(self.last_stair_detection or {})
            retry_count = self.transition_stall_local_replans
            can_rescan = should_rescan_stalled_observed_transition(
                pose[2],
                floor_z,
                self.transition_probe_stages,
                self.active_stair_corridor_trusted,
                detection.get("source", ""),
                retry_count,
                self.transition_stall_local_replan_limit,
            )
        if not can_rescan:
            return False

        # 当前位姿是控制器在原安全路线内实际到达的位置。只把已经执行的前缀
        # 加入返航轨迹，未到达的目标点绝不能被标记为已验证。
        verified_points, verified_levels = build_ceiling_limited_probe_prefix(
            pose, points, levels, index
        )
        self.append_verified_transition_route(
            verified_points, verified_levels
        )
        now = rospy.Time.now()
        retry_dwell = self.transition_probe_wait_duration(retry=True)
        with self.lock:
            self.transition_stall_local_replans += 1
            attempt = self.transition_stall_local_replans
            self.transition_probe_active = True
            self.transition_probe_plan = False
            self.transition_probe_waiting = True
            self.transition_probe_wait_until = (
                now + retry_dwell
            )
            self.transition_probe_scan_started = now
            self.transition_probe_scan_base_yaw = float(pose[3])
            self.transition_probe_hover_pose = tuple(pose)
            self.transition_probe_empty_replans = 0
            self.path_points = []
            self.path_levels = []
            self.path_speeds = []
            self.path_index = 0
            self.execution_progress_index = 0
            self.execution_progress_pose = tuple(pose)
            self.execution_progress_time = now
            self.last_mode = "flight"
        self.clear_published_paths()
        self.planning_pub.publish(False)
        self.publish_transition_probe_hover(
            pose,
            "%s; scanning locally before return (%d/%d)"
            % (
                reason,
                attempt,
                self.transition_stall_local_replan_limit,
            ),
        )
        return True

    def start_stalled_transition_recovery(
        self,
        pose,
        points,
        levels,
        index,
        reason="stair transition stalled",
    ):
        """沿已验证轨迹反向撤回，避免在上层障碍前无限等待。"""
        if not getattr(self, "internal_transition_request", False):
            return False
        start_floor = min(
            max(0, int(getattr(self, "active_transition_start_floor", 0))),
            len(self.ground_heights) - 1,
        )
        floor_z = self.ground_heights[start_floor]
        if self.start_local_transition_stall_rescan(
            pose, points, levels, index, reason
        ):
            return True
        if self.defer_upper_floor_rescue(
            self.goal_generation,
            pose,
            reason,
        ):
            return True
        if not should_blacklist_stalled_transition_candidate(
            pose[2], floor_z
        ):
            self.mode_command_pub.publish("mapping")
            self.mode_pub.publish("transition-retry")
            self.active_pub.publish(False)
            self.transition_committed_pub.publish(False)
            self.speed_limit_pub.publish(Float32(data=0.0))
            self.succeeded_pub.publish(False)
            self.status_pub.publish(
                "stair approach stalled on ground; keeping candidate for a new viewpoint"
            )
            with self.lock:
                self.path_points = []
                self.path_levels = []
                self.path_speeds = []
                self.transition_execution_committed = False
                self.last_mode = "mapping"
            return True

        with self.lock:
            active_detection = self.last_stair_detection or {}
            preserve_retry_candidate = (
                trusted_transition_failure_preserves_candidate(
                    self.transition_probe_stages,
                    active_detection.get("source", ""),
                )
            )
        if not preserve_retry_candidate:
            self.blacklist_active_stair_detection()
        with self.lock:
            verified_points = list(self.transition_verified_points)
            verified_levels = list(self.transition_verified_levels)
        executed_points = list(verified_points)
        executed_levels = list(verified_levels)
        for point, level in zip(points[: max(1, index)], levels[: max(1, index)]):
            if executed_points and math.dist(executed_points[-1], point) < 1e-6:
                continue
            executed_points.append(tuple(point))
            executed_levels.append(level)

        recovery_points = [(pose[0], pose[1], pose[2])]
        recovery_levels = [1]
        for point, level in reversed(
            list(zip(executed_points, executed_levels))
        ):
            if math.dist(recovery_points[-1], point) > 1e-6:
                recovery_points.append(point)
                recovery_levels.append(level)
            if level <= 0:
                break
        if recovery_levels[-1] > 0:
            recovery_points.append((pose[0], pose[1], floor_z))
            recovery_levels.append(-start_floor)
        recovery_speeds, _, _ = self.time_parameterize(
            recovery_points, recovery_levels
        )
        detection = getattr(self, "last_stair_detection", None)
        shaft_text = (
            " at %.2f, %.2f" % tuple(detection["shaft"])
            if detection is not None
            else ""
        )
        with self.lock:
            self.path_points = recovery_points
            self.path_levels = recovery_levels
            self.path_speeds = recovery_speeds
            self.path_index = 1 if len(recovery_points) > 1 else 0
            self.transition_recovery = True
            self.transition_recovery_status = (
                "%s%s; returned safely%s"
                % (
                    reason,
                    shaft_text,
                    " for a fresh observed-route retry"
                    if preserve_retry_candidate
                    else " and blacklisted candidate",
                )
            )
            self.execution_progress_index = self.path_index
            self.execution_progress_pose = tuple(pose)
            self.execution_progress_time = rospy.Time.now()
            self.last_mode = ""
        self.publish_path(recovery_points, recovery_levels)
        self.speed_profile_pub.publish(
            Float32MultiArray(data=recovery_speeds)
        )
        self.succeeded_pub.publish(False)
        self.active_pub.publish(True)
        self.status_pub.publish(
            "%s; reversing the verified route for retry" % reason
        )
        return True

    def restart_navigation_after_stall(self):
        """让最新点云进入代价图后从当前位置重规划，避免普通导航永久卡点。"""
        with self.lock:
            if self.planning or self.goal is None:
                return False
            if self.navigation_stall_replans >= self.navigation_stall_replan_limit:
                generation = self.goal_generation
                exhausted = True
            else:
                self.navigation_stall_replans += 1
                attempt = self.navigation_stall_replans
                self.goal_generation += 1
                generation = self.goal_generation
                self.planning = True
                self.planning_generation = generation
                self.planning_started_at = rospy.Time.now()
                self.path_points = []
                self.path_levels = []
                self.path_speeds = []
                self.path_index = 0
                self.execution_progress_index = 0
                self.execution_progress_pose = None
                self.execution_progress_time = rospy.Time(0)
                self.last_mode = ""
                exhausted = False
        if exhausted:
            self.finish_failed(
                generation,
                "navigation failed: local obstacle recovery attempts exhausted",
            )
            return True
        self.active_pub.publish(False)
        self.speed_limit_pub.publish(Float32(data=0.0))
        self.mode_command_pub.publish("hold")
        self.mode_pub.publish("replanning")
        self.succeeded_pub.publish(False)
        self.clear_published_paths()
        self.planning_pub.publish(True)
        self.status_pub.publish(
            "navigation stalled; rebuilding route from updated 3D map (%d/%d)"
            % (attempt, self.navigation_stall_replan_limit)
        )
        thread = threading.Thread(target=self.plan_goal, args=(generation,))
        thread.daemon = True
        thread.start()
        return True

    def cancel_expired_planning(self, now):
        """终止过期规划；空中先重扫局部证据，重试耗尽后才安全撤回。"""
        with self.lock:
            if not self.planning:
                return False
            started_at = self.planning_started_at
            if not planning_deadline_exceeded(
                started_at.to_sec(),
                now.to_sec(),
                self.planning_timeout.to_sec(),
            ):
                return False
            timed_out_generation = self.goal_generation
            probe_recovery_requested = bool(
                self.internal_transition_request
                and self.transition_probe_active
            )
            probe_floor = min(
                max(0, int(self.active_transition_start_floor)),
                len(self.ground_heights) - 1,
            )

        # 空中任务必须先拿到当前位姿才能生成返航路径；TF 短暂不可用时宁可继续
        # 保持 planning_active，也不能误把地面控制权交给前沿探索器。
        pose = self.current_pose() if probe_recovery_requested else None
        if probe_recovery_requested and pose is None:
            rospy.logwarn_throttle(
                1.0,
                "Cross-floor planning timed out but map pose is unavailable; holding cancellation",
            )
            return False

        with self.lock:
            if (
                not self.planning
                or self.goal_generation != timed_out_generation
                or self.planning_generation != timed_out_generation
            ):
                return False
            self.goal_generation += 1
            recovery_generation = self.goal_generation
            self.planning = False
            self.planning_generation = 0
            self.planning_started_at = rospy.Time(0)
            self.path_points = []
            self.path_levels = []
            self.path_speeds = []
            self.path_index = 0
        rospy.logwarn(
            "Bimodal planning generation %d exceeded %.1f seconds",
            timed_out_generation,
            self.planning_timeout.to_sec(),
        )
        self.clear_published_paths()
        self.planning_pub.publish(False)
        self.active_pub.publish(False)
        self.speed_limit_pub.publish(Float32(data=0.0))
        self.succeeded_pub.publish(False)

        if (
            probe_recovery_requested
            and pose[2] > self.ground_heights[probe_floor] + 0.20
        ):
            self.status_pub.publish(
                "cross-floor planning timed out; rescanning the current verified viewpoint"
            )
            return self.defer_or_abort_transition_probe(
                recovery_generation,
                pose,
            )

        # 地面规划超时时立即把控制权交还前沿探索，避免 planning_active 永久锁住。
        self.mode_command_pub.publish("mapping")
        self.mode_pub.publish("planning-timeout")
        self.status_pub.publish(
            "planning timed out after %.1f s; ground exploration resumed"
            % self.planning_timeout.to_sec()
        )
        return True

    def finish_stair_probe_recovery(self):
        status = self.transition_recovery_status
        self.mode_command_pub.publish("mapping")
        self.mode_pub.publish("transition-retry")
        self.active_pub.publish(False)
        self.transition_committed_pub.publish(False)
        self.speed_limit_pub.publish(Float32(data=0.0))
        self.succeeded_pub.publish(False)
        self.status_pub.publish(status)
        with self.lock:
            self.path_points = []
            self.path_levels = []
            self.path_speeds = []
            self.transition_probe_active = False
            self.transition_probe_plan = False
            self.transition_probe_waiting = False
            self.transition_probe_wait_until = rospy.Time(0)
            self.transition_probe_scan_started = rospy.Time(0)
            self.transition_probe_scan_base_yaw = 0.0
            self.transition_probe_hover_pose = None
            self.transition_probe_ceiling_limited = False
            self.transition_probe_stages = 0
            self.transition_probe_empty_replans = 0
            self.transition_stall_local_replans = 0
            self.transition_verified_points = []
            self.transition_verified_levels = []
            self.transition_recovery = False
            self.transition_recovery_status = ""
            self.transition_execution_committed = False
            self.upper_floor_rescue_replans = 0
            self.upper_floor_rescue_pending = False
            self.execution_progress_pose = None
            self.execution_progress_time = rospy.Time(0)
            self.last_mode = "mapping"
        self.clear_published_paths()

    def execution_update(self, _event):
        now = rospy.Time.now()
        if self.cancel_expired_planning(now):
            return
        with self.lock:
            if self.planning:
                return
            probe_waiting = self.transition_probe_waiting
            probe_wait_until = self.transition_probe_wait_until
            probe_scan_started = self.transition_probe_scan_started
            probe_scan_base_yaw = self.transition_probe_scan_base_yaw
            probe_hover_pose = self.transition_probe_hover_pose
            probe_scan_full_turn = (
                self.transition_probe_stages
                >= self.transition_probe_turn_scan_min_stages
            )
            confirmation_scan_active = self.transition_confirmation_scan_active
            confirmation_scan_target = self.transition_confirmation_scan_target
            confirmation_scan_reached = self.transition_confirmation_scan_reached
            confirmation_approach_plan = (
                self.transition_confirmation_approach_plan
            )
            confirmation_approach_yaw = (
                self.transition_confirmation_approach_yaw
            )
            confirmation_approach_detection = (
                dict(self.transition_confirmation_approach_detection)
                if self.transition_confirmation_approach_detection is not None
                else None
            )
            if (
                not confirmation_scan_active
                and not probe_waiting
                and not self.path_points
            ):
                return
            points = list(self.path_points)
            levels = list(self.path_levels)
            speeds = list(self.path_speeds)
            index = self.path_index
            goal_yaw = self.goal_yaw
            transition_recovery = bool(
                getattr(self, "transition_recovery", False)
            )
            transition_committed = bool(
                getattr(self, "transition_execution_committed", False)
            )
        pose = self.current_pose()
        if pose is None:
            self.status_pub.publish("trajectory paused: map pose unavailable")
            return
        if (
            getattr(self, "internal_transition_request", False)
            and not getattr(self, "upper_floor_landing_committed", False)
        ):
            support_ready = self.upper_floor_support_ready(pose)
            support_count, support_required = (
                self.upper_floor_support_confirmation_progress()
            )
            if support_ready:
                # 即使返航标志已经置位，只要机器人还在楼顶且下视ToF确认平台，
                # 也必须立即取消下降并提交单向二楼落地段。
                self.commit_upper_floor_landing(pose)
                return
            if support_count > 0:
                # 第一帧平台证据出现后先保持高度，避免以0.78m/s下降时在剩余两帧
                # 到来前就离开18cm高度窗口，造成“已经碰到楼顶又被拉回一楼”。
                self.publish_transition_probe_hover(
                    pose,
                    "upper-floor support observed; holding before descent for confirmation (%d/%d)"
                    % (support_count, support_required),
                )
                return
        if confirmation_scan_active:
            if confirmation_scan_target is None:
                return
            target_yaw = confirmation_scan_target[3]
            self.publish_transition_confirmation_setpoint(pose, target_yaw)
            yaw_delta = target_yaw - pose[3]
            yaw_error = abs(math.atan2(math.sin(yaw_delta), math.cos(yaw_delta)))
            if yaw_error <= self.transition_confirmation_scan_yaw_tolerance:
                if confirmation_scan_reached == rospy.Time(0):
                    with self.lock:
                        if self.transition_confirmation_scan_active:
                            self.transition_confirmation_scan_reached = now
                    return
                if now - confirmation_scan_reached >= (
                    self.transition_confirmation_scan_dwell
                ):
                    self.start_transition_confirmation_replan(pose)
            else:
                with self.lock:
                    if self.transition_confirmation_scan_active:
                        self.transition_confirmation_scan_reached = rospy.Time(0)
            return
        if probe_waiting:
            elapsed = (
                0.0
                if probe_scan_started == rospy.Time(0)
                else (rospy.Time.now() - probe_scan_started).to_sec()
            )
            scan_yaw = transition_probe_scan_yaw(
                probe_scan_base_yaw,
                elapsed,
                self.transition_probe_scan_period,
                (
                    self.transition_probe_turn_scan_yaw_step
                    if probe_scan_full_turn
                    else self.transition_probe_scan_yaw_step
                ),
                full_turn=probe_scan_full_turn,
            )
            self.publish_transition_probe_hover(
                probe_hover_pose or pose, target_yaw=scan_yaw
            )
            if (
                probe_wait_until != rospy.Time(0)
                and rospy.Time.now() >= probe_wait_until
            ):
                self.start_transition_probe_replan(pose)
            return

        while index < len(points):
            target = points[index]
            xy_error = math.hypot(target[0] - pose[0], target[1] - pose[1])
            mode = self.waypoint_mode(index, levels)
            forward_transition = bool(
                getattr(self, "internal_transition_request", False)
                and not transition_recovery
            )
            base_tolerance = (
                self.flight_tolerance
                if levels[index] > 0 or mode == "landing"
                else self.waypoint_tolerance
            )
            tolerance = execution_waypoint_tolerance(
                base_tolerance,
                self.transition_recovery_flight_tolerance,
                levels[index] > 0,
                transition_recovery,
                forward_transition,
            )
            terminal_landing_column = bool(
                forward_transition
                and levels
                and levels[-1] <= 0
                and math.hypot(
                    target[0] - points[-1][0],
                    target[1] - points[-1][1],
                )
                <= 1e-6
            )
            tolerance = terminal_alignment_waypoint_tolerance(
                tolerance,
                self.transition_terminal_landing_xy_tolerance,
                forward_transition,
                terminal_landing_column,
            )
            reached = transition_waypoint_reached(
                xy_error,
                pose[2],
                target[2],
                tolerance,
                0.10 if levels[index] > 0 else 0.08,
                levels[index] > 0 or mode == "landing",
                forward_transition,
                transition_recovery,
                mode == "landing",
            )
            if (
                reached
                and confirmation_approach_plan
                and index == len(points) - 1
            ):
                yaw_delta = confirmation_approach_yaw - pose[3]
                reached = abs(
                    math.atan2(math.sin(yaw_delta), math.cos(yaw_delta))
                ) <= self.transition_confirmation_scan_yaw_tolerance
            if not reached:
                break
            index += 1

        now = rospy.Time.now()
        with self.lock:
            progress_index = getattr(self, "execution_progress_index", index)
            progress_pose = getattr(self, "execution_progress_pose", None)
            progress_time = getattr(self, "execution_progress_time", rospy.Time(0))
        moved = (
            progress_pose is None
            or math.dist(pose[:3], progress_pose[:3])
            >= self.transition_progress_distance
            or abs(pose[3] - progress_pose[3]) >= self.transition_progress_yaw
        )
        if index != progress_index or moved or progress_time == rospy.Time(0):
            with self.lock:
                self.execution_progress_index = index
                self.execution_progress_pose = tuple(pose)
                self.execution_progress_time = now
        elif (
            getattr(self, "internal_transition_request", False)
            and not getattr(self, "transition_recovery", False)
            and now - progress_time >= self.transition_stall_timeout
        ):
            self.start_stalled_transition_recovery(
                pose, points, levels, index
            )
            return
        elif (
            not getattr(self, "internal_transition_request", False)
            and now - progress_time >= self.navigation_stall_timeout
        ):
            self.restart_navigation_after_stall()
            return

        if index < len(points) and self.stair_probe_is_blocked(
            pose, points[index], index, levels
        ):
            self.start_stair_probe_recovery(
                pose, points, levels, index
            )
            return

        if index >= len(points):
            final = points[-1]
            distance = math.hypot(final[0] - pose[0], final[1] - pose[1])
            final_mode = self.waypoint_mode(len(points) - 1, levels)
            final_reached = transition_waypoint_reached(
                distance,
                pose[2],
                final[2],
                terminal_alignment_waypoint_tolerance(
                    self.goal_tolerance,
                    self.transition_terminal_landing_xy_tolerance,
                    bool(
                        getattr(self, "internal_transition_request", False)
                        and not transition_recovery
                    ),
                    final_mode == "landing",
                ),
                0.10,
                levels[-1] > 0 or final_mode == "landing",
                bool(
                    getattr(self, "internal_transition_request", False)
                    and not transition_recovery
                ),
                transition_recovery,
                final_mode == "landing",
            )
            if final_reached:
                if getattr(self, "transition_recovery", False):
                    self.finish_stair_probe_recovery()
                    return
                if getattr(self, "transition_probe_plan", False):
                    self.complete_transition_probe_stage(
                        pose, points, levels
                    )
                    return
                if confirmation_approach_plan:
                    with self.lock:
                        self.transition_confirmation_approach_plan = False
                        self.transition_confirmation_approach_detection = None
                    if self.start_transition_confirmation_scan(
                        self.goal_generation,
                        pose,
                        confirmation_approach_detection or {},
                    ):
                        return
                    self.finish_failed(
                        self.goal_generation,
                        "planning failed: stair confirmation scan exhausted",
                    )
                    return
                if transition_landing_requires_support_confirmation(
                    getattr(self, "internal_transition_request", False),
                    final_mode,
                    getattr(self, "upper_floor_landing_committed", False),
                ):
                    # 到达目标高度不等于落在二楼。折返楼梯上方同样可能存在
                    # z≈3m 的自由空间；若下视 ToF 没看到近距离平台，继续保持
                    # 跨层事务并寻找水平出口，绝不能提前发布 navigation_succeeded。
                    self.start_transition_probe_return(
                        self.goal_generation,
                        pose,
                        "target-floor height reached without confirmed down-facing support",
                    )
                    return
                self.mode_command_pub.publish("mapping")
                self.mode_pub.publish("ground-arrived")
                self.status_pub.publish("navigation succeeded: landed at goal")
                self.active_pub.publish(False)
                self.transition_committed_pub.publish(False)
                self.speed_limit_pub.publish(Float32(data=0.0))
                self.succeeded_pub.publish(True)
                with self.lock:
                    self.path_points = []
                    self.path_levels = []
                    self.path_speeds = []
                    self.transition_execution_committed = False
                    self.last_mode = "mapping"
                    self.rejected_stair_shafts = []
                    self.transition_probe_active = False
                    self.transition_probe_plan = False
                    self.transition_probe_waiting = False
                    self.transition_probe_wait_until = rospy.Time(0)
                    self.transition_probe_scan_started = rospy.Time(0)
                    self.transition_probe_scan_base_yaw = 0.0
                    self.transition_probe_hover_pose = None
                    self.transition_probe_ceiling_limited = False
                    self.transition_probe_stages = 0
                    self.transition_probe_empty_replans = 0
                    self.transition_stall_local_replans = 0
                    self.transition_verified_points = []
                    self.transition_verified_levels = []
                    self.upper_floor_commit_count = 0
                    self.upper_floor_commit_last_down_generation = -1
                    self.upper_floor_landing_committed = False
                    self.upper_floor_rescue_replans = 0
                    self.upper_floor_rescue_pending = False
                    self.transition_confirmation_scan_active = False
                    self.transition_confirmation_scan_target = None
                    self.transition_confirmation_scan_reached = rospy.Time(0)
                    self.transition_confirmation_scan_steps = 0
                    self.transition_confirmation_scan_base_yaw = 0.0
                    self.transition_confirmation_approach_plan = False
                    self.transition_confirmation_approach_yaw = 0.0
                    self.transition_confirmation_approach_detection = None
                    self.execution_progress_pose = None
                    self.execution_progress_time = rospy.Time(0)
                    self.navigation_stall_replans = 0
                self.clear_published_paths()
                return
            index = len(points) - 1

        with self.lock:
            self.path_index = index
        target = points[index]
        speed_limit = speeds[index] if index < len(speeds) else (
            self.flight_speed if levels[index] > 0 else self.ground_speed
        )
        self.speed_limit_pub.publish(Float32(data=max(0.08, speed_limit)))
        mode = self.waypoint_mode(index, levels)
        setpoint = PoseStamped()
        setpoint.header.stamp = rospy.Time.now()
        setpoint.header.frame_id = "map"
        setpoint.pose.position.x = target[0]
        setpoint.pose.position.y = target[1]
        command_z = committed_transition_setpoint_height(
            target[2],
            pose[2],
            transition_committed,
            transition_recovery,
            mode == "landing",
            self.transition_forward_max_execution_descent,
        )
        setpoint.pose.position.z = command_z
        if index + 1 < len(points):
            following = points[index + 1]
            yaw = math.atan2(following[1] - target[1], following[0] - target[0])
        else:
            yaw = (
                confirmation_approach_yaw
                if confirmation_approach_plan
                else goal_yaw
            )
        setpoint.pose.orientation = quaternion_from_yaw(yaw)
        self.setpoint_pub.publish(setpoint)
        if mode != self.last_mode:
            self.last_mode = mode
            self.mode_command_pub.publish(mode)
            self.mode_pub.publish(mode)
        self.status_pub.publish(
            "%s waypoint %d/%d, xy %.2f z %.2f"
            % (
                mode,
                index,
                len(points) - 1,
                math.hypot(target[0] - pose[0], target[1] - pose[1]),
                command_z,
            )
        )


if __name__ == "__main__":
    rospy.init_node("cross_floor_route_planner")
    BimodalOctomapPlanner()
    rospy.spin()
