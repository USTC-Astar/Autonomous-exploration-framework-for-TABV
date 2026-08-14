"""基于已观测自由体素的轻量三维走廊搜索。

该模块刻意不依赖 ROS、PCL 或神经网络，便于在 ARM A76 上按需运行，也便于使用
纯 Python 单元测试验证。调用方负责提供已经转换到同一坐标系的自由点和占据点。
"""

import heapq
import math


AXIS_NEIGHBORS = (
    (-1, 0, 0),
    (1, 0, 0),
    (0, -1, 0),
    (0, 1, 0),
    (0, 0, -1),
    (0, 0, 1),
)


def _periodic_abort(abort_check, counter, interval=256):
    """在长循环中低成本响应调用方取消，避免 A76 被过期规划持续占用。"""
    if abort_check is not None and counter % interval == 0:
        abort_check()


def _height_level(height, resolution):
    """把高度稳定量化到离散层，避免 Python 银行家舍入受浮点尾差影响。"""
    resolution = max(1e-9, float(resolution))
    return int(math.floor(float(height) / resolution + 0.5 + 1e-9))


def voxel_key(point, origin, resolution):
    """把世界坐标压缩成稀疏体素键。"""
    return tuple(
        int(math.floor((point[axis] - origin[axis]) / resolution))
        for axis in range(3)
    )


def voxel_center(key, origin, resolution):
    return tuple(
        origin[axis] + (key[axis] + 0.5) * resolution
        for axis in range(3)
    )


def build_observed_free_voxels(
    free_points,
    occupied_points,
    origin,
    resolution,
    minimum_z,
    maximum_z,
    horizontal_inflation_cells=1,
    vertical_inflation_cells=0,
    minimum_free_points=1,
    abort_check=None,
):
    """建立只包含真实自由观测的稀疏图，并对障碍做机器人尺度膨胀。

    未观测空间不会进入图中。这样搜索得到的路线不会因为“地图里没有障碍点”就盲目
    穿墙；楼梯台阶附近若确实被激光射线穿过，则仍能保留足够的飞行净空。
    """
    free_counts = {}
    for point_index, point in enumerate(free_points):
        _periodic_abort(abort_check, point_index)
        if point[2] < minimum_z or point[2] > maximum_z:
            continue
        key = voxel_key(point, origin, resolution)
        free_counts[key] = free_counts.get(key, 0) + 1

    occupied = set()
    for point_index, point in enumerate(occupied_points):
        _periodic_abort(abort_check, point_index)
        if minimum_z <= point[2] <= maximum_z:
            occupied.add(voxel_key(point, origin, resolution))
    blocked = set()
    horizontal_inflation_cells = max(0, int(horizontal_inflation_cells))
    vertical_inflation_cells = max(0, int(vertical_inflation_cells))
    for occupied_index, (key_x, key_y, key_z) in enumerate(occupied):
        _periodic_abort(abort_check, occupied_index)
        for offset_z in range(
            -vertical_inflation_cells, vertical_inflation_cells + 1
        ):
            for offset_y in range(
                -horizontal_inflation_cells, horizontal_inflation_cells + 1
            ):
                for offset_x in range(
                    -horizontal_inflation_cells,
                    horizontal_inflation_cells + 1,
                ):
                    if (
                        offset_x * offset_x + offset_y * offset_y
                        > horizontal_inflation_cells * horizontal_inflation_cells
                    ):
                        continue
                    blocked.add(
                        (
                            key_x + offset_x,
                            key_y + offset_y,
                            key_z + offset_z,
                        )
                    )

    traversable = set()
    minimum_count = max(1, int(minimum_free_points))
    for key_index, (key, count) in enumerate(free_counts.items()):
        _periodic_abort(abort_check, key_index)
        if count >= minimum_count and key not in blocked:
            traversable.add(key)
    return traversable


def nearest_observed_voxel(
    point,
    traversable,
    origin,
    resolution,
    horizontal_radius_cells=1,
    vertical_radius_cells=1,
):
    """寻找目标点附近最近的已观测自由体素，不跨越过大的未知间隙。"""
    target = voxel_key(point, origin, resolution)
    candidates = []
    for offset_z in range(-vertical_radius_cells, vertical_radius_cells + 1):
        for offset_y in range(
            -horizontal_radius_cells, horizontal_radius_cells + 1
        ):
            for offset_x in range(
                -horizontal_radius_cells, horizontal_radius_cells + 1
            ):
                key = (
                    target[0] + offset_x,
                    target[1] + offset_y,
                    target[2] + offset_z,
                )
                if key not in traversable:
                    continue
                distance_squared = (
                    offset_x * offset_x
                    + offset_y * offset_y
                    + offset_z * offset_z
                )
                candidates.append((distance_squared, abs(offset_z), key))
    return min(candidates)[2] if candidates else None


def search_observed_corridor(
    traversable,
    source_costs,
    goals,
    resolution,
    max_expansions=60000,
    vertical_cost_scale=1.08,
    abort_check=None,
):
    """在稀疏自由体素中执行多源 Dijkstra，返回路线及被选中的端点。

    多源初始代价可带入地面接近距离，因此当存在多个楼梯或开口时，会优先选择从
    小车当前位置容易到达的入口，而不是依赖任何固定楼梯坐标。
    """
    goals = set(goals)
    queue = []
    costs = {}
    parents = {}
    for key, initial_cost in source_costs.items():
        if key not in traversable:
            continue
        cost = max(0.0, float(initial_cost))
        if cost + 1e-9 >= costs.get(key, float("inf")):
            continue
        costs[key] = cost
        parents[key] = None
        heapq.heappush(queue, (cost, key))

    expansions = 0
    selected_goal = None
    while queue and expansions < max(1, int(max_expansions)):
        _periodic_abort(abort_check, expansions)
        current_cost, current = heapq.heappop(queue)
        if current_cost > costs.get(current, float("inf")) + 1e-9:
            continue
        if current in goals:
            selected_goal = current
            break
        expansions += 1
        for offset_x, offset_y, offset_z in AXIS_NEIGHBORS:
            following = (
                current[0] + offset_x,
                current[1] + offset_y,
                current[2] + offset_z,
            )
            if following not in traversable:
                continue
            edge_cost = resolution * (
                vertical_cost_scale if offset_z else 1.0
            )
            following_cost = current_cost + edge_cost
            if following_cost + 1e-9 >= costs.get(
                following, float("inf")
            ):
                continue
            costs[following] = following_cost
            parents[following] = current
            heapq.heappush(queue, (following_cost, following))

    if selected_goal is None:
        return [], None, None, float("inf"), expansions

    path = []
    cursor = selected_goal
    while cursor is not None:
        path.append(cursor)
        cursor = parents[cursor]
    path.reverse()
    return path, path[0], selected_goal, costs[selected_goal], expansions


def stairlike_corridor_profile(
    path,
    resolution,
    minimum_horizontal_travel=1.20,
    minimum_horizontal_extent=0.80,
    minimum_horizontal_levels=4,
    minimum_horizontal_height_fraction=0.45,
    maximum_vertical_run=0.90,
):
    """验证跨层自由体素路径是否具有楼梯式的“边走边升高”结构。

    普通墙角或楼板破洞很容易形成一根连续自由竖柱。它在碰撞检测上可能是安全的，
    但不能证明附近存在楼梯。真实楼梯路径会在多个高度层发生水平移动，并且累计
    水平距离和空间展开都明显大于单根竖柱。这里仅检查路径几何，不使用场景坐标。
    """
    if len(path) < 2:
        return {"accepted": False, "reason": "path_too_short"}
    resolution = max(1e-6, float(resolution))
    minimum_z = min(key[2] for key in path)
    maximum_z = max(key[2] for key in path)
    height_span = (maximum_z - minimum_z) * resolution
    if height_span <= resolution + 1e-9:
        return {"accepted": False, "reason": "insufficient_height_span"}

    horizontal_travel = 0.0
    vertical_run = 0.0
    longest_vertical_run = 0.0
    horizontal_levels = set()
    horizontal_level_values = []
    x_values = []
    y_values = []
    for key in path:
        x_values.append(key[0] * resolution)
        y_values.append(key[1] * resolution)
    for previous, current in zip(path, path[1:]):
        dx = current[0] - previous[0]
        dy = current[1] - previous[1]
        dz = current[2] - previous[2]
        horizontal = math.hypot(dx, dy) * resolution
        if horizontal > 1e-9:
            horizontal_travel += horizontal
            vertical_run = 0.0
            # 使用边中点高度，避免水平边恰好跨越量化边界时被重复计算。
            level = 0.5 * (previous[2] + current[2])
            horizontal_levels.add(int(round(level)))
            horizontal_level_values.append(level)
        elif dz:
            vertical_run += abs(dz) * resolution
            longest_vertical_run = max(longest_vertical_run, vertical_run)

    horizontal_extent = math.hypot(
        max(x_values) - min(x_values), max(y_values) - min(y_values)
    )
    horizontal_height_span = (
        (max(horizontal_level_values) - min(horizontal_level_values))
        * resolution
        if horizontal_level_values
        else 0.0
    )
    metrics = {
        "horizontal_travel": horizontal_travel,
        "horizontal_extent": horizontal_extent,
        "horizontal_levels": len(horizontal_levels),
        "height_span": height_span,
        "horizontal_height_span": horizontal_height_span,
        "longest_vertical_run": longest_vertical_run,
    }
    checks = (
        (horizontal_travel >= float(minimum_horizontal_travel), "too_vertical"),
        (
            horizontal_extent >= float(minimum_horizontal_extent),
            "insufficient_horizontal_extent",
        ),
        (
            len(horizontal_levels) >= max(2, int(minimum_horizontal_levels)),
            "too_few_horizontal_levels",
        ),
        (
            horizontal_height_span
            >= height_span * float(minimum_horizontal_height_fraction),
            "horizontal_motion_not_distributed_over_ascent",
        ),
        (
            longest_vertical_run <= float(maximum_vertical_run) + 1e-9,
            "vertical_run_too_long",
        ),
    )
    for accepted, reason in checks:
        if not accepted:
            metrics["accepted"] = False
            metrics["reason"] = reason
            return metrics
    metrics["accepted"] = True
    metrics["reason"] = "accepted"
    return metrics


def supported_probe_goals(
    traversable,
    occupied_points,
    origin,
    resolution,
    lower_floor_z,
    current_z,
    minimum_surface_rise=0.16,
    minimum_support_drop=0.32,
    maximum_support_drop=0.90,
    support_radius=0.18,
    minimum_vertical_gain=0.28,
    maximum_vertical_gain=0.95,
    abort_check=None,
):
    """寻找可用于分段上升探测的自由体素及其下方支撑高度。

    普通房间中，离地飞行体素的下方同样存在一楼地面。这里额外要求支撑面已经
    高出一楼，因此桌面、台阶或坡面才可能成为候选；调用方再通过连通路径、逐段
    增高和失败黑名单过滤孤立家具。这个判据只使用实时占据/自由体素，不读取楼梯
    坐标或 Gazebo 模型名称。
    """
    if not traversable or not occupied_points:
        return {}
    resolution = max(float(resolution), 1e-6)
    support_radius = max(0.0, float(support_radius))
    minimum_support_drop = max(0.0, float(minimum_support_drop))
    maximum_support_drop = max(
        minimum_support_drop, float(maximum_support_drop)
    )
    minimum_goal_z = current_z + max(0.0, float(minimum_vertical_gain))
    maximum_goal_z = current_z + max(
        float(minimum_vertical_gain), float(maximum_vertical_gain)
    )
    minimum_support_z = lower_floor_z + max(
        0.0, float(minimum_surface_rise)
    )
    # 用与自由图相同的 XY 体素建立稀疏索引。每个候选只检查附近少量列，复杂度
    # 近似 O(N)，在 A76 上无需常驻点云库或视觉神经网络。
    occupied_columns = {}
    for point_index, point in enumerate(occupied_points):
        _periodic_abort(abort_check, point_index)
        if point[2] + 1e-9 < minimum_support_z:
            continue
        key = voxel_key(point, origin, resolution)
        occupied_columns.setdefault((key[0], key[1]), []).append(point)

    radius_cells = int(math.ceil(support_radius / resolution))
    radius_squared = support_radius * support_radius
    goals = {}
    for key_index, key in enumerate(traversable):
        _periodic_abort(abort_check, key_index)
        center = voxel_center(key, origin, resolution)
        if center[2] + 1e-9 < minimum_goal_z:
            continue
        if center[2] > maximum_goal_z + 1e-9:
            continue
        best_support_z = None
        for offset_y in range(-radius_cells, radius_cells + 1):
            for offset_x in range(-radius_cells, radius_cells + 1):
                for point in occupied_columns.get(
                    (key[0] + offset_x, key[1] + offset_y), ()
                ):
                    if (
                        (point[0] - center[0]) ** 2
                        + (point[1] - center[1]) ** 2
                        > radius_squared + 1e-9
                    ):
                        continue
                    drop = center[2] - point[2]
                    if not (
                        minimum_support_drop - 1e-9
                        <= drop
                        <= maximum_support_drop + 1e-9
                    ):
                        continue
                    if best_support_z is None or point[2] > best_support_z:
                        best_support_z = point[2]
        if best_support_z is not None:
            goals[key] = best_support_z
    return goals


def terminal_ascent_probe_scores(
    goals,
    origin,
    resolution,
    current_position,
    previous_support_z,
    upper_floor_z,
    maximum_horizontal_distance=1.35,
    minimum_support_gain=0.08,
    neighborhood_radius=0.60,
    minimum_neighbor_columns=4,
    minimum_xy_extent=0.36,
    maximum_support_span=0.55,
    goal_below_floor_tolerance=0.30,
    goal_above_floor_tolerance=0.12,
    abort_check=None,
):
    """为已经接近上层的分段爬升选择局部末段观察点。

    楼梯顶部只剩两三阶时，局部支撑高度不可能继续满足完整楼梯剖面的高度跨度。
    但此时也不能在整张地图中随意选择桌面或远处楼板。本函数只保留当前悬停点
    附近、比上一段支撑更高、目标高度接近上层，并且在局部形成多列连续支撑的
    自由体素。调用方还必须已经完成多段真实爬升，并继续用已观测自由图验证路径。
    """
    if not goals or previous_support_z is None:
        return {}
    try:
        previous_support_z = float(previous_support_z)
    except (TypeError, ValueError):
        return {}
    if not math.isfinite(previous_support_z):
        return {}

    resolution = max(1e-6, float(resolution))
    current_x = float(current_position[0])
    current_y = float(current_position[1])
    current_z = float(current_position[2])
    upper_floor_z = float(upper_floor_z)
    maximum_horizontal_distance = max(
        resolution, float(maximum_horizontal_distance)
    )
    minimum_support_gain = max(0.0, float(minimum_support_gain))
    neighborhood_radius = max(resolution, float(neighborhood_radius))
    minimum_neighbor_columns = max(2, int(minimum_neighbor_columns))
    minimum_xy_extent = max(resolution, float(minimum_xy_extent))
    maximum_support_span = max(0.05, float(maximum_support_span))
    minimum_goal_z = upper_floor_z - max(
        0.0, float(goal_below_floor_tolerance)
    )
    maximum_goal_z = upper_floor_z + max(
        0.0, float(goal_above_floor_tolerance)
    )
    minimum_support_z = previous_support_z + minimum_support_gain

    candidates = []
    for goal_index, (key, support_z) in enumerate(goals.items()):
        _periodic_abort(abort_check, goal_index)
        center = voxel_center(key, origin, resolution)
        horizontal_distance = math.hypot(
            center[0] - current_x, center[1] - current_y
        )
        if horizontal_distance > maximum_horizontal_distance + 1e-9:
            continue
        if center[2] <= current_z + 1e-9:
            continue
        if not (
            minimum_goal_z - 1e-9
            <= center[2]
            <= maximum_goal_z + 1e-9
        ):
            continue
        support_z = float(support_z)
        if support_z + 1e-9 < minimum_support_z:
            continue
        candidates.append((key, center, support_z, horizontal_distance))

    scores = {}
    for candidate_index, (key, center, support_z, distance) in enumerate(
        candidates
    ):
        _periodic_abort(abort_check, candidate_index)
        neighbors = [
            candidate
            for candidate in candidates
            if math.hypot(
                candidate[1][0] - center[0],
                candidate[1][1] - center[1],
            )
            <= neighborhood_radius + 1e-9
            and abs(candidate[2] - support_z)
            <= maximum_support_span + 1e-9
        ]
        if len(neighbors) < minimum_neighbor_columns:
            continue
        neighbor_x = [candidate[1][0] for candidate in neighbors]
        neighbor_y = [candidate[1][1] for candidate in neighbors]
        xy_extent = max(
            max(neighbor_x) - min(neighbor_x),
            max(neighbor_y) - min(neighbor_y),
        )
        if xy_extent + 1e-9 < minimum_xy_extent:
            continue

        vertical_window = max(
            resolution, maximum_goal_z - minimum_goal_z
        )
        height_score = min(
            1.0, max(0.0, (center[2] - minimum_goal_z) / vertical_window)
        )
        support_score = min(
            1.0,
            max(
                0.0,
                (support_z - previous_support_z)
                / max(0.30, maximum_support_span),
            ),
        )
        neighborhood_score = min(
            1.0, len(neighbors) / float(2 * minimum_neighbor_columns)
        )
        extent_score = min(1.0, xy_extent / max(0.60, minimum_xy_extent))
        distance_score = max(
            0.0, 1.0 - distance / maximum_horizontal_distance
        )
        scores[key] = min(
            1.0,
            0.32 * height_score
            + 0.22 * support_score
            + 0.18 * neighborhood_score
            + 0.12 * extent_score
            + 0.16 * distance_score,
        )
    return scores


def verified_ascent_continuation_scores(
    goals,
    origin,
    resolution,
    current_position,
    previous_support_z,
    upper_floor_z,
    maximum_horizontal_distance=1.35,
    minimum_support_gain=0.08,
    minimum_support_above_current=0.04,
    neighborhood_radius=0.60,
    minimum_neighbor_columns=4,
    minimum_xy_extent=0.36,
    maximum_support_span=0.55,
    minimum_support_levels=3,
    minimum_local_support_span=0.18,
    support_level_resolution=0.10,
    goal_above_floor_tolerance=0.12,
    abort_check=None,
):
    """在多段真实爬升后，识别楼梯转角处的局部连续上升支撑。

    U 形或折返楼梯在中间平台会改变方向。此时机器人前方只剩第二跑楼梯的一小段，
    无法再次满足完整长直剖面，但直接放宽首段楼梯门槛又会把桌柜当成楼梯。因此本
    回退只允许在调用方已经完成多段已验证爬升后使用，并同时要求：候选靠近当前
    悬停点、支撑高于上一段和机器人当前高度、局部存在多个高度层且形成连续面簇。
    路径是否可达仍由调用方使用已观测自由体素图单独验证。
    """
    if not goals or previous_support_z is None:
        return {}
    try:
        previous_support_z = float(previous_support_z)
    except (TypeError, ValueError):
        return {}
    if not math.isfinite(previous_support_z):
        return {}

    resolution = max(1e-6, float(resolution))
    current_x = float(current_position[0])
    current_y = float(current_position[1])
    current_z = float(current_position[2])
    upper_floor_z = float(upper_floor_z)
    maximum_horizontal_distance = max(
        resolution, float(maximum_horizontal_distance)
    )
    minimum_support_gain = max(0.0, float(minimum_support_gain))
    minimum_support_above_current = max(
        0.0, float(minimum_support_above_current)
    )
    neighborhood_radius = max(resolution, float(neighborhood_radius))
    minimum_neighbor_columns = max(2, int(minimum_neighbor_columns))
    minimum_xy_extent = max(resolution, float(minimum_xy_extent))
    maximum_support_span = max(0.05, float(maximum_support_span))
    minimum_support_levels = max(2, int(minimum_support_levels))
    minimum_local_support_span = max(
        0.05, float(minimum_local_support_span)
    )
    support_level_resolution = max(0.05, float(support_level_resolution))
    maximum_goal_z = upper_floor_z + max(
        0.0, float(goal_above_floor_tolerance)
    )
    minimum_support_z = max(
        previous_support_z + minimum_support_gain,
        current_z + minimum_support_above_current,
    )

    candidates = []
    for goal_index, (key, support_z) in enumerate(goals.items()):
        _periodic_abort(abort_check, goal_index)
        center = voxel_center(key, origin, resolution)
        if center[2] <= current_z + 1e-9:
            continue
        if center[2] > maximum_goal_z + 1e-9:
            continue
        distance = math.hypot(center[0] - current_x, center[1] - current_y)
        if distance > maximum_horizontal_distance + 1e-9:
            continue
        support_z = float(support_z)
        if support_z + 1e-9 < minimum_support_z:
            continue
        candidates.append((key, center, support_z, distance))

    scores = {}
    for candidate_index, (key, center, support_z, distance) in enumerate(
        candidates
    ):
        _periodic_abort(abort_check, candidate_index)
        neighbors = [
            candidate
            for candidate in candidates
            if math.hypot(
                candidate[1][0] - center[0],
                candidate[1][1] - center[1],
            )
            <= neighborhood_radius + 1e-9
            and abs(candidate[2] - support_z)
            <= maximum_support_span + 1e-9
        ]
        if len(neighbors) < minimum_neighbor_columns:
            continue
        neighbor_x = [candidate[1][0] for candidate in neighbors]
        neighbor_y = [candidate[1][1] for candidate in neighbors]
        xy_extent = max(
            max(neighbor_x) - min(neighbor_x),
            max(neighbor_y) - min(neighbor_y),
        )
        if xy_extent + 1e-9 < minimum_xy_extent:
            continue

        support_values = [candidate[2] for candidate in neighbors]
        local_support_span = max(support_values) - min(support_values)
        if local_support_span + 1e-9 < minimum_local_support_span:
            continue
        support_levels = {
            _height_level(value, support_level_resolution)
            for value in support_values
        }
        if len(support_levels) < minimum_support_levels:
            continue

        support_gain_score = min(
            1.0,
            max(
                0.0,
                (support_z - previous_support_z)
                / max(0.45, maximum_support_span),
            ),
        )
        current_clearance_score = min(
            1.0,
            max(
                0.0,
                (support_z - current_z)
                / max(0.30, maximum_support_span),
            ),
        )
        neighborhood_score = min(
            1.0, len(neighbors) / float(2 * minimum_neighbor_columns)
        )
        extent_score = min(1.0, xy_extent / max(0.60, minimum_xy_extent))
        level_score = min(
            1.0, len(support_levels) / float(minimum_support_levels + 1)
        )
        span_score = min(
            1.0,
            local_support_span / max(0.35, minimum_local_support_span),
        )
        distance_score = max(
            0.0, 1.0 - distance / maximum_horizontal_distance
        )
        scores[key] = min(
            1.0,
            0.24 * support_gain_score
            + 0.14 * current_clearance_score
            + 0.16 * neighborhood_score
            + 0.10 * extent_score
            + 0.14 * level_score
            + 0.12 * span_score
            + 0.10 * distance_score,
        )
    return scores


def stairlike_height_level_distribution(
    height_values,
    height_resolution=0.10,
    minimum_well_supported_levels=4,
    minimum_samples_per_height_level=2,
    maximum_height_level_fraction=0.55,
    minimum_normalized_entropy=0.68,
):
    """检查高度层是否像多级楼梯，而不是少数大平台拼出的假坡。

    真实楼梯会在多个踏步高度留下较均衡的观测。桌面、柜顶或墙边噪声通常由
    一两个高度占据大多数点，即使整体仍能拟合出斜面，也不应触发起飞。
    """
    if not height_values:
        return {"accepted": False, "reason": "no_height_samples"}
    height_resolution = max(0.02, float(height_resolution))
    level_counts = {}
    for height in height_values:
        level = _height_level(height, height_resolution)
        level_counts[level] = level_counts.get(level, 0) + 1
    total = float(sum(level_counts.values()))
    well_supported_levels = sum(
        count >= max(1, int(minimum_samples_per_height_level))
        for count in level_counts.values()
    )
    dominant_fraction = max(level_counts.values()) / total
    if len(level_counts) <= 1:
        normalized_entropy = 0.0
    else:
        entropy = -sum(
            (count / total) * math.log(count / total)
            for count in level_counts.values()
        )
        normalized_entropy = entropy / math.log(float(len(level_counts)))
    metrics = {
        "levels": len(level_counts),
        "well_supported_levels": well_supported_levels,
        "dominant_fraction": dominant_fraction,
        "normalized_entropy": normalized_entropy,
    }
    checks = (
        (
            well_supported_levels
            >= max(2, int(minimum_well_supported_levels)),
            "too_few_well_supported_levels",
        ),
        (
            dominant_fraction
            <= min(1.0, max(0.0, float(maximum_height_level_fraction)))
            + 1e-9,
            "single_height_level_dominates",
        ),
        (
            normalized_entropy + 1e-9
            >= min(1.0, max(0.0, float(minimum_normalized_entropy))),
            "height_levels_are_unbalanced",
        ),
    )
    for accepted, reason in checks:
        if not accepted:
            metrics["accepted"] = False
            metrics["reason"] = reason
            return metrics
    metrics["accepted"] = True
    metrics["reason"] = "accepted"
    return metrics


def coherent_ascent_profile_scores(
    goals,
    origin,
    resolution,
    neighborhood_radius=1.20,
    minimum_cells=12,
    minimum_levels=5,
    height_resolution=0.10,
    minimum_height_span=0.40,
    minimum_slope=0.12,
    maximum_slope=1.00,
    maximum_residual=0.10,
    minimum_transverse_stddev=0.22,
    abort_check=None,
    minimum_longitudinal_extent=0.80,
    minimum_longitudinal_bins=5,
    minimum_samples_per_longitudinal_bin=2,
    maximum_height_reversal=0.07,
    minimum_well_supported_levels=4,
    minimum_samples_per_height_level=2,
    maximum_height_level_fraction=0.55,
    minimum_height_level_entropy=0.68,
):
    """保留属于连续斜升剖面的支撑候选，压制桌面、柜顶和墙边伪目标。

    对每个候选的局部支撑高度拟合 ``z = ax + by + c``。真实楼梯/坡道会同时
    具有多个离散高度、合理坡度、较小残差和足够横向宽度；单一平面家具坡度
    近零，墙边的窄竖线则缺少横向展开。平面拟合之后还会沿上坡方向分箱，要求
    支撑高度连续且近似单调上升，避免破碎家具和漂浮噪点恰好拟合出一个斜面。
    返回值是 0~1 的几何一致性分数。
    """
    if not goals:
        return {}
    resolution = max(1e-6, float(resolution))
    neighborhood_radius = max(resolution, float(neighborhood_radius))
    radius_cells = int(math.ceil(neighborhood_radius / resolution))
    radius_squared = neighborhood_radius * neighborhood_radius
    height_resolution = max(0.02, float(height_resolution))
    minimum_longitudinal_extent = max(
        resolution, float(minimum_longitudinal_extent)
    )
    minimum_longitudinal_bins = max(2, int(minimum_longitudinal_bins))
    minimum_samples_per_longitudinal_bin = max(
        1, int(minimum_samples_per_longitudinal_bin)
    )
    maximum_height_reversal = max(0.0, float(maximum_height_reversal))

    # 同一 XY 列可能有多个不同悬停高度，只保留最高支撑面参与坡面拟合，避免
    # 自由体素的垂直密度被误当成多级台阶。
    support_by_xy = {}
    for goal_index, (key, support_z) in enumerate(goals.items()):
        _periodic_abort(abort_check, goal_index)
        xy_key = key[0], key[1]
        support_by_xy[xy_key] = max(
            float(support_z), support_by_xy.get(xy_key, -float("inf"))
        )

    scores = {}
    for goal_index, key in enumerate(goals):
        _periodic_abort(abort_check, goal_index)
        center = voxel_center(key, origin, resolution)
        samples = []
        for offset_y in range(-radius_cells, radius_cells + 1):
            for offset_x in range(-radius_cells, radius_cells + 1):
                xy_key = key[0] + offset_x, key[1] + offset_y
                support_z = support_by_xy.get(xy_key)
                if support_z is None:
                    continue
                sample_x = origin[0] + (xy_key[0] + 0.5) * resolution
                sample_y = origin[1] + (xy_key[1] + 0.5) * resolution
                if (
                    (sample_x - center[0]) ** 2
                    + (sample_y - center[1]) ** 2
                    > radius_squared + 1e-9
                ):
                    continue
                samples.append((sample_x, sample_y, support_z))
        if len(samples) < max(3, int(minimum_cells)):
            continue
        levels = {
            _height_level(sample[2], height_resolution) for sample in samples
        }
        height_values = [sample[2] for sample in samples]
        height_span = max(height_values) - min(height_values)
        if len(levels) < max(2, int(minimum_levels)):
            continue
        if height_span + 1e-9 < float(minimum_height_span):
            continue
        level_distribution = stairlike_height_level_distribution(
            height_values,
            height_resolution,
            minimum_well_supported_levels,
            minimum_samples_per_height_level,
            maximum_height_level_fraction,
            minimum_height_level_entropy,
        )
        if not level_distribution["accepted"]:
            continue

        count = float(len(samples))
        mean_x = sum(sample[0] for sample in samples) / count
        mean_y = sum(sample[1] for sample in samples) / count
        mean_z = sum(sample[2] for sample in samples) / count
        covariance_xx = sum(
            (sample[0] - mean_x) ** 2 for sample in samples
        ) / count
        covariance_yy = sum(
            (sample[1] - mean_y) ** 2 for sample in samples
        ) / count
        covariance_xy = sum(
            (sample[0] - mean_x) * (sample[1] - mean_y)
            for sample in samples
        ) / count
        covariance_xz = sum(
            (sample[0] - mean_x) * (sample[2] - mean_z)
            for sample in samples
        ) / count
        covariance_yz = sum(
            (sample[1] - mean_y) * (sample[2] - mean_z)
            for sample in samples
        ) / count

        trace = covariance_xx + covariance_yy
        discriminant = max(
            0.0,
            (covariance_xx - covariance_yy) ** 2
            + 4.0 * covariance_xy * covariance_xy,
        )
        minimum_eigenvalue = 0.5 * (trace - math.sqrt(discriminant))
        if math.sqrt(max(0.0, minimum_eigenvalue)) + 1e-9 < float(
            minimum_transverse_stddev
        ):
            continue

        determinant = (
            covariance_xx * covariance_yy
            - covariance_xy * covariance_xy
        )
        if determinant <= 1e-8:
            continue
        slope_x = (
            covariance_xz * covariance_yy
            - covariance_yz * covariance_xy
        ) / determinant
        slope_y = (
            covariance_yz * covariance_xx
            - covariance_xz * covariance_xy
        ) / determinant
        slope = math.hypot(slope_x, slope_y)
        if not (
            float(minimum_slope) - 1e-9
            <= slope
            <= float(maximum_slope) + 1e-9
        ):
            continue
        residual = math.sqrt(
            sum(
                (
                    sample[2]
                    - (
                        mean_z
                        + slope_x * (sample[0] - mean_x)
                        + slope_y * (sample[1] - mean_y)
                    )
                )
                ** 2
                for sample in samples
            )
            / count
        )
        if residual > float(maximum_residual) + 1e-9:
            continue

        # 拟合平面只能说明“整体像斜面”，无法排除多块家具或噪点拼成的假斜坡。
        # 沿拟合的上坡方向把支撑面切成连续区间，真实楼梯应在每个区间都有足够
        # 支撑，并且区间平均高度不能突然下降。该检查只做少量标量运算，适合 A76。
        direction_x = slope_x / slope
        direction_y = slope_y / slope
        longitudinal_samples = [
            (
                (sample[0] - mean_x) * direction_x
                + (sample[1] - mean_y) * direction_y,
                sample[2],
            )
            for sample in samples
        ]
        minimum_longitudinal = min(
            value[0] for value in longitudinal_samples
        )
        maximum_longitudinal = max(
            value[0] for value in longitudinal_samples
        )
        longitudinal_extent = maximum_longitudinal - minimum_longitudinal
        if longitudinal_extent + 1e-9 < minimum_longitudinal_extent:
            continue

        longitudinal_bins = [
            [] for _ in range(minimum_longitudinal_bins)
        ]
        for longitudinal, support_z in longitudinal_samples:
            ratio = (longitudinal - minimum_longitudinal) / max(
                longitudinal_extent, 1e-9
            )
            bin_index = min(
                minimum_longitudinal_bins - 1,
                int(ratio * minimum_longitudinal_bins),
            )
            longitudinal_bins[bin_index].append(support_z)
        if any(
            len(values) < minimum_samples_per_longitudinal_bin
            for values in longitudinal_bins
        ):
            continue

        longitudinal_heights = [
            sum(values) / float(len(values)) for values in longitudinal_bins
        ]
        if any(
            following + maximum_height_reversal < previous
            for previous, following in zip(
                longitudinal_heights, longitudinal_heights[1:]
            )
        ):
            continue
        longitudinal_gain = longitudinal_heights[-1] - longitudinal_heights[0]
        minimum_longitudinal_gain = max(
            0.70 * float(minimum_height_span), 0.55 * height_span
        )
        if longitudinal_gain + 1e-9 < minimum_longitudinal_gain:
            continue

        scores[key] = min(
            1.0,
            0.24 * min(1.0, height_span / 0.60)
            + 0.16 * min(1.0, len(levels) / 6.0)
            + 0.12 * min(1.0, len(samples) / 20.0)
            + 0.14 * min(1.0, slope / 0.45)
            + 0.16
            * max(0.0, 1.0 - residual / max(float(maximum_residual), 1e-6))
            + 0.18
            * min(
                1.0,
                longitudinal_gain / max(float(minimum_height_span), 1e-6),
            ),
        )
    return scores


def coherent_linear_ascent_profile_scores(
    goals,
    origin,
    resolution,
    neighborhood_radius=1.20,
    minimum_cells=6,
    minimum_levels=5,
    height_resolution=0.10,
    minimum_height_span=0.50,
    minimum_slope=0.12,
    maximum_slope=1.00,
    maximum_residual=0.10,
    maximum_transverse_stddev=0.16,
    minimum_longitudinal_extent=0.95,
    minimum_longitudinal_bins=5,
    minimum_samples_per_longitudinal_bin=1,
    maximum_height_reversal=0.08,
    minimum_longitudinal_gain=0.40,
    minimum_well_supported_levels=4,
    minimum_samples_per_height_level=1,
    maximum_height_level_fraction=0.55,
    minimum_height_level_entropy=0.68,
    abort_check=None,
):
    """识别窄视场只扫到一条楼梯纵向剖面时的连续上升证据。

    30x40 ToF 从楼梯正面或侧前方观察时，障碍膨胀后可能只剩一到两列安全
    悬停体素。此时二维平面拟合会因为横向宽度不足而拒绝真实楼梯。这里改用
    XY 主轴上的一维回归，要求窄条带同时满足足够长度、多级高度、低残差、
    连续分箱和单调增高。宽而杂乱的家具面会被最大横向宽度拒绝；最终起飞仍
    由调用方执行完整的多视角确认，不能把本函数单独当成楼梯分类器。
    """
    if not goals:
        return {}
    resolution = max(1e-6, float(resolution))
    neighborhood_radius = max(resolution, float(neighborhood_radius))
    radius_cells = int(math.ceil(neighborhood_radius / resolution))
    radius_squared = neighborhood_radius * neighborhood_radius
    height_resolution = max(0.02, float(height_resolution))
    minimum_longitudinal_bins = max(2, int(minimum_longitudinal_bins))
    minimum_samples_per_longitudinal_bin = max(
        1, int(minimum_samples_per_longitudinal_bin)
    )

    # 同一 XY 列的多个自由高度对应同一个下方支撑面，只保留最高支撑，避免
    # 自由体素垂直密度被误算成多级台阶。
    support_by_xy = {}
    for goal_index, (key, support_z) in enumerate(goals.items()):
        _periodic_abort(abort_check, goal_index)
        xy_key = key[0], key[1]
        support_by_xy[xy_key] = max(
            float(support_z), support_by_xy.get(xy_key, -float("inf"))
        )

    scores = {}
    for goal_index, key in enumerate(goals):
        _periodic_abort(abort_check, goal_index)
        center = voxel_center(key, origin, resolution)
        samples = []
        for offset_y in range(-radius_cells, radius_cells + 1):
            for offset_x in range(-radius_cells, radius_cells + 1):
                xy_key = key[0] + offset_x, key[1] + offset_y
                support_z = support_by_xy.get(xy_key)
                if support_z is None:
                    continue
                sample_x = origin[0] + (xy_key[0] + 0.5) * resolution
                sample_y = origin[1] + (xy_key[1] + 0.5) * resolution
                if (
                    (sample_x - center[0]) ** 2
                    + (sample_y - center[1]) ** 2
                    > radius_squared + 1e-9
                ):
                    continue
                samples.append((sample_x, sample_y, support_z))
        if len(samples) < max(3, int(minimum_cells)):
            continue

        height_values = [sample[2] for sample in samples]
        levels = {
            _height_level(height, height_resolution) for height in height_values
        }
        height_span = max(height_values) - min(height_values)
        if len(levels) < max(2, int(minimum_levels)):
            continue
        if height_span + 1e-9 < float(minimum_height_span):
            continue
        level_distribution = stairlike_height_level_distribution(
            height_values,
            height_resolution,
            minimum_well_supported_levels,
            minimum_samples_per_height_level,
            maximum_height_level_fraction,
            minimum_height_level_entropy,
        )
        if not level_distribution["accepted"]:
            continue

        count = float(len(samples))
        mean_x = sum(sample[0] for sample in samples) / count
        mean_y = sum(sample[1] for sample in samples) / count
        mean_z = sum(sample[2] for sample in samples) / count
        covariance_xx = sum(
            (sample[0] - mean_x) ** 2 for sample in samples
        ) / count
        covariance_yy = sum(
            (sample[1] - mean_y) ** 2 for sample in samples
        ) / count
        covariance_xy = sum(
            (sample[0] - mean_x) * (sample[1] - mean_y)
            for sample in samples
        ) / count
        trace = covariance_xx + covariance_yy
        discriminant = max(
            0.0,
            (covariance_xx - covariance_yy) ** 2
            + 4.0 * covariance_xy * covariance_xy,
        )
        maximum_eigenvalue = 0.5 * (trace + math.sqrt(discriminant))
        minimum_eigenvalue = 0.5 * (trace - math.sqrt(discriminant))
        transverse_stddev = math.sqrt(max(0.0, minimum_eigenvalue))
        if transverse_stddev > float(maximum_transverse_stddev) + 1e-9:
            continue
        if maximum_eigenvalue <= 1e-8:
            continue

        # 最大特征向量给出窄条带的前进方向；显式处理轴对齐情况，避免数值为零。
        if abs(covariance_xy) > 1e-9:
            direction_x = maximum_eigenvalue - covariance_yy
            direction_y = covariance_xy
        elif covariance_xx >= covariance_yy:
            direction_x, direction_y = 1.0, 0.0
        else:
            direction_x, direction_y = 0.0, 1.0
        direction_norm = math.hypot(direction_x, direction_y)
        if direction_norm <= 1e-9:
            continue
        direction_x /= direction_norm
        direction_y /= direction_norm
        longitudinal_samples = [
            (
                (sample[0] - mean_x) * direction_x
                + (sample[1] - mean_y) * direction_y,
                sample[2],
            )
            for sample in samples
        ]
        covariance_longitudinal_z = sum(
            longitudinal * (support_z - mean_z)
            for longitudinal, support_z in longitudinal_samples
        ) / count
        # 主轴正负号没有物理区别，统一让支撑高度沿正方向增长。
        if covariance_longitudinal_z < 0.0:
            longitudinal_samples = [
                (-longitudinal, support_z)
                for longitudinal, support_z in longitudinal_samples
            ]
            covariance_longitudinal_z = -covariance_longitudinal_z
        longitudinal_variance = sum(
            longitudinal * longitudinal
            for longitudinal, _support_z in longitudinal_samples
        ) / count
        if longitudinal_variance <= 1e-8:
            continue
        slope = covariance_longitudinal_z / longitudinal_variance
        if not (
            float(minimum_slope) - 1e-9
            <= slope
            <= float(maximum_slope) + 1e-9
        ):
            continue
        residual = math.sqrt(
            sum(
                (support_z - (mean_z + slope * longitudinal)) ** 2
                for longitudinal, support_z in longitudinal_samples
            )
            / count
        )
        if residual > float(maximum_residual) + 1e-9:
            continue

        minimum_longitudinal = min(
            value[0] for value in longitudinal_samples
        )
        maximum_longitudinal = max(
            value[0] for value in longitudinal_samples
        )
        longitudinal_extent = maximum_longitudinal - minimum_longitudinal
        if longitudinal_extent + 1e-9 < float(minimum_longitudinal_extent):
            continue
        longitudinal_bins = [
            [] for _ in range(minimum_longitudinal_bins)
        ]
        for longitudinal, support_z in longitudinal_samples:
            ratio = (longitudinal - minimum_longitudinal) / max(
                longitudinal_extent, 1e-9
            )
            bin_index = min(
                minimum_longitudinal_bins - 1,
                int(ratio * minimum_longitudinal_bins),
            )
            longitudinal_bins[bin_index].append(support_z)
        if any(
            len(values) < minimum_samples_per_longitudinal_bin
            for values in longitudinal_bins
        ):
            continue
        longitudinal_heights = [
            sum(values) / float(len(values)) for values in longitudinal_bins
        ]
        if any(
            following + float(maximum_height_reversal) < previous
            for previous, following in zip(
                longitudinal_heights, longitudinal_heights[1:]
            )
        ):
            continue
        longitudinal_gain = longitudinal_heights[-1] - longitudinal_heights[0]
        required_gain = max(
            float(minimum_longitudinal_gain),
            0.65 * float(minimum_height_span),
            0.55 * height_span,
        )
        if longitudinal_gain + 1e-9 < required_gain:
            continue

        scores[key] = min(
            1.0,
            0.22 * min(1.0, height_span / 0.60)
            + 0.16 * min(1.0, len(levels) / 6.0)
            + 0.12 * min(1.0, len(samples) / 10.0)
            + 0.14 * min(1.0, slope / 0.45)
            + 0.16
            * max(0.0, 1.0 - residual / max(float(maximum_residual), 1e-6))
            + 0.20
            * min(
                1.0,
                longitudinal_gain / max(required_gain, 1e-6),
            ),
        )
    return scores


def search_best_observed_probe(
    traversable,
    source_costs,
    goal_rewards,
    resolution,
    max_expansions=60000,
    vertical_cost_scale=1.08,
    path_cost_weight=0.04,
    minimum_horizontal_before_ascent=0.0,
    abort_check=None,
):
    """搜索所有可达探测点，选择“上升证据收益 - 路径代价”最高的路线。

    完整跨层搜索只需找到任一安全落点，而分段探测更关心获得新的高处视角。若
    仍按遇到第一个目标就停止，机器人会反复选择最近的低台阶。因此这里保留所有
    可达候选，并优先选择更高的支撑面，同时用较小的路径惩罚抑制无意义绕行。
    """
    queue = []
    costs = {}
    parents = {}
    for key, initial_cost in source_costs.items():
        if key not in traversable:
            continue
        cost = max(0.0, float(initial_cost))
        if cost + 1e-9 >= costs.get(key, float("inf")):
            continue
        costs[key] = cost
        parents[key] = None
        heapq.heappush(queue, (cost, key))

    minimum_horizontal_before_ascent = max(
        0.0, float(minimum_horizontal_before_ascent)
    )
    # 该约束只用于低净空处的单一空中起点。地面首段有许多候选入口，不能用
    # 任意一个入口作为统一参考，否则会错误删除其他正常路线。
    ascent_reference = (
        next(iter(costs))
        if minimum_horizontal_before_ascent > 0.0 and len(costs) == 1
        else None
    )

    expansions = 0
    selected_goal = None
    selected_rank = None
    while queue and expansions < max(1, int(max_expansions)):
        _periodic_abort(abort_check, expansions)
        current_cost, current = heapq.heappop(queue)
        if current_cost > costs.get(current, float("inf")) + 1e-9:
            continue
        if current in goal_rewards:
            reward = float(goal_rewards[current])
            score = reward - max(0.0, path_cost_weight) * current_cost
            rank = (score, reward, -current_cost, current)
            if selected_rank is None or rank > selected_rank:
                selected_rank = rank
                selected_goal = current
        expansions += 1
        for offset_x, offset_y, offset_z in AXIS_NEIGHBORS:
            following = (
                current[0] + offset_x,
                current[1] + offset_y,
                current[2] + offset_z,
            )
            if following not in traversable:
                continue
            if (
                ascent_reference is not None
                and following[2] > ascent_reference[2]
                and math.hypot(
                    following[0] - ascent_reference[0],
                    following[1] - ascent_reference[1],
                )
                * resolution
                + 1e-9
                < minimum_horizontal_before_ascent
            ):
                # 上视 ToF 已确认当前位置上方受限时，先在当前高度横移出楼板或
                # 上一跑楼梯的投影，再允许上升；所有节点仍必须属于已观测自由图。
                continue
            edge_cost = resolution * (
                vertical_cost_scale if offset_z else 1.0
            )
            following_cost = current_cost + edge_cost
            if following_cost + 1e-9 >= costs.get(
                following, float("inf")
            ):
                continue
            costs[following] = following_cost
            parents[following] = current
            heapq.heappush(queue, (following_cost, following))

    if selected_goal is None:
        return [], None, None, float("inf"), expansions
    path = []
    cursor = selected_goal
    while cursor is not None:
        path.append(cursor)
        cursor = parents[cursor]
    path.reverse()
    return path, path[0], selected_goal, costs[selected_goal], expansions


def simplify_voxel_path(path):
    """只保留轴向发生变化的位置，减少控制点数量且不切过障碍角点。"""
    if len(path) < 3:
        return list(path)
    output = [path[0]]
    previous_direction = None
    for index in range(1, len(path)):
        direction = tuple(
            path[index][axis] - path[index - 1][axis]
            for axis in range(3)
        )
        if previous_direction is not None and direction != previous_direction:
            output.append(path[index - 1])
        previous_direction = direction
    output.append(path[-1])
    return output
