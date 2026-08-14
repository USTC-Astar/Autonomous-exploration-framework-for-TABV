#!/usr/bin/env python3
"""不启动 Gazebo，静态检查室内重建包最关键的接口契约。"""

import ast
import importlib.util
import math
import os
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import yaml


PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_pure_function(path, function_name):
    """只执行目标纯函数，避免契约测试依赖已安装的 ROS Python 环境。"""
    with open(path, encoding="utf-8") as stream:
        tree = ast.parse(stream.read(), filename=path)
    function_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    )
    namespace = {"math": math, "np": np}
    module = ast.Module(body=[function_node], type_ignores=[])
    exec(compile(module, path, "exec"), namespace)
    return namespace[function_name]


def load_module(path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class IntegrationContractTest(unittest.TestCase):
    def test_launch_connects_indoor_cloud_to_voxblox(self):
        launch_path = os.path.join(PACKAGE_DIR, "launch", "tabv_voxblox_reconstruction.launch")
        root = ET.parse(launch_path).getroot()
        voxblox_nodes = [
            node
            for node in root.findall("node")
            if node.attrib.get("pkg") == "voxblox_ros"
            and node.attrib.get("type") == "tsdf_server"
        ]
        self.assertEqual(1, len(voxblox_nodes))
        remaps = {
            remap.attrib["from"]: remap.attrib["to"]
            for remap in voxblox_nodes[0].findall("remap")
        }
        self.assertEqual(
            "/tabv/mapping/voxblox_points_filtered", remaps.get("pointcloud")
        )

        filter_nodes = {
            node.attrib.get("name"): node
            for node in root.findall("node")
            if node.attrib.get("pkg") == "nodelet"
        }
        self.assertIn("voxblox_voxel_filter", filter_nodes)
        self.assertNotIn("voxblox_outlier_filter", filter_nodes)
        voxel_remaps = {
            remap.attrib["from"]: remap.attrib["to"]
            for remap in filter_nodes["voxblox_voxel_filter"].findall("remap")
        }
        self.assertEqual("/points2", voxel_remaps["~input"])
        self.assertEqual(
            "/tabv/mapping/voxblox_points_filtered", voxel_remaps["~output"]
        )
        voxel_filter_config = yaml.safe_load(
            filter_nodes["voxblox_voxel_filter"].find("rosparam").text
        )
        self.assertAlmostEqual(0.06, voxel_filter_config["leaf_size"])
        exporter = root.find("node[@name='voxblox_map_exporter']")
        exporter_params = {
            param.attrib["name"]: param.attrib["value"]
            for param in exporter.findall("param")
        }
        self.assertEqual("0.12", exporter_params["voxel_size"])

    def test_voxblox_config_is_indoor_scale(self):
        config_path = os.path.join(PACKAGE_DIR, "config", "voxblox_sparse_tof.yaml")
        with open(config_path, encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        self.assertEqual("odom", config["world_frame"])
        self.assertAlmostEqual(0.12, config["tsdf_voxel_size"])
        self.assertGreater(config["truncation_distance"], config["tsdf_voxel_size"])
        self.assertLessEqual(config["truncation_distance"], 0.25)
        self.assertEqual(1, config["pointcloud_queue_size"])
        self.assertEqual("merged", config["method"])
        self.assertTrue(config["anti_grazing"])
        self.assertGreaterEqual(config["mesh_min_weight"], 2.0)
        self.assertLessEqual(config["mesh_min_weight"], 2.0)
        self.assertEqual("lambert", config["color_mode"])
        self.assertNotIn("use_sparsity_compensation_factor", config)
        self.assertNotIn("sparsity_compensation_factor", config)
        self.assertNotIn("use_symmetric_weight_drop_off", config)
        self.assertTrue(config["publish_pointclouds"])

    def test_rviz_defaults_emphasize_triangle_mesh(self):
        rviz_path = os.path.join(PACKAGE_DIR, "rviz", "tabv_reconstruction.rviz")
        with open(rviz_path, encoding="utf-8") as stream:
            rviz = yaml.safe_load(stream)
        displays = {
            display["Name"]: display
            for display in rviz["Visualization Manager"]["Displays"]
        }
        self.assertTrue(displays["TABV Voxblox Mesh"]["Enabled"])
        for map_name in (
            "Active Floor Projection",
            "First Floor Projection",
            "Second Floor Projection",
        ):
            self.assertFalse(displays[map_name]["Enabled"])
        self.assertFalse(displays["Voxblox Surface Points"]["Enabled"])
        self.assertEqual("Points", displays["Voxblox Surface Points"]["Style"])
        self.assertEqual(
            "/semantic/stair_detection_image",
            displays["Stair Detection Camera"]["Image Topic"],
        )
        self.assertEqual(
            "/tof3d/return_visualization",
            displays["3D ToF Point Return View"]["Image Topic"],
        )
        self.assertTrue(displays["3D ToF Raw Returns"]["Enabled"])
        self.assertEqual(
            "/tof3d/points_raw", displays["3D ToF Raw Returns"]["Topic"]
        )
        self.assertEqual("Points", displays["3D ToF Raw Returns"]["Style"])
        # 黄色地面路线需要清楚可见，但不能遮住门洞、楼梯踏步和近邻体素。
        self.assertGreaterEqual(
            float(displays["Ground Exploration Path"]["Line Width"]), 0.014
        )
        self.assertLessEqual(
            float(displays["Ground Exploration Path"]["Line Width"]), 0.02
        )
        self.assertEqual(
            "Billboards", displays["Ground Exploration Path"]["Line Style"]
        )
        self.assertGreaterEqual(
            float(displays["Aerial Mapping Path"]["Line Width"]), 0.03
        )
        self.assertLessEqual(
            float(displays["Aerial Mapping Path"]["Line Width"]), 0.045
        )
        self.assertGreater(
            float(displays["Aerial Mapping Path"]["Line Width"]),
            float(displays["Ground Exploration Path"]["Line Width"]),
        )
        self.assertEqual(
            "Billboards", displays["Aerial Mapping Path"]["Line Style"]
        )
        self.assertLessEqual(
            float(displays["Energy-Aware Path"]["Line Width"]), 0.03
        )
        self.assertEqual(
            "Billboards", displays["Energy-Aware Path"]["Line Style"]
        )

    def test_3d_sensor_matches_real_sparse_tof(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        urdf_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration", "urdf",
            "tabv_hybrid_robot.urdf.xacro"
        )
        root = ET.parse(urdf_path).getroot()
        joint = root.find(".//joint[@name='laser3d_joint']")
        self.assertIsNotNone(joint)
        sensor_height = float(joint.find("origin").attrib["xyz"].split()[2])
        self.assertAlmostEqual(0.10, sensor_height, places=3)

        sensor = root.find(".//sensor[@name='indoor_mapper_block_laser_3d']")
        self.assertIsNotNone(sensor)
        horizontal = sensor.find("./ray/scan/horizontal")
        vertical = sensor.find("./ray/scan/vertical")
        self.assertEqual(40, int(horizontal.findtext("samples")))
        self.assertEqual(30, int(vertical.findtext("samples")))
        horizontal_fov = (
            float(horizontal.findtext("max_angle"))
            - float(horizontal.findtext("min_angle"))
        )
        vertical_fov = (
            float(vertical.findtext("max_angle"))
            - float(vertical.findtext("min_angle"))
        )
        self.assertAlmostEqual(horizontal_fov, math.radians(60.0), places=5)
        self.assertAlmostEqual(vertical_fov, math.radians(60.0), places=5)
        self.assertEqual("20", sensor.findtext("update_rate"))
        self.assertAlmostEqual(10.0, float(sensor.findtext("./ray/range/max")))
        self.assertIsNotNone(root.find(".//sensor[@name='ceiling_tof']"))
        self.assertIsNotNone(root.find(".//sensor[@name='floor_tof']"))
        camera_joint_gazebo = root.find(".//gazebo[@reference='camera_joint']")
        self.assertIsNotNone(camera_joint_gazebo)
        self.assertEqual(
            "true", camera_joint_gazebo.findtext("preserveFixedJoint")
        )
        floor_tof_joint = root.find(".//joint[@name='floor_tof_joint']")
        floor_tof_xyz = [
            float(value)
            for value in floor_tof_joint.find("origin").attrib["xyz"].split()
        ]
        floor_tof_height = floor_tof_xyz[2]
        self.assertGreater(
            floor_tof_xyz[0],
            0.160,
            "下视射线必须同时避开底盘和前置 3D ToF 碰撞体，不能先测到机器人自身",
        )
        self.assertAlmostEqual(0.175, floor_tof_height, places=3)

    def test_radial_tof_interface_preserves_range_geometry(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        scripts_dir = os.path.join(
            workspace_src, "tabv_autonomous_exploration", "scripts", "sensing"
        )
        project = load_pure_function(
            os.path.join(scripts_dir, "tof_range_image_decoder.py"),
            "radial_range_to_xyz",
        )
        threshold = load_pure_function(
            os.path.join(scripts_dir, "tof_range_image_decoder.py"),
            "adaptive_neighbor_distance",
        )
        point = project(2.0, math.radians(30.0), math.radians(30.0))
        self.assertAlmostEqual(2.0, math.sqrt(sum(value * value for value in point)))
        self.assertGreater(
            threshold(
                10.0,
                math.radians(60.0 / 39.0),
                math.radians(60.0 / 29.0),
                0.06,
                1.65,
            ),
            0.50,
            "远距离正常射线间距不能继续被固定 16 cm 半径删除",
        )

        pixel = load_pure_function(
            os.path.join(scripts_dir, "simulated_tof_range_image.py"),
            "point_to_range_pixel",
        )
        result = pixel(
            point[0],
            point[1],
            point[2],
            40,
            30,
            math.radians(60.0),
            math.radians(60.0),
        )
        self.assertEqual((0, 39), result[:2])
        self.assertAlmostEqual(2.0, result[2])

    def test_launch_uses_timestamped_32fc1_tof_adapter(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        scripts_dir = os.path.join(
            workspace_src, "tabv_autonomous_exploration", "scripts", "sensing"
        )
        launch_root = ET.parse(
            os.path.join(
                workspace_src, "tabv_autonomous_exploration",
                "launch",
                "tabv_autonomous_exploration.launch",
            )
        ).getroot()
        simulator = launch_root.find("node[@name='simulated_tof_range_image']")
        adapter = launch_root.find("node[@name='tof_range_image_decoder']")
        self.assertIsNotNone(simulator)
        self.assertIsNotNone(adapter)
        params = {
            param.attrib["name"]: param.attrib["value"]
            for param in adapter.findall("param")
        }
        self.assertEqual("40", params["width"])
        self.assertEqual("30", params["height"])
        self.assertEqual("60.0", params["horizontal_fov_deg"])
        self.assertEqual("60.0", params["vertical_fov_deg"])
        self.assertEqual("10.0", params["range_max"])
        self.assertEqual("6.0", params["mapping_max_range"])
        self.assertEqual("2", params["far_minimum_spatial_neighbors"])
        self.assertEqual("3.5", params["far_neighbor_distance"])
        self.assertEqual(
            "/tof3d/return_visualization",
            params["visualization_output_topic"],
        )
        self.assertGreaterEqual(int(params["visualization_scale"]), 8)

        with open(
            os.path.join(scripts_dir, "tof_range_image_decoder.py"),
            encoding="utf-8",
        ) as stream:
            adapter_source = stream.read()
        self.assertIn("RAW 3D RETURNS %d / %d", adapter_source)
        self.assertIn("valid_points = np.asarray(raw_points", adapter_source)
        self.assertIn('visualization_message.encoding = "bgr8"', adapter_source)
        self.assertIn("np.ascontiguousarray", adapter_source)

        required_neighbors = load_pure_function(
            os.path.join(scripts_dir, "tof_range_image_decoder.py"),
            "required_spatial_neighbors",
        )
        self.assertEqual(1, required_neighbors(2.0, 1, 2, 3.5))
        self.assertEqual(2, required_neighbors(4.0, 1, 2, 3.5))

    def test_ground_mapping_separates_static_dynamic_and_coverage_layers(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        launch_root = ET.parse(
            os.path.join(
                workspace_src, "tabv_autonomous_exploration",
                "launch",
                "tabv_autonomous_exploration.launch",
            )
        ).getroot()
        mapper = launch_root.find("node[@name='sparse_tof_voxel_mapper']")
        self.assertIsNotNone(mapper)
        params = {
            param.attrib["name"]: param.attrib["value"]
            for param in mapper.findall("param")
        }
        self.assertLessEqual(int(params["minimum_hit_frames"]), 2)
        self.assertLessEqual(int(params["minimum_occupied_neighbors"]), 1)
        self.assertGreater(int(params["decay_interval_frames"]), 0)
        self.assertGreater(int(params["stale_hit_frames"]), 0)
        self.assertGreater(int(params["decay_decrement"]), 0)
        self.assertEqual("/semantic/dynamic_points", params["dynamic_input_topic"])
        self.assertEqual("1", params["dynamic_minimum_hit_frames"])
        self.assertLess(
            int(params["dynamic_stale_hit_frames"]),
            int(params["stale_hit_frames"]),
        )
        self.assertEqual("true", params["floor_completion_enabled"])
        self.assertGreaterEqual(
            int(params["floor_completion_min_hit_frames"]), 2
        )
        self.assertGreaterEqual(
            int(params["floor_completion_min_neighbors"]), 4
        )
        self.assertGreaterEqual(
            float(params["floor_completion_stair_exclusion_radius"]), 0.75
        )

        explorer = launch_root.find("node[@name='ground_frontier_explorer']")
        explorer_params = {
            param.attrib["name"]: param.attrib["value"]
            for param in explorer.findall("param")
        }
        self.assertEqual(
            "/self_map/coverage_map", explorer_params["coverage_map_topic"]
        )

        mapper_source = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "mapping", "sparse_tof_voxel_mapper.py",
        )
        with open(mapper_source, encoding="utf-8") as stream:
            mapper_text = stream.read()
        self.assertIn("/self_map/dynamic_obstacle_voxels", mapper_text)
        self.assertIn("/self_map/coverage_map_floor%d", mapper_text)
        self.assertIn("/self_map/inferred_floor_voxels", mapper_text)

        complete_floor = load_pure_function(
            mapper_source, "complete_floor_support_knn"
        )
        floor = np.zeros((7, 7), dtype=np.bool_)
        floor[2, 2:5] = True
        floor[4, 2:5] = True
        floor[3, 2] = True
        floor[3, 4] = True
        observed = np.ones_like(floor)
        blocked = np.zeros_like(floor)
        excluded = np.zeros_like(floor)
        completed = complete_floor(
            floor, observed, blocked, excluded, 2, 4, 2
        )
        self.assertTrue(completed[3, 3], "被可信地面包围的小孔应被补齐")
        excluded[3, 3] = True
        protected = complete_floor(
            floor, observed, blocked, excluded, 2, 4, 2
        )
        self.assertFalse(
            protected[3, 3], "楼梯禁区内不能用平面推断覆盖台阶或开口"
        )

    def test_nanodet_semantic_chain_filters_dynamic_points_and_hints_stairs(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        launch_root = ET.parse(
            os.path.join(
                workspace_src, "tabv_autonomous_exploration",
                "launch",
                "tabv_autonomous_exploration.launch",
            )
        ).getroot()
        robot_description = launch_root.find("param[@name='robot_description']")
        self.assertIn("enable_rgb_camera:=$(arg enable_semantic_perception)", robot_description.attrib["command"])

        adapter = launch_root.find("node[@name='tof_range_image_decoder']")
        adapter_params = {
            param.attrib["name"]: param.attrib["value"]
            for param in adapter.findall("param")
        }
        self.assertEqual(
            "/tof3d/points_unclassified", adapter_params["mapping_output_topic"]
        )

        semantic = launch_root.find("node[@name='nanodet_semantic_perception']")
        self.assertIsNotNone(semantic)
        semantic_params = {
            param.attrib["name"]: param.attrib["value"]
            for param in semantic.findall("param")
        }
        self.assertEqual("/points2", semantic_params["static_cloud_topic"])
        self.assertEqual(
            "/semantic/dynamic_points", semantic_params["dynamic_cloud_topic"]
        )
        self.assertEqual("5.0", semantic_params["inference_rate"])
        self.assertEqual("true", semantic_params["model_required"])
        self.assertEqual(
            "$(arg semantic_dynamic_filter_enabled)",
            semantic_params["dynamic_filter_enabled"],
        )
        self.assertAlmostEqual(
            0.65, float(semantic_params["dynamic_min_confidence"])
        )
        self.assertAlmostEqual(
            0.47, float(semantic_params["stair_min_confidence"])
        )
        self.assertEqual(
            "/semantic/stair_detection_image",
            semantic_params["annotated_image_topic"],
        )

        semantic_source = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "perception", "nanodet_semantic_perception.py",
        )
        filter_role = load_pure_function(semantic_source, "detections_for_role")
        detections = [
            {"label": "person", "score": 0.64},
            {"label": "dog", "score": 0.72},
            {"label": "stair", "score": 0.48},
        ]
        self.assertEqual(
            [detections[1]],
            filter_role(detections, {"person", "cat", "dog"}, 0.65),
        )
        self.assertEqual(
            [detections[2]], filter_role(detections, {"stair"}, 0.47)
        )
        self.assertEqual(
            [],
            filter_role(
                detections, {"person", "cat", "dog"}, 0.65, enabled=False
            ),
        )
        with open(semantic_source, encoding="utf-8") as stream:
            semantic_text = stream.read()
        # Noetic 的 cv_bridge 与部分 OpenCV/Numpy 版本组合会在 bgr8 输出时报
        # KeyError: 16。标注画面必须绕开该转换，并保持为不会中断检测主链的旁路。
        self.assertIn("np.ascontiguousarray", semantic_text)
        self.assertIn('message.encoding = "bgr8"', semantic_text)
        self.assertIn("message.data = annotated.tobytes()", semantic_text)
        self.assertIn("text_top = y2 + 3", semantic_text)
        self.assertNotIn(
            'cv2_to_imgmsg(annotated, encoding="bgr8")', semantic_text
        )
        self.assertIn("Annotated stair image publish failed", semantic_text)
        self.assertIn('"approach_yaw": approach_yaw', semantic_text)
        self.assertIn('"approach_direction_x": direction_x', semantic_text)

        planner = launch_root.find("node[@name='cross_floor_route_planner']")
        planner_params = {
            param.attrib["name"]: param.attrib["value"]
            for param in planner.findall("param")
        }
        self.assertEqual(
            "/self_map/measured_floor_voxels",
            planner_params["measured_floor_cloud_topic"],
            "跨层落地支撑不能使用 K 近邻推断地面代替真实 ToF 命中",
        )
        self.assertEqual("true", planner_params["visual_stair_hint_enabled"])
        self.assertEqual(
            "/duplex_mapping/registered_stair_hint",
            planner_params["visual_stair_hint_topic"],
        )
        self.assertEqual(
            "/semantic/stair_hint",
            planner_params["live_visual_stair_hint_topic"],
        )
        self.assertEqual("true", planner_params["visual_stair_gate_when_available"])
        self.assertGreaterEqual(
            int(planner_params["visual_stair_registered_min_observations"]),
            6,
        )
        self.assertAlmostEqual(
            0.47, float(planner_params["visual_stair_hint_min_confidence"])
        )
        self.assertGreater(
            float(planner_params["visual_stair_aggressive_confidence"]),
            float(planner_params["visual_stair_hint_min_confidence"]),
        )
        self.assertEqual(
            1,
            int(planner_params["visual_stair_aggressive_confirmation_count"]),
        )
        self.assertEqual(
            2,
            int(
                planner_params[
                    "visual_stair_aggressive_sparse_confirmation_count"
                ]
            ),
        )
        self.assertLess(
            float(planner_params["transition_probe_aggressive_dwell_seconds"]),
            float(planner_params["transition_probe_retry_dwell_seconds"]),
        )
        self.assertGreaterEqual(
            float(planner_params["transition_probe_aggressive_dwell_seconds"]),
            2.5,
            "窄视场 ToF 仍需足够时间积累新的楼梯点云",
        )
        self.assertEqual(
            "true",
            planner_params["visual_stair_direction_commitment_enabled"],
        )
        self.assertGreaterEqual(
            float(planner_params["visual_stair_direction_min_confidence"]),
            0.70,
        )
        self.assertLessEqual(
            float(planner_params["visual_stair_direction_min_confidence"]),
            float(planner_params["visual_stair_aggressive_confidence"]),
        )
        self.assertLessEqual(
            float(planner_params["visual_stair_direction_max_forward"]),
            0.80,
            "方向承诺必须采用短步长，不能根据单次视觉结果盲飞过远",
        )
        self.assertEqual(
            "true", planner_params["transition_turn_commitment_enabled"]
        )
        self.assertGreaterEqual(
            int(planner_params["transition_turn_commitment_min_probe_stages"]),
            2,
        )
        self.assertGreaterEqual(
            float(planner_params["transition_turn_commitment_min_confidence"]),
            float(planner_params["visual_stair_aggressive_confidence"]),
        )
        self.assertGreaterEqual(
            float(planner_params["transition_turn_commitment_max_horizontal"]),
            1.5,
            "折返平台需要允许跨到相邻的一跑楼梯，但仍受局部路径半径约束",
        )
        self.assertGreater(float(planner_params["visual_stair_hint_radius"]), 1.0)
        self.assertGreaterEqual(
            float(planner_params["visual_stair_hint_timeout"]),
            25.0,
            "视觉提示有效期必须覆盖一次在线楼梯规划重试周期",
        )
        self.assertGreaterEqual(
            float(planner_params["visual_stair_confirmation_memory_timeout"]),
            180.0,
        )

        run_script_path = os.path.join(
            os.path.dirname(workspace_src), "run_simulation.sh"
        )
        with open(run_script_path, encoding="utf-8") as stream:
            run_script = stream.read()
        self.assertIn("nanodet-plus-m_320_stair-v21-priority.onnx", run_script)
        self.assertIn("sha256sum --check", run_script)
        model_dir = os.path.join(
            workspace_src,
            "tabv_autonomous_exploration",
            "models",
            "nanodet",
        )
        self.assertTrue(
            os.path.isfile(
                os.path.join(
                    model_dir, "nanodet-plus-m_320_stair-v21-priority.onnx"
                )
            ),
            "独立仓库必须直接携带默认部署模型，不再依赖外部训练机",
        )
        self.assertTrue(
            os.path.isfile(
                os.path.join(
                    model_dir,
                    "nanodet-plus-m_320_stair-v21-priority.onnx.sha256",
                )
            )
        )

    def test_nanodet_custom_stair_output_is_decoded(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        runtime_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "src",
            "tabv_autonomous_exploration",
            "nanodet_onnx_runtime.py",
        )
        runtime = load_module(runtime_path, "nanodet_onnx_runtime_test")
        class_names = ("person", "cat", "dog", "stair")
        # 32x32 输入、stride=8 共有 16 个先验；reg_max=1 时每行 12 通道。
        output = runtime.np.zeros((1, 16, 12), dtype=runtime.np.float32)
        output[0, 5, 3] = 0.95
        output[0, 5, 4:] = runtime.np.tile([-8.0, 8.0], 4)
        detections = runtime.decode_nanodet_output(
            output,
            class_names,
            input_size=(32, 32),
            strides=(8,),
            reg_max=1,
            score_threshold=0.50,
            original_size=(32, 32),
        )
        self.assertEqual(1, len(detections))
        self.assertEqual("stair", detections[0]["label"])

    def test_visual_hint_cannot_create_a_route_without_nearby_geometry(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        planner_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "planning", "cross_floor_route_planner.py",
        )
        matches = load_pure_function(planner_path, "visual_stair_hint_matches")
        gate_profiles = load_pure_function(
            planner_path, "visual_gate_probe_profiles"
        )
        stable_hint = load_pure_function(
            planner_path, "stable_registered_visual_hint"
        )
        hint = {"x": 1.0, "y": 2.0, "confidence": 0.90}
        self.assertFalse(matches(None, hint, 2.5, 0.55))
        self.assertFalse(matches({"shaft": (8.0, 8.0)}, hint, 2.5, 0.55))
        self.assertTrue(matches({"shaft": (1.4, 2.2)}, hint, 2.5, 0.55))
        profile_scores = {
            (1, 0, 0): 0.8,
            (5, 0, 0): 0.6,
            (9, 0, 0): 0.7,
        }
        strict_scores = {(5, 0, 0): 0.6, (9, 0, 0): 0.7}
        selected, mode = gate_profiles(
            profile_scores,
            strict_scores,
            (0.0, 0.0, 0.0),
            1.0,
            {"x": 1.5, "y": 0.5},
            1.0,
            True,
            False,
        )
        self.assertEqual({(1, 0, 0): 0.8}, selected)
        self.assertEqual("visual_match", mode)
        recovered, mode = gate_profiles(
            profile_scores,
            strict_scores,
            (0.0, 0.0, 0.0),
            1.0,
            {"x": 30.0, "y": 30.0},
            1.0,
            True,
            False,
        )
        self.assertEqual(strict_scores, recovered)
        self.assertEqual("strict_geometry_recovery", mode)
        held, mode = gate_profiles(
            profile_scores,
            strict_scores,
            (0.0, 0.0, 0.0),
            1.0,
            {"x": 30.0, "y": 30.0, "confidence": 0.90},
            1.0,
            True,
            False,
            0.75,
        )
        self.assertEqual({}, held)
        self.assertEqual("high_confidence_visual_wait", mode)
        rejected, mode = gate_profiles(
            profile_scores,
            {},
            (0.0, 0.0, 0.0),
            1.0,
            {"x": 30.0, "y": 30.0},
            1.0,
            True,
            False,
        )
        self.assertEqual({}, rejected)
        self.assertEqual("visual_mismatch", mode)
        self.assertFalse(stable_hint(hint, 6, 0.55))
        self.assertTrue(
            stable_hint(
                dict(hint, registered_observations=18), 6, 0.55
            )
        )
        self.assertFalse(
            stable_hint(
                dict(hint, confidence=0.40, registered_observations=18),
                6,
                0.55,
            )
        )

        recalled = load_pure_function(
            planner_path, "recent_visual_stair_confirmation_matches"
        )
        confirmations = [{"x": 1.0, "y": 2.0, "stamp": 100.0}]
        self.assertFalse(
            recalled(None, confirmations, 120.0, 240.0, 0.55),
            "缓存不能在没有实时 ToF 几何候选时单独生成路线",
        )
        self.assertTrue(
            recalled(
                {"shaft": (1.48, 2.24)},
                confirmations,
                120.0,
                240.0,
                0.55,
            ),
            "同一区域重新建立的几何候选应继承近期联合视觉确认",
        )
        self.assertFalse(
            recalled(
                {"shaft": (1.48, 2.24)},
                confirmations,
                341.0,
                240.0,
                0.55,
            ),
            "过期的视觉证据不能继续触发跨层飞行",
        )
        self.assertFalse(
            recalled(
                {"shaft": (1.8, 2.0)},
                confirmations,
                120.0,
                240.0,
                0.55,
            ),
            "空间上不属于同一楼梯的候选不能继承视觉证据",
        )

        scan_yaw = load_pure_function(
            planner_path, "stair_confirmation_scan_target_yaw"
        )
        self.assertAlmostEqual(0.70, scan_yaw(0.0, 0.70), places=6)
        self.assertAlmostEqual(
            -2.883185307,
            scan_yaw(2.70, 0.70),
            places=6,
            msg="确认扫描跨过 pi 时必须保持角度连续可控",
        )
        self.assertAlmostEqual(
            -0.20,
            scan_yaw(2.50, 0.70, -0.20, True),
            places=6,
            msg="严格几何被视觉否决后必须回到最初能看到楼梯证据的朝向",
        )

        visual_recheck = load_pure_function(
            planner_path, "transition_visual_recheck_action"
        )
        candidate = {
            "source": "observed_supported_ascent_probe",
            "x": 7.60,
            "y": -0.10,
            "phase": "pending",
        }
        self.assertEqual(
            "request",
            visual_recheck(
                True,
                False,
                None,
                "observed_supported_ascent_probe",
                7.60,
                -0.10,
                0.55,
            ),
            "达到无视觉门槛时必须先请求回正复核，不能立即拉黑",
        )
        self.assertEqual(
            "wait",
            visual_recheck(
                True,
                False,
                candidate,
                "observed_supported_ascent_probe",
                7.55,
                -0.12,
                0.55,
            ),
            "回正尚未完成时，并发重规划不能提前否决候选",
        )
        self.assertEqual(
            "clear",
            visual_recheck(
                False,
                True,
                dict(candidate, phase="ready"),
                "observed_supported_ascent_probe",
                7.55,
                -0.12,
                0.55,
            ),
            "回正后恢复的 NanoDet 框必须取消待否决状态",
        )
        self.assertEqual(
            "reject",
            visual_recheck(
                True,
                False,
                dict(candidate, phase="ready"),
                "observed_supported_ascent_probe",
                7.55,
                -0.12,
                0.55,
            ),
            "只有回正后仍无视觉响应才能最终拉黑",
        )
        takeoff_standoff = load_pure_function(
            planner_path, "trim_ground_approach_for_takeoff"
        )
        self.assertEqual(
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.25, 0.0, 0.0)],
            takeoff_standoff(
                [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
                0.75,
            ),
            "起飞点应沿已验证地面路线反向截取，不能继续驶入楼梯底部平台",
        )
        self.assertEqual(
            [(0.0, 0.0, 0.0)],
            takeoff_standoff(
                [(0.0, 0.0, 0.0), (0.4, 0.0, 0.0)],
                0.85,
            ),
            "机器人已靠近楼梯时应原地起飞，不能为了凑前置距离倒车",
        )
        with open(planner_path, encoding="utf-8") as stream:
            planner_text = stream.read()
        confirmation_replan_body = planner_text.split(
            "def start_transition_confirmation_replan", 1
        )[1].split("def append_verified_transition_route", 1)[0]
        self.assertIn(
            'self.last_mode = ""',
            confirmation_replan_body,
            "确认扫描把控制器切到 hold 后，首个新航点必须强制重发 ground/flight 模式",
        )

        launch_root = ET.parse(
            os.path.join(
                workspace_src, "tabv_autonomous_exploration",
                "launch",
                "tabv_autonomous_exploration.launch",
            )
        ).getroot()
        planner = launch_root.find("node[@name='cross_floor_route_planner']")
        planner_params = {
            param.attrib["name"]: param.attrib["value"]
            for param in planner.findall("param")
        }
        self.assertGreaterEqual(
            float(planner_params["transition_confirmation_scan_yaw_step"]),
            float(planner_params["transition_candidate_min_viewpoint_yaw"]),
        )
        self.assertGreaterEqual(
            int(planner_params["transition_confirmation_scan_max_steps"]),
            int(planner_params["transition_candidate_visual_rejection_count"]),
        )
        self.assertLess(
            int(
                planner_params[
                    "transition_strict_geometry_visual_rejection_count"
                ]
            ),
            int(planner_params["transition_candidate_visual_rejection_count"]),
        )
        self.assertGreater(
            int(
                planner_params[
                    "transition_strict_geometry_visual_rejection_count"
                ]
            ),
            int(planner_params["transition_candidate_confirmation_count"]),
        )
        self.assertGreaterEqual(
            float(planner_params["transition_confirmation_approach_distance"]),
            float(planner_params["transition_candidate_min_viewpoint_translation"]),
        )
        self.assertGreaterEqual(
            float(planner_params["transition_ground_takeoff_standoff"]),
            0.80,
            "起飞前置距离需要覆盖底部平台深度、传感器前伸量和停车线",
        )

    def test_scene_snapshot_is_self_contained(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        scene_package = os.path.join(workspace_src, "tabv_autonomous_exploration")
        world_path = os.path.join(scene_package, "worlds", "tabv_duplex.world")
        legacy_world_path = os.path.join(scene_package, "worlds", "premium_duplex.world")
        self.assertTrue(os.path.isfile(world_path))
        self.assertFalse(os.path.exists(legacy_world_path))
        self.assertTrue(
            os.path.isfile(os.path.join(scene_package, "urdf", "tabv_hybrid_robot.urdf.xacro"))
        )

        # topology 场景必须能脱离只读源工程独立加载，避免 Gazebo 启动后才暴露模型缺失。
        models_dir = os.path.join(scene_package, "models")
        world_root = ET.parse(world_path).getroot()
        model_uris = {
            uri.text.strip()
            for uri in world_root.iter("uri")
            if uri.text and uri.text.strip().startswith("model://")
        }
        self.assertTrue(model_uris)
        for model_uri in model_uris:
            relative_path = model_uri[len("model://"):]
            self.assertTrue(
                os.path.exists(os.path.join(models_dir, relative_path)),
                "Gazebo 模型资源未随包分发: {}".format(model_uri),
            )

        navigation_launch = os.path.join(scene_package, "launch", "tabv_autonomous_exploration.launch")
        launch_root = ET.parse(navigation_launch).getroot()
        world_arg = launch_root.find("arg[@name='world']")
        self.assertIsNotNone(world_arg)
        self.assertTrue(world_arg.attrib["default"].endswith("/worlds/tabv_duplex.world"))
        model_path_env = launch_root.find("env[@name='GAZEBO_MODEL_PATH']")
        self.assertIsNotNone(model_path_env)
        self.assertIn("tabv_autonomous_exploration)/models", model_path_env.attrib["value"])

    def test_ground_completion_allows_only_a_small_stable_frontier_residue(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        script_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "exploration", "ground_frontier_explorer.py",
        )
        completion_ready = load_pure_function(
            script_path, "coverage_completion_ready"
        )
        self.assertFalse(
            completion_ready(0, 6, 96, True, True, True, True, 80),
            "残余前沿超过稀疏传感器锯齿上限时仍不能结束",
        )
        self.assertTrue(completion_ready(6, 6, 0, True, True, True, True))
        self.assertTrue(
            completion_ready(0, 6, 67, True, True, True, True, 80),
            "覆盖闭合且地图稳定后，少量墙角锯齿格不应永久阻塞高空补扫",
        )
        self.assertFalse(
            completion_ready(0, 6, 67, True, True, False, True, 80),
            "地图仍增长时不能把真实新前沿误判成传感器残片",
        )

    def test_ground_survey_only_revisits_unknown_bearing_sectors(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        script_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "exploration", "ground_frontier_explorer.py",
        )
        select_headings = load_pure_function(
            script_path, "select_survey_heading_indices"
        )
        gains = [0, 10, 9, 0, 8, 7, 0, 6]
        self.assertEqual(list(range(8)), select_headings(gains, 7, 5, True))
        self.assertEqual([1, 2, 4], select_headings(gains, 7, 3, False))

    def test_ground_goal_commitment_survives_survey_and_scales_with_route(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        script_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "exploration", "ground_frontier_explorer.py",
        )
        timeout = load_pure_function(
            script_path, "committed_goal_timeout_seconds"
        )
        self.assertGreater(timeout(8.0, 0.5, 35.0, 2.6, 10.0, 120.0), 35.0)
        self.assertEqual(120.0, timeout(100.0, 0.5, 35.0, 2.6, 10.0, 120.0))

        with open(script_path, encoding="utf-8") as stream:
            source = stream.read()
        survey_body = source.split("    def survey_command", 1)[1].split(
            "    def heading_clearance", 1
        )[0]
        self.assertNotIn(
            "self.current_goal_world = None",
            survey_body,
            "窄视场环视结束不能清除尚未到达的承诺目标",
        )

        launch_root = ET.parse(
            os.path.join(
                workspace_src, "tabv_autonomous_exploration",
                "launch",
                "tabv_autonomous_exploration.launch",
            )
        ).getroot()
        explorer = launch_root.find("node[@name='ground_frontier_explorer']")
        params = {
            param.attrib["name"]: param.attrib["value"]
            for param in explorer.findall("param")
        }
        self.assertEqual("true", params["hard_goal_commitment"])
        self.assertEqual("true", params["unreachable_frontier_flight_enabled"])
        self.assertGreaterEqual(float(params["goal_timeout"]), 30.0)
        self.assertGreaterEqual(float(params["local_block_replan_delay"]), 0.75)
        self.assertGreaterEqual(
            int(params["completion_max_residual_frontier_cells"]), 67
        )
        self.assertGreaterEqual(float(params["goal_reached_distance"]), 0.40)
        self.assertGreaterEqual(float(params["min_local_target_distance"]), 0.25)
        self.assertGreaterEqual(float(params["in_place_turn_threshold"]), 1.0)
        self.assertGreaterEqual(float(params["curvature_min_speed_scale"]), 0.35)

        controller = launch_root.find("node[@name='terrestrial_aerial_controller']")
        controller_params = {
            param.attrib["name"]: param.attrib["value"]
            for param in controller.findall("param")
        }
        self.assertGreaterEqual(
            float(controller_params["ground_heading_speed_scale"]), 0.40
        )
        self.assertGreaterEqual(
            float(controller_params["ground_heading_stop"]), 1.30
        )
        self.assertAlmostEqual(
            0.28, float(controller_params["floor_clearance"])
        )
        self.assertAlmostEqual(
            0.30, float(controller_params["ceiling_clearance"])
        )
        self.assertGreaterEqual(
            float(controller_params["max_flight_z_speed"]), 0.75
        )
        self.assertGreaterEqual(
            float(controller_params["max_flight_yaw_rate"]), 1.75
        )

        controller_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "control", "terrestrial_aerial_controller.py",
        )
        recovery_speed = load_pure_function(
            controller_path, "clearance_recovery_vertical_speed"
        )
        self.assertAlmostEqual(
            0.34,
            recovery_speed(0.20, 0.28, 0.80, 0.30, 0.34),
            msg="下视 ToF 过近但上方安全时必须主动抬高，不能原地卡死",
        )
        self.assertEqual(
            0.0, recovery_speed(0.20, 0.28, 0.20, 0.30, 0.34)
        )
        self.assertEqual(
            0.0, recovery_speed(0.35, 0.28, 0.80, 0.30, 0.34)
        )
        vertical_velocity = load_pure_function(
            controller_path, "vertical_tracking_velocity"
        )
        self.assertAlmostEqual(
            0.78, vertical_velocity(1.0, 0.78, 1.25, 2.6)
        )
        self.assertAlmostEqual(
            0.26, vertical_velocity(0.10, 0.78, 1.25, 2.6)
        )
        self.assertAlmostEqual(
            -0.26, vertical_velocity(-0.10, 0.78, 1.25, 2.6)
        )

    def test_aerial_rescan_only_contains_missing_heights(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        script_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "exploration", "aerial_viewpoint_tsp_explorer.py",
        )
        pending_altitudes = load_pure_function(
            script_path, "pending_altitude_indices"
        )
        anchor = (10, 20)
        completed = {0: {anchor}, 1: set()}
        self.assertEqual([1], pending_altitudes(anchor, completed, 2))

        missing_tasks = load_pure_function(
            script_path, "missing_scan_anchor_tasks"
        )
        positions = {
            0: {anchor: (1.0, 2.0)},
            1: {anchor: (1.0, 2.0), (30, 40): (3.0, 4.0)},
        }
        tasks = missing_tasks(positions, completed, 2, 3)
        self.assertEqual(2, len(tasks))
        self.assertEqual([1], tasks[0]["altitude_indices"])

        pending_headings = load_pure_function(
            script_path, "pending_heading_indices"
        )
        completed_headings = {1: {anchor: {0, 1, 5}}}
        self.assertEqual(
            [2, 3, 4, 6, 7],
            pending_headings(anchor, 1, completed_headings, 8),
        )
        self.assertEqual(
            [2, 6, 7],
            pending_headings(
                anchor,
                1,
                completed_headings,
                8,
                {2, 6, 7},
            ),
        )

        select_headings = load_pure_function(
            script_path, "select_directional_headings"
        )
        selected, claimed = select_headings(
            [
                {(0, value) for value in range(10)},
                {(0, value) for value in range(5, 15)},
                {(1, value) for value in range(10)},
            ],
            5,
            2,
            0.70,
        )
        self.assertEqual([0, 2], selected)
        self.assertEqual(20, len(claimed))

        adaptive_height = load_pure_function(
            script_path, "adaptive_altitude_task_required"
        )
        self.assertTrue(adaptive_height(100, 90, 0, 0.0, 30, 8, 0.30))
        self.assertTrue(adaptive_height(45, 90, 12, 0.42, 30, 8, 0.30))
        self.assertFalse(adaptive_height(45, 90, 2, 0.10, 30, 8, 0.30))

        preserves_commitment = load_pure_function(
            script_path, "committed_anchor_allows_candidate"
        )
        self.assertTrue(preserves_commitment(None, (3, 4)))
        self.assertTrue(preserves_commitment((3, 4), (3, 4)))
        self.assertFalse(preserves_commitment((3, 4), (9, 9)))

        area_cells = load_pure_function(
            script_path, "physical_area_cell_count"
        )
        self.assertEqual(18, area_cells(0.18, 0.10))
        self.assertEqual(72, area_cells(0.18, 0.05))

    def test_aerial_failure_returns_duplex_manager_to_ground(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        script_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "mission", "hierarchical_exploration_manager.py",
        )
        recovery_phase = load_pure_function(
            script_path, "ground_phase_after_aerial_failure"
        )
        self.assertEqual("floor0_ground", recovery_phase("floor0_aerial"))
        self.assertEqual("floor1_ground", recovery_phase("floor1_aerial"))
        self.assertIsNone(recovery_phase("floor0_ground"))

        authority = load_pure_function(
            script_path, "ground_control_authorized"
        )
        self.assertTrue(authority("floor0_ground", False, False, False))
        self.assertFalse(authority("floor0_ground", True, False, False))
        self.assertFalse(
            authority("floor0_ground", False, False, False, True),
            "跨层事务已提交时不能重新开放一楼前沿控制",
        )
        self.assertFalse(
            authority("transition_to_floor1", False, False, False)
        )
        self.assertFalse(authority("floor1_ground", False, True, False))

        failed = load_pure_function(
            script_path, "is_cross_floor_failure_status"
        )
        self.assertTrue(failed("planning failed: no safe stair transition"))
        self.assertTrue(
            failed(
                "stair approach stalled on ground; keeping candidate for a new viewpoint"
            )
        )
        self.assertTrue(
            failed(
                "no further supported ascent; returned along the fully verified ascent route"
            )
        )
        self.assertFalse(
            failed("supported staged-ascent probe path ready: 8 waypoints")
        )
        route_ready = load_pure_function(
            script_path, "cross_floor_route_ready_status"
        )
        self.assertTrue(
            route_ready(
                "vision-directed committed ascent path ready: 3→9 waypoints"
            ),
            "视觉方向承诺路线必须立即注册为正式跨层执行事务",
        )
        self.assertTrue(
            route_ready(
                "turn-aware committed ascent path ready: 3→9 waypoints"
            ),
            "折返楼梯的局部转向续段也必须保留跨层事务",
        )
        self.assertTrue(
            route_ready(
                "observed terminal landing corridor path ready: 4→12 waypoints"
            )
        )
        self.assertFalse(route_ready("ground-only path ready: 2→5 waypoints"))

        execution_in_progress = load_pure_function(
            script_path, "transition_execution_in_progress"
        )
        self.assertTrue(execution_in_progress(True, False, 0.0, 0.0, 0.30))
        self.assertTrue(execution_in_progress(False, True, 0.0, 0.0, 0.30))
        self.assertTrue(execution_in_progress(False, False, 1.25, 0.0, 0.30))
        self.assertTrue(
            execution_in_progress(
                False, False, 0.0, 0.0, 0.30, True
            ),
            "悬停扫描切换规划线程的瞬间仍属于同一跨层事务",
        )
        self.assertFalse(execution_in_progress(False, False, 0.0, 0.0, 0.30))

        failure_action = load_pure_function(
            script_path, "transition_failure_action"
        )
        self.assertEqual(
            "continue_transition",
            failure_action(
                "floor0_ground",
                True,
                True,
                False,
                True,
                False,
                0.72,
                0.0,
                0.30,
            ),
            "在线路线已经执行时，临时失败文本不能恢复一楼前沿控制",
        )
        self.assertEqual(
            "airborne_retry",
            failure_action(
                "floor0_ground",
                True,
                True,
                False,
                False,
                False,
                0.72,
                0.0,
                0.30,
            ),
            "控制信号短暂下降但机器人已离地时必须保持跨层事务",
        )
        action_args = ("transition_to_floor1", False, True)
        self.assertEqual(
            "confirmation_retry",
            failure_action(*action_args, True, False, False, 0.0, 0.0, 0.30),
            "等待独立视角确认不属于上楼失败",
        )
        self.assertEqual(
            "continue_transition",
            failure_action(*action_args, False, True, False, 1.25, 0.0, 0.30),
            "控制器仍在飞行时不能进入落地失败检查",
        )
        self.assertEqual(
            "continue_transition",
            failure_action(*action_args, False, False, True, 1.25, 0.0, 0.30),
            "续段规划仍活跃时必须保持跨层阶段",
        )
        self.assertEqual(
            "airborne_retry",
            failure_action(*action_args, False, False, False, 1.25, 0.0, 0.30),
            "即使控制信号短暂下降，明显离地时也只能续段重规划",
        )
        self.assertEqual(
            "continue_transition",
            failure_action(
                *action_args,
                False,
                False,
                False,
                0.0,
                0.0,
                0.30,
                True,
            ),
            "显式事务锁必须覆盖 control/planning 话题同时切换的瞬间",
        )
        self.assertEqual(
            "landing_check",
            failure_action(*action_args, False, False, False, 0.0, 0.0, 0.30),
            "真正落回一楼且控制结束后才允许结束跨层任务",
        )

        landed = load_pure_function(
            script_path, "upper_floor_landing_observed"
        )
        self.assertTrue(
            landed(3.0, 0.0, 3.0, [0.193, 0.20, 0.207], 0.15, 0.20, 0.10, 0.08)
        )
        self.assertFalse(
            landed(3.0, 0.0, 3.0, [0.8, 0.82, 0.84], 0.15, 0.20, 0.10, 0.08),
            "仅到达二楼高度但仍悬空时不能切换楼层",
        )
        self.assertFalse(
            landed(2.78, 0.0, 3.0, [0.20] * 3, 0.15, 0.20, 0.10, 0.08),
            "楼梯末段踏步不能冒充二楼地面",
        )
        self.assertFalse(
            landed(3.0, 0.20, 3.0, [0.20] * 3, 0.15, 0.20, 0.10, 0.08),
            "仍在明显升降时不能把瞬时 ToF 命中当成稳定落地",
        )

        planner_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "planning", "cross_floor_route_planner.py",
        )
        upper_support = load_pure_function(
            planner_path, "upper_platform_support_observed"
        )
        self.assertTrue(upper_support(3.02, 3.0, [0.18, 0.20, 0.23], 0.18, 0.40))
        self.assertFalse(
            upper_support(2.65, 3.0, [0.20] * 3, 0.18, 0.40),
            "楼梯中段即使脚下有踏步也不能锁定二楼",
        )
        self.assertFalse(
            upper_support(3.0, 3.0, [0.85, 0.90, 0.95], 0.18, 0.40),
            "到达目标高度但脚下仍悬空时不能禁止返航",
        )
        rescue_allowed = load_pure_function(
            planner_path, "upper_floor_rescue_allowed"
        )
        self.assertTrue(
            rescue_allowed(2.24, 0.0, 3.0, 2, 2, True, 0.80, 0, 5),
            "完成多段真实爬升并接近楼顶后应先保持高度补扫",
        )
        self.assertFalse(
            rescue_allowed(2.10, 0.0, 3.0, 3, 2, True, 0.80, 0, 5),
            "距离楼顶仍远时必须保留安全返航能力",
        )
        self.assertFalse(
            rescue_allowed(2.30, 0.0, 3.0, 1, 2, True, 0.80, 0, 5),
            "第一段试探不能建立楼顶承诺",
        )
        self.assertFalse(
            rescue_allowed(2.30, 0.0, 3.0, 3, 2, False, 0.80, 0, 5),
            "未由实时几何验证的视觉候选不能阻止返航",
        )
        self.assertFalse(
            rescue_allowed(2.30, 0.0, 3.0, 3, 2, True, 0.80, 5, 5),
            "楼顶补扫必须具有有限重试上限",
        )
        probe_radius = load_pure_function(
            planner_path, "terminal_probe_search_radius"
        )
        self.assertAlmostEqual(1.35, probe_radius(1.35, 3.20, False))
        self.assertAlmostEqual(
            3.20,
            probe_radius(1.35, 3.20, True),
            msg="U形楼梯平台位于侧后方时，楼顶承诺区必须同步扩大前置候选半径",
        )
        interior_support = load_pure_function(
            planner_path, "landing_support_patch_is_interior"
        )
        centered_patch = [
            (x, y, 3.0)
            for x in (-0.30, -0.20, -0.10, 0.10, 0.20, 0.30)
            for y in (-0.30, -0.20, -0.10, 0.10, 0.20, 0.30)
        ]
        self.assertTrue(
            interior_support(centered_patch, 0.0, 0.0, 32, 4, 6, 0.08)
        )
        one_sided_edge = [
            (-0.10 - 0.02 * index, -0.30 + 0.02 * (index % 30), 3.0)
            for index in range(60)
        ]
        self.assertFalse(
            interior_support(one_sided_edge, 0.0, 0.0, 32, 4, 6, 0.08),
            "楼板边缘即使点数很多，也不能冒充平台内部落点",
        )
        direction_allowed = load_pure_function(
            planner_path, "visual_direction_commitment_allowed"
        )
        self.assertTrue(direction_allowed(True, True, 1, 2))
        self.assertFalse(
            direction_allowed(True, True, 2, 2),
            "完成折返所需的多段爬升后，不能继续使用入口视觉方向",
        )

    def test_stable_floor_map_defers_stair_validation_until_aerial_completion(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        script_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "mission", "hierarchical_exploration_manager.py",
        )
        ready = load_pure_function(script_path, "online_transition_ready")
        thresholds = (75.0, 2800, 6.0, 1.5, 180, 28.0, 2)
        stable_map = {
            "runtime_s": 120.0,
            "known_cells": 3600,
            "known_area_m2": 36.0,
            "survey_sites": 3,
            "stable_s": 12.0,
            "interior_unknown": 520,
            "interior_unknown_target": 400,
            "coverage_closed": False,
        }
        self.assertTrue(ready(stable_map, *thresholds))
        self.assertFalse(
            ready(dict(stable_map, runtime_s=40.0), *thresholds),
            "地图尚未积累足够时间时不能抢跑上楼",
        )
        self.assertFalse(
            ready(dict(stable_map, interior_unknown=900), *thresholds),
            "一楼仍有大片内部空洞时不能提前结束探索",
        )
        self.assertFalse(
            ready(dict(stable_map, survey_sites=1), *thresholds),
            "窄视场传感器没有完成足够环视位置时不能只凭面积上楼",
        )

        launch_root = ET.parse(
            os.path.join(
                workspace_src, "tabv_autonomous_exploration",
                "launch",
                "tabv_autonomous_exploration.launch",
            )
        ).getroot()
        manager = launch_root.find("node[@name='hierarchical_exploration_manager']")
        params = {
            param.attrib["name"]: param.attrib["value"]
            for param in manager.findall("param")
        }
        self.assertEqual("false", params["online_transition_enabled"])
        self.assertEqual(
            "true", params["defer_stair_validation_until_aerial_complete"]
        )
        self.assertEqual("/semantic/stair_hint", params["raw_stair_hint_topic"])
        self.assertEqual(
            "/duplex_mapping/registered_stair_hint",
            params["registered_stair_hint_topic"],
        )
        self.assertLessEqual(
            float(params["online_transition_retry_seconds"]), 30.0
        )
        self.assertGreaterEqual(
            int(params["transition_candidate_retry_limit"]), 3
        )
        self.assertLessEqual(
            float(params["transition_candidate_retry_delay_seconds"]), 3.0
        )
        self.assertLessEqual(
            float(params["online_transition_confirmation_retry_seconds"]), 3.0
        )
        self.assertGreaterEqual(
            float(params["online_transition_confirmation_window_seconds"]),
            3.0
            * float(params["online_transition_confirmation_retry_seconds"]),
        )
        self.assertGreaterEqual(
            float(params["transition_landing_confirmation_window_seconds"]),
            2.0,
        )
        self.assertGreaterEqual(
            int(params["transition_landing_confirmation_samples"]), 2
        )
        self.assertAlmostEqual(
            0.20, float(params["transition_landing_expected_down_range"])
        )
        self.assertLessEqual(float(params["transition_landing_max_vertical_speed"]), 0.18)
        self.assertGreaterEqual(
            float(params["transition_landing_confirmation_window_seconds"]), 8.0
        )

        merge_hint = load_pure_function(
            script_path, "merge_registered_stair_hint"
        )
        merged = merge_hint(
            [],
            {
                "x": 1.0,
                "y": 2.0,
                "z": 0.4,
                "confidence": 0.70,
                "approach_direction_x": 1.0,
                "approach_direction_y": 0.0,
            },
            0.8,
            6,
        )
        merged = merge_hint(
            merged,
            {
                "x": 1.2,
                "y": 2.0,
                "z": 0.5,
                "confidence": 0.80,
                "approach_direction_x": math.cos(0.10),
                "approach_direction_y": math.sin(0.10),
            },
            0.8,
            6,
        )
        self.assertEqual(1, len(merged))
        self.assertEqual(2, merged[0]["observations"])
        self.assertAlmostEqual(0.80, merged[0]["confidence"])
        self.assertAlmostEqual(0.05, merged[0]["approach_yaw"], places=2)

    def test_launch_limits_aerial_scanning_to_one_local_rescan(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        launch_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "launch",
            "tabv_autonomous_exploration.launch",
        )
        launch_root = ET.parse(launch_path).getroot()
        aerial_node = launch_root.find("node[@name='aerial_viewpoint_tsp_explorer']")
        self.assertIsNotNone(aerial_node)
        params = {
            param.attrib["name"]: param.attrib["value"]
            for param in aerial_node.findall("param")
        }
        self.assertEqual("8", params["scan_headings"])
        altitudes = yaml.safe_load(
            aerial_node.find("rosparam[@param='flight_altitudes']").text
        )
        self.assertEqual([0.85, 1.45], altitudes)
        self.assertEqual("1", params["scan_anchor_stride"])
        self.assertEqual("true", params["directional_gain_enabled"])
        self.assertAlmostEqual(
            math.radians(60.0),
            float(params["directional_horizontal_fov"]),
            places=5,
        )
        self.assertLessEqual(
            int(params["directional_maximum_headings_per_anchor"]), 3
        )
        self.assertLessEqual(
            int(params["directional_maximum_candidates"]), 320
        )
        self.assertLessEqual(
            float(params["directional_maximum_overlap_ratio"]), 0.70
        )
        self.assertGreaterEqual(
            float(params["directional_minimum_route_area"]),
            float(params["directional_minimum_new_area"]),
        )
        self.assertEqual("true", params["adaptive_altitude_enabled"])
        self.assertGreater(
            float(params["adaptive_altitude_strong_gain_area"]),
            float(params["adaptive_altitude_minimum_gain_area"]),
        )
        self.assertGreaterEqual(
            int(params["task_commitment_blocked_limit"]), 3
        )
        self.assertLessEqual(float(params["dwell_time"]), 0.35)
        self.assertEqual("2", params["maximum_coverage_passes"])
        self.assertLessEqual(int(params["maximum_local_rescan_anchors"]), 3)
        self.assertGreaterEqual(int(params["minimum_tsp_scan_anchors"]), 3)
        self.assertGreaterEqual(int(params["maximum_route_rebuilds"]), 3)

        wait_before_return = load_pure_function(
            os.path.join(
                workspace_src, "tabv_autonomous_exploration",
                "scripts", "exploration", "aerial_viewpoint_tsp_explorer.py",
            ),
            "aerial_return_should_wait",
        )
        self.assertTrue(wait_before_return(False, False, 0, 3))
        self.assertFalse(wait_before_return(True, True, 0, 3))
        self.assertFalse(wait_before_return(False, False, 3, 3))

        required_anchors = load_pure_function(
            os.path.join(
                workspace_src, "tabv_autonomous_exploration",
                "scripts", "exploration", "aerial_viewpoint_tsp_explorer.py",
            ),
            "required_distinct_tsp_anchors",
        )
        self.assertEqual(3, required_anchors(3, 0))
        self.assertEqual(1, required_anchors(3, 1))
        self.assertEqual(1, required_anchors(3, 2))

    def test_launch_uses_faster_but_bounded_mapping_speeds(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        launch_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "launch",
            "tabv_autonomous_exploration.launch",
        )
        launch_root = ET.parse(launch_path).getroot()

        def params_for(node_name):
            node = launch_root.find("node[@name='{}']".format(node_name))
            self.assertIsNotNone(node)
            return {
                param.attrib["name"]: param.attrib["value"]
                for param in node.findall("param")
            }

        controller = params_for("terrestrial_aerial_controller")
        explorer = params_for("ground_frontier_explorer")
        aerial = params_for("aerial_viewpoint_tsp_explorer")
        planner = params_for("cross_floor_route_planner")
        self.assertAlmostEqual(1.10, float(controller["max_ground_speed"]))
        self.assertAlmostEqual(1.80, float(controller["max_flight_xy_speed"]))
        self.assertGreaterEqual(float(controller["floor_clearance"]), 0.28)
        self.assertGreaterEqual(float(explorer["cruise_speed"]), 0.75)
        self.assertGreaterEqual(float(explorer["survey_turn_speed"]), 0.80)
        self.assertLessEqual(
            float(explorer["survey_heading_dwell_seconds"]), 0.22
        )
        self.assertAlmostEqual(1.20, float(aerial["mapping_flight_speed"]))
        self.assertAlmostEqual(1.10, float(planner["ground_speed"]))
        self.assertAlmostEqual(1.80, float(planner["flight_speed"]))

    def test_transition_launch_contains_no_stair_coordinate_prior(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        scene_package = os.path.join(workspace_src, "tabv_autonomous_exploration")
        launch_root = ET.parse(
            os.path.join(scene_package, "launch", "tabv_autonomous_exploration.launch")
        ).getroot()
        planner = launch_root.find("node[@name='cross_floor_route_planner']")
        self.assertIsNotNone(planner)
        params = {
            param.attrib["name"]: param.attrib["value"]
            for param in planner.findall("param")
        }
        all_param_names = set(params)
        all_param_names.update(
            param.attrib.get("param")
            for param in planner.findall("rosparam")
            if param.attrib.get("param")
        )
        for forbidden in (
            "stair_lower",
            "stair_upper",
            "stair_corridor_up",
            "allow_stair_prior_fallback",
            "trust_evidence_validated_stair_prior",
        ):
            self.assertNotIn(forbidden, all_param_names)
        self.assertEqual("true", params["transition_corridor_enabled"])
        self.assertEqual("false", params["vertical_shaft_transition_enabled"])
        self.assertGreaterEqual(
            int(params["transition_candidate_confirmation_count"]), 3
        )
        self.assertLessEqual(
            float(params["transition_candidate_confirmation_radius"]), 0.60
        )
        self.assertGreaterEqual(
            float(params["transition_candidate_min_viewpoint_translation"]),
            0.60,
        )
        self.assertGreaterEqual(
            float(params["transition_candidate_min_viewpoint_yaw"]), 0.50
        )
        self.assertLessEqual(
            float(params["transition_corridor_resolution"]), 0.24
        )
        self.assertEqual("true", params["transition_probe_enabled"])
        self.assertLess(
            float(params["stair_probe_cross_source_blacklist_radius"]),
            float(params["stair_probe_blacklist_radius"]),
        )
        self.assertGreaterEqual(
            int(params["transition_probe_max_stages"]), 7
        )
        self.assertGreater(
            float(params["transition_probe_dwell_seconds"]), 0.0
        )
        self.assertGreaterEqual(
            float(params["transition_probe_dwell_seconds"]), 4.4
        )
        self.assertLessEqual(
            float(params["transition_probe_dwell_seconds"]), 5.0
        )
        self.assertAlmostEqual(
            float(params["transition_probe_dwell_seconds"]),
            float(params["transition_probe_retry_dwell_seconds"]),
        )
        self.assertGreaterEqual(
            int(params["transition_probe_no_progress_replans"]), 3
        )
        self.assertGreaterEqual(
            int(params["transition_stall_local_replan_limit"]), 2
        )
        self.assertLessEqual(
            float(params["transition_stall_timeout"]), 8.0
        )
        self.assertGreaterEqual(
            int(params["transition_probe_profile_min_cells"]), 12
        )
        self.assertGreaterEqual(
            int(params["transition_probe_profile_min_levels"]), 5
        )
        self.assertGreaterEqual(
            float(params["transition_probe_profile_min_span"]), 0.38
        )
        self.assertLessEqual(
            float(params["transition_probe_profile_max_residual"]), 0.10
        )
        self.assertGreaterEqual(
            int(params["transition_probe_profile_min_longitudinal_bins"]), 5
        )
        self.assertGreaterEqual(
            int(params["transition_probe_profile_min_well_supported_levels"]), 4
        )
        self.assertLessEqual(
            float(params["transition_probe_profile_max_height_level_fraction"]),
            0.55,
        )
        self.assertGreaterEqual(
            float(params["transition_probe_profile_min_height_level_entropy"]),
            0.68,
        )
        self.assertEqual(
            "true", params["transition_probe_linear_profile_enabled"]
        )
        self.assertGreaterEqual(
            int(params["transition_probe_linear_profile_min_cells"]), 6
        )
        self.assertGreaterEqual(
            float(params["transition_probe_linear_profile_min_span"]), 0.50
        )
        self.assertLessEqual(
            float(
                params[
                    "transition_probe_linear_profile_max_width_stddev"
                ]
            ),
            0.16,
        )
        self.assertGreaterEqual(
            float(
                params[
                    "transition_probe_linear_profile_min_longitudinal_extent"
                ]
            ),
            0.95,
        )
        self.assertLessEqual(int(params["transition_corridor_max_expansions"]), 30000)
        self.assertLessEqual(int(params["max_expansions"]), 60000)
        self.assertAlmostEqual(12.0, float(params["planning_timeout_seconds"]))

        deadline_exceeded = load_pure_function(
            os.path.join(scene_package, "scripts", "planning", "cross_floor_route_planner.py"),
            "planning_deadline_exceeded",
        )
        self.assertFalse(deadline_exceeded(10.0, 21.9, 12.0))
        self.assertTrue(deadline_exceeded(10.0, 22.0, 12.0))

        independent_observation = load_pure_function(
            os.path.join(scene_package, "scripts", "planning", "cross_floor_route_planner.py"),
            "independent_candidate_observation",
        )
        confirmation_requirement = load_pure_function(
            os.path.join(scene_package, "scripts", "planning", "cross_floor_route_planner.py"),
            "transition_confirmation_requirement",
        )
        aggressive_confirmation_requirement = load_pure_function(
            os.path.join(scene_package, "scripts", "planning", "cross_floor_route_planner.py"),
            "aggressive_visual_transition_confirmation_requirement",
        )
        directional_probe_rewards = load_pure_function(
            os.path.join(scene_package, "scripts", "planning", "cross_floor_route_planner.py"),
            "directional_stair_probe_rewards",
        )
        turn_aware_rewards = load_pure_function(
            os.path.join(scene_package, "scripts", "planning", "cross_floor_route_planner.py"),
            "turn_aware_supported_ascent_rewards",
        )
        candidate_ready = load_pure_function(
            os.path.join(scene_package, "scripts", "planning", "cross_floor_route_planner.py"),
            "transition_candidate_ready",
        )
        reject_without_visual = load_pure_function(
            os.path.join(scene_package, "scripts", "planning", "cross_floor_route_planner.py"),
            "transition_candidate_should_reject_without_visual",
        )
        visual_rejection_requirement = load_pure_function(
            os.path.join(scene_package, "scripts", "planning", "cross_floor_route_planner.py"),
            "transition_visual_rejection_requirement",
        )
        blacklist_applies = load_pure_function(
            os.path.join(scene_package, "scripts", "planning", "cross_floor_route_planner.py"),
            "stair_blacklist_applies",
        )
        matching_cluster = load_pure_function(
            os.path.join(scene_package, "scripts", "planning", "cross_floor_route_planner.py"),
            "matching_transition_candidate_cluster",
        )
        self.assertEqual(2, confirmation_requirement(3, True, 2, False))
        self.assertEqual(
            3,
            confirmation_requirement(3, True, 2, True),
            "窄条带几何不能因为单帧视觉命中而减少独立视角数量",
        )
        self.assertEqual(
            1,
            aggressive_confirmation_requirement(
                2, True, 0.84, 0.75, False, 1, 2
            ),
            "高置信度视觉与严格 ToF 上升剖面一致时应立即提交起飞",
        )
        self.assertEqual(
            2,
            aggressive_confirmation_requirement(
                3, True, 0.84, 0.75, True, 1, 2
            ),
            "稀疏线性 ToF 剖面仍需第二个独立视角",
        )
        self.assertEqual(
            3,
            aggressive_confirmation_requirement(
                3, True, 0.60, 0.75, True, 1, 2
            ),
            "普通置信度不能绕过原有完整确认",
        )
        self.assertEqual(
            3,
            aggressive_confirmation_requirement(
                3, False, 0.95, 0.75, False, 1, 2
            ),
            "没有视觉与 ToF 联合确认时不能进入快速通道",
        )
        directional_rewards = directional_probe_rewards(
            {(15, 10, 14), (5, 10, 14), (15, 18, 14)},
            (-1.0, -1.0, -1.0),
            0.10,
            (0.0, 0.0, 0.0, 0.0),
            0.0,
            0.12,
            0.78,
            0.42,
            0.16,
            0.56,
            0.46,
            0.38,
        )
        self.assertIn(
            (15, 10, 14),
            directional_rewards,
            "视觉方向承诺应选择前方且更高的已观测自由体素",
        )
        self.assertNotIn((5, 10, 14), directional_rewards)
        self.assertNotIn((15, 18, 14), directional_rewards)
        folded_stair_rewards = turn_aware_rewards(
            {
                # 入口方向反向约 1.25m、且继续升高的第二跑真实支撑。
                (3, 0, 21): 1.72,
                # 高度没有增加，不能因为离得近而被选中。
                (9, 0, 16): 1.62,
                # 距离局部悬停点过远，不能追逐房间内家具支撑。
                (35, 0, 21): 1.75,
            },
            (0.0, 0.0, 0.0),
            0.10,
            (1.60, 0.05, 1.60, 0.0),
            0.10,
            1.65,
            0.16,
            0.78,
            1.05,
            0.46,
            -0.12,
        )
        self.assertIn(
            (3, 0, 21),
            folded_stair_rewards,
            "完成多段真实爬升后，应能选择与入口方向相反的折返楼梯支撑",
        )
        self.assertNotIn((9, 0, 16), folded_stair_rewards)
        self.assertNotIn((35, 0, 21), folded_stair_rewards)
        self.assertFalse(candidate_ready(3, 3, False, True))
        self.assertTrue(candidate_ready(3, 3, True, True))
        self.assertFalse(candidate_ready(2, 3, True, True))
        self.assertTrue(candidate_ready(3, 3, False, False))
        self.assertFalse(reject_without_visual(5, 6, False, True))
        self.assertTrue(reject_without_visual(6, 6, False, True))
        self.assertFalse(
            reject_without_visual(8, 6, True, True),
            "曾被 NanoDet 确认的楼梯不能因观察次数多而被排除",
        )
        self.assertFalse(reject_without_visual(8, 6, False, False))
        self.assertEqual(
            4,
            visual_rejection_requirement(
                6, 4, "observed_free_voxel_corridor", False
            ),
            "严格三维走廊必须在窄视场转离候选前及时接受视觉否决",
        )
        self.assertEqual(
            4,
            visual_rejection_requirement(
                6, 4, "observed_supported_ascent_probe", True
            ),
        )
        self.assertEqual(
            6,
            visual_rejection_requirement(
                6, 4, "observed_supported_ascent_probe", False
            ),
            "真实分段 ToF 支撑候选仍应保留完整视觉否决门槛",
        )
        self.assertTrue(
            blacklist_applies(
                "vertical_shaft", "vertical_shaft", 1.0, 1.35, 0.30
            ),
            "同一种竖井假候选必须继续受到完整黑名单半径约束",
        )
        self.assertFalse(
            blacklist_applies(
                "vertical_shaft",
                "observed_supported_ascent_probe",
                0.40,
                1.35,
                0.30,
            ),
            "竖井否决不能删除附近由实时 ToF 支撑的分段爬升候选",
        )
        self.assertFalse(
            blacklist_applies(
                "observed_free_voxel_corridor",
                "observed_supported_ascent_probe",
                0.40,
                1.35,
                0.30,
            ),
            "严格三维走廊否决也不能覆盖附近的分段 ToF 支撑候选",
        )
        self.assertTrue(
            blacklist_applies(
                "observed_supported_ascent_probe",
                "observed_supported_ascent_probe",
                0.40,
                1.35,
                0.30,
            ),
            "同一个 ToF 支撑候选重复失败后仍应正常屏蔽",
        )
        self.assertTrue(
            blacklist_applies(
                "observed_free_voxel_corridor",
                "observed_supported_ascent_probe",
                0.20,
                1.35,
                0.30,
            ),
            "不同证据链中近乎重合的抖动候选不应立即重新出现",
        )
        clusters = [
            {"source": "observed_supported_ascent_probe", "x": 7.6, "y": -0.1},
            {"source": "observed_supported_ascent_probe", "x": 2.0, "y": 1.0},
        ]
        self.assertEqual(
            0,
            matching_cluster(
                clusters,
                "observed_supported_ascent_probe",
                7.55,
                -0.12,
                0.55,
            ),
            "真实楼梯短暂让位给其他候选后，必须回到原观察簇继续累计",
        )
        self.assertEqual(
            1,
            matching_cluster(
                clusters,
                "observed_supported_ascent_probe",
                2.1,
                1.0,
                0.55,
            ),
        )
        self.assertEqual(
            "$(arg enable_semantic_perception)",
            params["transition_candidate_require_visual_confirmation"],
        )
        self.assertGreaterEqual(
            int(params["transition_candidate_visual_rejection_count"]), 6
        )
        self.assertFalse(
            independent_observation((0.0, 0.0, 0.0), (0.1, 0.1, 0.1), 0.65, 0.55)
        )
        self.assertTrue(
            independent_observation((0.0, 0.0, 0.0), (0.65, 0.0, 0.0), 0.65, 0.55)
        )
        self.assertTrue(
            independent_observation((0.0, 0.0, 0.0), (0.0, 0.0, 0.55), 0.65, 0.55)
        )
        # 跨越 -pi/pi 时必须使用最短角差，不能把很小的转角误算成独立视角。
        self.assertFalse(
            independent_observation((0.0, 0.0, 3.0), (0.0, 0.0, -3.0), 0.65, 0.55)
        )

    def test_observed_voxel_search_finds_u_shaped_cross_floor_corridor(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        module_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "src",
            "tabv_autonomous_exploration",
            "observed_transition_corridor.py",
        )
        corridor = load_module(module_path, "observed_transition_corridor_test")
        traversable = {
            (0, 0, 0),
            (0, 1, 0),
            (0, 2, 0),
            (0, 2, 1),
            (1, 2, 1),
            (2, 2, 1),
            (2, 1, 1),
            (2, 0, 1),
            (2, 0, 2),
            (2, 0, 3),
        }
        path, source, goal, _, expansions = corridor.search_observed_corridor(
            traversable,
            {(0, 0, 0): 0.0},
            {(2, 0, 3)},
            0.24,
            100,
        )
        self.assertEqual((0, 0, 0), source)
        self.assertEqual((2, 0, 3), goal)
        self.assertIn((0, 2, 1), path)
        self.assertIn((2, 2, 1), path)
        self.assertLessEqual(expansions, len(traversable))

        def cancel_search():
            raise RuntimeError("cancelled")

        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            corridor.search_observed_corridor(
                traversable,
                {(0, 0, 0): 0.0},
                {(2, 0, 3)},
                0.24,
                100,
                abort_check=cancel_search,
            )

        stairlike_path = [
            (0, 0, 0),
            (1, 0, 0),
            (1, 0, 1),
            (2, 0, 1),
            (2, 1, 1),
            (2, 1, 2),
            (3, 1, 2),
            (3, 1, 3),
            (4, 1, 3),
            (4, 2, 3),
            (4, 2, 4),
            (5, 2, 4),
        ]
        accepted = corridor.stairlike_corridor_profile(
            stairlike_path,
            0.25,
            minimum_horizontal_travel=1.20,
            minimum_horizontal_extent=0.80,
            minimum_horizontal_levels=4,
            maximum_vertical_run=0.90,
        )
        self.assertTrue(accepted["accepted"])
        vertical_shaft = [(0, 0, z_index) for z_index in range(13)]
        rejected = corridor.stairlike_corridor_profile(
            vertical_shaft,
            0.25,
            minimum_horizontal_travel=1.20,
            minimum_horizontal_extent=0.80,
            minimum_horizontal_levels=4,
            maximum_vertical_run=0.90,
        )
        self.assertFalse(rejected["accepted"])

    def test_unknown_map_cell_does_not_cancel_committed_path(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        script_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "exploration", "ground_frontier_explorer.py",
        )
        blocked = load_pure_function(script_path, "path_cell_is_blocked")
        self.assertFalse(blocked(-1, 60))
        self.assertFalse(blocked(25, 60))
        self.assertTrue(blocked(60, 60))

        launch_root = ET.parse(
            os.path.join(
                workspace_src, "tabv_autonomous_exploration",
                "launch",
                "tabv_autonomous_exploration.launch",
            )
        ).getroot()
        explorer = launch_root.find("node[@name='ground_frontier_explorer']")
        params = {
            param.attrib["name"]: param.attrib["value"]
            for param in explorer.findall("param")
        }
        self.assertEqual("true", params["cmd_smoothing_enabled"])
        self.assertEqual(
            "/active_slam/control_enabled",
            params["ground_control_authority_topic"],
        )

    def test_supported_probe_ignores_plain_floor_and_prefers_higher_step(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        module_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "src",
            "tabv_autonomous_exploration",
            "observed_transition_corridor.py",
        )
        corridor = load_module(module_path, "transition_probe_test")
        traversable = {
            (0, 0, 2),
            (1, 0, 2),
            (2, 0, 2),
            (2, 0, 3),
            (3, 0, 3),
            (3, 0, 4),
        }
        occupied = [
            (0.125, 0.125, 0.0),
            (0.625, 0.125, 0.30),
            (0.875, 0.125, 0.55),
        ]
        goals = corridor.supported_probe_goals(
            traversable,
            occupied,
            (0.0, 0.0, 0.0),
            0.25,
            0.0,
            0.35,
            minimum_surface_rise=0.16,
            minimum_support_drop=0.25,
            maximum_support_drop=0.75,
            support_radius=0.18,
            minimum_vertical_gain=0.20,
            maximum_vertical_gain=0.90,
        )
        self.assertNotIn((0, 0, 2), goals)
        self.assertIn((2, 0, 3), goals)
        self.assertIn((3, 0, 4), goals)

        path, _, selected, _, _ = corridor.search_best_observed_probe(
            traversable,
            {(0, 0, 2): 0.0},
            {
                (2, 0, 3): goals[(2, 0, 3)],
                (3, 0, 4): goals[(3, 0, 4)],
            },
            0.25,
            100,
            path_cost_weight=0.04,
        )
        self.assertEqual((3, 0, 4), selected)
        self.assertEqual((0, 0, 2), path[0])

        low_ceiling_graph = {
            (0, 0, 0),
            (0, 0, 1),
            (1, 0, 0),
            (1, 0, 1),
            (2, 0, 0),
            (2, 0, 1),
        }
        escaped_path, _, _, _, _ = corridor.search_best_observed_probe(
            low_ceiling_graph,
            {(0, 0, 0): 0.0},
            {(2, 0, 1): 1.0},
            0.25,
            100,
            minimum_horizontal_before_ascent=0.50,
        )
        self.assertEqual(
            [(0, 0, 0), (1, 0, 0), (2, 0, 0)],
            escaped_path[:3],
        )

        def cancel_probe():
            raise RuntimeError("cancelled")

        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            corridor.search_best_observed_probe(
                traversable,
                {(0, 0, 2): 0.0},
                {(3, 0, 4): goals[(3, 0, 4)]},
                0.25,
                100,
                abort_check=cancel_probe,
            )

    def test_ascent_profile_rejects_flat_furniture_and_narrow_wall(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        module_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "src",
            "tabv_autonomous_exploration",
            "observed_transition_corridor.py",
        )
        corridor = load_module(module_path, "transition_profile_test")
        real_stair_distribution = (
            [0.30] * 2
            + [0.40] * 7
            + [0.60] * 2
            + [0.80] * 3
            + [0.90] * 6
        )
        false_platform_distribution = (
            [0.20]
            + [0.30] * 2
            + [0.40] * 14
            + [0.60] * 3
            + [0.90] * 31
        )
        self.assertTrue(
            corridor.stairlike_height_level_distribution(
                real_stair_distribution
            )["accepted"]
        )
        self.assertFalse(
            corridor.stairlike_height_level_distribution(
                false_platform_distribution
            )["accepted"]
        )
        stair_goals = {
            (x_index, y_index, 3 + y_index): 0.20 + 0.10 * y_index
            for x_index in range(3)
            for y_index in range(5)
        }
        stair_scores = corridor.coherent_ascent_profile_scores(
            stair_goals,
            (0.0, 0.0, 0.0),
            0.25,
            neighborhood_radius=1.20,
            minimum_cells=8,
            minimum_levels=4,
            minimum_transverse_stddev=0.18,
        )
        self.assertTrue(stair_scores)

        flat_table = {key: 0.70 for key in stair_goals}
        self.assertFalse(
            corridor.coherent_ascent_profile_scores(
                flat_table,
                (0.0, 0.0, 0.0),
                0.25,
                neighborhood_radius=1.20,
                minimum_cells=8,
                minimum_levels=4,
                minimum_transverse_stddev=0.18,
            )
        )
        fragmented_surface_heights = [0.20, 0.42, 0.30, 0.58, 0.46, 0.74]
        fragmented_surface = {
            (x_index, y_index, 3 + y_index): support_z
            for x_index in range(4)
            for y_index, support_z in enumerate(fragmented_surface_heights)
        }
        self.assertFalse(
            corridor.coherent_ascent_profile_scores(
                fragmented_surface,
                (0.0, 0.0, 0.0),
                0.25,
                neighborhood_radius=1.50,
                minimum_cells=12,
                minimum_levels=5,
                minimum_height_span=0.40,
                maximum_residual=0.14,
                minimum_transverse_stddev=0.22,
                minimum_longitudinal_extent=0.85,
                minimum_longitudinal_bins=5,
                minimum_samples_per_longitudinal_bin=2,
                maximum_height_reversal=0.07,
            )
        )
        narrow_wall = {
            (0, y_index, 3 + y_index): 0.20 + 0.10 * y_index
            for y_index in range(8)
        }
        self.assertFalse(
            corridor.coherent_ascent_profile_scores(
                narrow_wall,
                (0.0, 0.0, 0.0),
                0.25,
                neighborhood_radius=1.50,
                minimum_cells=6,
                minimum_levels=4,
                minimum_transverse_stddev=0.18,
            )
        )

    def test_linear_ascent_profile_recovers_sparse_tof_stair_strip(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        module_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "src",
            "tabv_autonomous_exploration",
            "observed_transition_corridor.py",
        )
        corridor = load_module(module_path, "linear_transition_profile_test")
        # 形状来自 30x40、60° ToF 的离线诊断：楼梯纵向连续，但横向只有
        # 一到两列体素，严格二维平面拟合会因宽度不足而拒绝。
        sparse_stair = {
            (1, 0, 3): 0.25,
            (1, 1, 4): 0.45,
            (1, 2, 4): 0.55,
            (1, 3, 5): 0.75,
            (0, 4, 5): 0.85,
            (1, 4, 5): 0.75,
            (0, 5, 5): 0.85,
            (1, 5, 5): 0.85,
        }
        sparse_scores = corridor.coherent_linear_ascent_profile_scores(
            sparse_stair,
            (0.0, 0.0, 0.0),
            0.24,
        )
        self.assertTrue(sparse_scores)

        # 宽家具面即使整体有高度梯度，也不属于窄视场回退的适用对象。
        broad_surface = {
            (x_index, y_index, 3 + y_index): 0.20 + 0.10 * y_index
            for x_index in range(4)
            for y_index in range(6)
        }
        self.assertFalse(
            corridor.coherent_linear_ascent_profile_scores(
                broad_surface,
                (0.0, 0.0, 0.0),
                0.24,
            )
        )

        fragmented_strip = {
            (1, y_index, 3 + y_index): support_z
            for y_index, support_z in enumerate(
                [0.25, 0.55, 0.35, 0.75, 0.45, 0.85]
            )
        }
        self.assertFalse(
            corridor.coherent_linear_ascent_profile_scores(
                fragmented_strip,
                (0.0, 0.0, 0.0),
                0.24,
            )
        )

    def test_terminal_ascent_uses_only_local_higher_support_cluster(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        module_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "src",
            "tabv_autonomous_exploration",
            "observed_transition_corridor.py",
        )
        corridor = load_module(module_path, "terminal_transition_probe_test")
        origin = (0.0, -2.0, 0.0)
        resolution = 0.24
        current_pose = (3.0, -0.68, 2.46)
        # 目标体素中心高度为 3.0 m，局部六列支撑均高于上一段；这模拟楼梯
        # 顶部只剩少量台阶、无法再凑出 0.5 m 完整剖面的真实末段。
        local_tail = {
            (x_index, y_index, 12): 2.35 + 0.10 * (x_index - 12)
            for x_index in range(12, 15)
            for y_index in range(5, 7)
        }
        accepted = corridor.terminal_ascent_probe_scores(
            local_tail,
            origin,
            resolution,
            current_pose,
            previous_support_z=2.10,
            upper_floor_z=3.0,
        )
        self.assertTrue(accepted)

        isolated = {(12, 5, 12): 2.45}
        self.assertFalse(
            corridor.terminal_ascent_probe_scores(
                isolated,
                origin,
                resolution,
                current_pose,
                previous_support_z=2.10,
                upper_floor_z=3.0,
            )
        )
        distant_tail = {
            (x_index, y_index, 12): 2.45
            for x_index in range(20, 23)
            for y_index in range(5, 7)
        }
        self.assertFalse(
            corridor.terminal_ascent_probe_scores(
                distant_tail,
                origin,
                resolution,
                current_pose,
                previous_support_z=2.10,
                upper_floor_z=3.0,
            )
        )
        no_support_gain = {key: 2.12 for key in local_tail}
        self.assertFalse(
            corridor.terminal_ascent_probe_scores(
                no_support_gain,
                origin,
                resolution,
                current_pose,
                previous_support_z=2.10,
                upper_floor_z=3.0,
            )
        )

        launch_root = ET.parse(
            os.path.join(
                workspace_src, "tabv_autonomous_exploration",
                "launch",
                "tabv_autonomous_exploration.launch",
            )
        ).getroot()
        planner = launch_root.find("node[@name='cross_floor_route_planner']")
        params = {
            param.attrib["name"]: param.attrib["value"]
            for param in planner.findall("param")
        }
        self.assertEqual("2", params["transition_terminal_min_probe_stages"])
        self.assertAlmostEqual(
            0.70, float(params["transition_terminal_max_floor_gap"])
        )
        self.assertAlmostEqual(
            1.35, float(params["transition_terminal_probe_radius"])
        )
        self.assertAlmostEqual(
            1.80, float(params["transition_terminal_landing_radius"])
        )
        self.assertAlmostEqual(
            0.48, float(params["transition_ceiling_escape_min_horizontal"])
        )
        self.assertAlmostEqual(
            0.30,
            float(params["transition_terminal_hover_climb_clearance"]),
        )
        self.assertAlmostEqual(
            0.90,
            float(params["transition_terminal_hover_climb_max_horizontal"]),
        )

        planner_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "planning", "cross_floor_route_planner.py",
        )
        with open(planner_path, encoding="utf-8") as stream:
            planner_source = stream.read()
        self.assertIn("terminal_continuation", planner_source)
        self.assertIn("observed_terminal_landing_corridor", planner_source)

    def test_terminal_landing_approach_climbs_before_crossing_floor_edge(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        planner_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "planning", "cross_floor_route_planner.py",
        )
        adjust = load_pure_function(
            planner_path, "raise_observed_ascent_approaches"
        )
        raise_from_hover = load_pure_function(
            planner_path, "raise_terminal_clearance_from_verified_hover"
        )
        blocked_lip_path = [
            (6.72, 0.62, 2.70),
            (6.47, 0.62, 2.70),
            (6.47, 0.62, 3.00),
        ]
        adjusted, levels, changed = adjust(
            blocked_lip_path,
            [1, 1, -1],
            "observed_terminal_landing_corridor",
        )
        self.assertTrue(changed)
        self.assertEqual([1, 1, -1], levels)
        self.assertEqual((6.47, 0.62, 3.00), adjusted[-2])
        self.assertEqual(blocked_lip_path[-1], adjusted[-1])

        # 真实失败录包中，上升点位于终点之前，最后一段反而从走廊高点下降落地。
        recorded_terminal_path = [
            (6.879, 0.50, 2.601),
            (6.88, 0.38, 2.70),
            (6.40, 0.38, 2.70),
            (6.40, 0.38, 3.18),
            (6.30, 0.40, 3.48),
            (6.30, 0.40, 3.00),
        ]
        recorded_adjusted, recorded_levels, recorded_changed = adjust(
            recorded_terminal_path,
            [1, 1, 1, 1, 1, -1],
            "observed_terminal_landing_corridor",
        )
        self.assertTrue(recorded_changed)
        self.assertEqual([1, 1, 1, 1, 1, -1], recorded_levels)
        self.assertEqual((6.40, 0.38, 3.18), recorded_adjusted[2])
        self.assertEqual((6.40, 0.38, 3.48), recorded_adjusted[3])
        self.assertEqual(recorded_terminal_path[4:], recorded_adjusted[4:])

        # 当前现场回归中，终端走廊把竖升柱放在 x=6.34 的栏杆/楼板边缘。
        # 机器人已安全悬停在 x=6.657，因此应先在当前位置升到 3.42 m，再横跨。
        edge_column_route = [
            (6.657, 0.621, 2.37),
            (6.64, 0.62, 2.46),
            (6.40, 0.62, 2.70),
            (6.34, 0.62, 2.70),
            (6.34, 0.62, 3.42),
            (5.44, 0.62, 3.42),
            (5.50, 0.60, 3.48),
            (5.50, 0.60, 3.00),
        ]
        hover_raised, hover_levels, hover_changed = raise_from_hover(
            edge_column_route,
            [1, 1, 1, 1, 1, 1, 1, -1],
            "observed_terminal_landing_corridor",
            0.30,
            0.90,
        )
        self.assertTrue(hover_changed)
        self.assertEqual(edge_column_route[0], hover_raised[0])
        self.assertEqual((6.657, 0.621, 3.42), hover_raised[1])
        self.assertTrue(
            all(abs(point[2] - 3.42) < 1e-9 for point in hover_raised[1:6])
        )
        self.assertEqual(len(hover_raised), len(hover_levels))
        too_far, _, too_far_changed = raise_from_hover(
            [
                (6.657, 0.621, 2.37),
                (5.20, 0.62, 3.42),
                (5.20, 0.62, 3.00),
            ],
            [1, 1, -1],
            "observed_terminal_landing_corridor",
            0.30,
            0.90,
        )
        self.assertFalse(too_far_changed)
        self.assertEqual(
            [(6.657, 0.621, 2.37), (5.20, 0.62, 3.42), (5.20, 0.62, 3.00)],
            too_far,
            "不能把远处未知终端高点当作当前悬停柱的垂直净空证据",
        )

        # 普通路线和下降动作不能借用终端落地特例，否则会改变同层飞行或撤回行为。
        ordinary, _, ordinary_changed = adjust(
            blocked_lip_path,
            [1, 1, -1],
            "observed_free_voxel_corridor",
        )
        self.assertFalse(ordinary_changed)
        self.assertEqual(blocked_lip_path, ordinary)
        descent_path = [
            (6.72, 0.62, 3.20),
            (6.47, 0.62, 3.20),
            (6.47, 0.62, 3.00),
        ]
        descending, _, descending_changed = adjust(
            descent_path,
            [1, 1, -1],
            "observed_terminal_landing_corridor",
        )
        self.assertFalse(descending_changed)
        self.assertEqual(descent_path, descending)

        # 未经已观测支撑走廊验证的普通井道不能借用该特例。
        shaft, _, shaft_changed = adjust(
            blocked_lip_path, [1, 1, -1], "vertical_shaft"
        )
        self.assertFalse(shaft_changed)
        self.assertEqual(blocked_lip_path, shaft)

        preserve_exact_geometry = load_pure_function(
            planner_path, "terminal_landing_requires_exact_air_geometry"
        )
        self.assertTrue(
            preserve_exact_geometry(
                "observed_terminal_landing_corridor", True
            )
        )
        self.assertFalse(
            preserve_exact_geometry(
                "observed_terminal_landing_corridor", False
            ),
            "历史终端检测不能关闭后续同层飞行的 B 样条平滑",
        )
        self.assertFalse(
            preserve_exact_geometry(
                "observed_supported_ascent_probe", True
            ),
            "该兼容函数仍只表示终端路线，普通分段由新的跨层几何函数判断",
        )
        preserve_observed_transition = load_pure_function(
            planner_path,
            "observed_transition_requires_exact_air_geometry",
        )
        for source in (
            "observed_supported_ascent_probe",
            "observed_free_voxel_corridor",
            "observed_terminal_landing_corridor",
        ):
            self.assertTrue(preserve_observed_transition(source, True))
        self.assertFalse(
            preserve_observed_transition("observed_free_voxel_corridor", False)
        )
        self.assertFalse(preserve_observed_transition("vertical_shaft", True))
        with open(planner_path, encoding="utf-8") as stream:
            planner_source = stream.read()
        self.assertIn(
            "preserve_air_geometry=preserve_transition_geometry",
            planner_source,
        )
        self.assertIn(
            'metrics["terminal_geometry_preserved"]',
            planner_source,
        )
        self.assertIn(
            'metrics["observed_transition_geometry_preserved"]',
            planner_source,
        )

        # v21 实际运行中，终端搜索先给出同点竖升，再给出 24 cm 斜升。
        # 斜升起点前一航点处于更低高度，旧回溯逻辑会直接退出，导致机器人
        # 在 z=2.88 m 被楼板唇边挡住。必须保留低竖升点，并把斜升改成
        # “同点升至 3.48 m，再水平跨越”。
        recorded_v21_terminal_path = [
            (7.483, 0.628, 2.376),
            (7.60, 0.62, 2.46),
            (8.32, 0.62, 2.94),
            (8.32, 0.62, 3.18),
            (8.56, 0.62, 3.48),
            (8.56, 0.62, 3.48),
            (8.50, 0.60, 3.48),
            (8.50, 0.60, 3.00),
        ]
        v21_adjusted, v21_levels, v21_changed = adjust(
            recorded_v21_terminal_path,
            [1, 1, 1, 1, 1, 1, 1, -1],
            "observed_terminal_landing_corridor",
        )
        self.assertTrue(v21_changed)
        self.assertEqual([1, 1, 1, 1, 1, 1, 1, -1], v21_levels)
        self.assertEqual(
            recorded_v21_terminal_path[2],
            v21_adjusted[2],
            "已有的 2.94 m 竖升底点必须保留",
        )
        self.assertEqual((8.32, 0.62, 3.48), v21_adjusted[3])
        self.assertEqual(recorded_v21_terminal_path[4:], v21_adjusted[4:])

        # v22 的终端自由体素走廊恰好形成 90 cm 最后峰值斜升。该段仍位于
        # 已验证的终端回溯范围内，必须先在 y=0.92 竖升，再越过楼板边缘。
        recorded_v22_terminal_path = [
            (7.349, 0.909, 2.402),
            (7.36, 0.86, 2.46),
            (7.36, 0.92, 2.46),
            (7.36, 0.92, 3.18),
            (7.36, 1.82, 3.48),
            (7.36, 1.82, 3.48),
            (7.30, 1.60, 3.48),
            (7.30, 1.60, 3.00),
        ]
        v22_adjusted, _, v22_changed = adjust(
            recorded_v22_terminal_path,
            [1, 1, 1, 1, 1, 1, 1, -1],
            "observed_terminal_landing_corridor",
        )
        self.assertTrue(v22_changed)
        self.assertEqual(
            (7.36, 0.92, 3.48),
            v22_adjusted[2],
            "允许把最后 6 cm 接近段一起抬高，但 90 cm 跨越必须全程位于峰值高度",
        )
        self.assertEqual((7.36, 0.92, 3.48), v22_adjusted[3])
        self.assertEqual(recorded_v22_terminal_path[4:], v22_adjusted[4:])

        # 第二段真实失败路线包含两个连续水平航点，必须把整段尾部都抬高。
        staged_probe_path = [
            (7.36, -0.10, 1.164),
            (7.36, -0.10, 1.26),
            (7.36, 0.38, 1.26),
            (7.60, 0.38, 1.26),
            (7.60, 0.38, 1.50),
            (7.84, 0.38, 1.50),
        ]
        staged_adjusted, _, staged_changed = adjust(
            staged_probe_path,
            [1] * len(staged_probe_path),
            "observed_supported_ascent_probe",
        )
        self.assertTrue(staged_changed)
        self.assertEqual(staged_probe_path[1], staged_adjusted[1])
        self.assertEqual((7.36, 0.38, 1.50), staged_adjusted[2])
        self.assertEqual((7.60, 0.38, 1.50), staged_adjusted[3])
        self.assertEqual(staged_probe_path[4:], staged_adjusted[4:])

        # v6 真实录包的终端路线同时包含阶段拼接重复点，以及约 15 cm 的斜向
        # 竖升偏移。两者都不能中断回溯，否则机器人会在 3.18 m 高度尝试横穿
        # 楼板边缘，并停在脚下仍无二楼支撑的位置。
        recorded_v6_terminal_path = [
            (6.737, 0.213, 2.748),
            (6.640, 0.140, 3.180),
            (6.160, 0.140, 3.180),
            (6.160, 0.140, 3.180),
            (6.300, 0.200, 3.480),
            (6.300, 0.200, 3.000),
        ]
        v6_adjusted, v6_levels, v6_changed = adjust(
            recorded_v6_terminal_path,
            [1, 1, 1, 1, 1, -1],
            "observed_terminal_landing_corridor",
        )
        self.assertTrue(v6_changed)
        self.assertEqual([1, 1, 1, 1, 1, -1], v6_levels)
        self.assertEqual(recorded_v6_terminal_path[1], v6_adjusted[1])
        self.assertEqual((6.160, 0.140, 3.480), v6_adjusted[2])
        self.assertEqual((6.160, 0.140, 3.480), v6_adjusted[3])
        self.assertEqual(recorded_v6_terminal_path[4:], v6_adjusted[4:])

        # v8 的终端竖升点与平台航点相差约 26 cm：一个 24 cm 体素再加中心
        # 量化误差。该偏移只对终端落地走廊放宽，普通分段爬升仍保持 18 cm。
        recorded_v8_terminal_path = [
            (7.341, 0.899, 2.374),
            (7.360, 0.860, 2.460),
            (7.120, 0.860, 3.180),
            (7.120, 1.340, 3.180),
            (7.120, 1.340, 3.180),
            (7.100, 1.600, 3.480),
            (7.100, 1.600, 3.000),
        ]
        v8_adjusted, _, v8_changed = adjust(
            recorded_v8_terminal_path,
            [1, 1, 1, 1, 1, 1, -1],
            "observed_terminal_landing_corridor",
        )
        self.assertTrue(v8_changed)
        self.assertEqual((7.120, 1.340, 3.480), v8_adjusted[3])
        self.assertEqual((7.120, 1.340, 3.480), v8_adjusted[4])
        self.assertEqual(recorded_v8_terminal_path[5:], v8_adjusted[5:])

        # v10 在同一次规划里连续经历 2.70→3.18→3.48 m。第二次回溯必须
        # 使用第一次已经抬高的结果，最终让跨越楼板边缘的长水平段带着爬升。
        recorded_v10_pre_adjust_path = [
            (6.955, 0.154, 2.724),
            (6.880, 0.140, 2.700),
            (6.400, 0.140, 2.700),
            (6.400, 0.140, 3.180),
            (6.300, 0.200, 3.480),
            (6.300, 0.200, 3.000),
        ]
        v10_adjusted, _, v10_changed = adjust(
            recorded_v10_pre_adjust_path,
            [1, 1, 1, 1, 1, -1],
            "observed_terminal_landing_corridor",
        )
        self.assertTrue(v10_changed)
        self.assertEqual((6.880, 0.140, 3.180), v10_adjusted[1])
        self.assertEqual((6.400, 0.140, 3.480), v10_adjusted[2])
        self.assertEqual((6.400, 0.140, 3.480), v10_adjusted[3])
        self.assertEqual(recorded_v10_pre_adjust_path[4:], v10_adjusted[4:])

        # v11 的自由体素 A* 路径本身是安全的，但轴向简化把楼板边缘前的
        # 1.44 m 水平段压成了一个航点。该长度超过 0.90 m 回溯上限时不能
        # 整段放弃，必须在边界切开并插入明确的竖升柱，再级联抬到 3.48 m。
        recorded_v11_pre_adjust_path = [
            (7.442, 0.233, 2.775),
            (7.360, 0.140, 2.700),
            (5.920, 0.140, 2.700),
            (5.920, 0.380, 3.180),
            (5.920, 0.380, 3.180),
            (5.900, 0.400, 3.480),
            (5.900, 0.400, 3.000),
        ]
        v11_adjusted, v11_levels, v11_changed = adjust(
            recorded_v11_pre_adjust_path,
            [1, 1, 1, 1, 1, 1, -1],
            "observed_terminal_landing_corridor",
        )
        self.assertTrue(v11_changed)
        self.assertEqual(len(recorded_v11_pre_adjust_path) + 2, len(v11_adjusted))
        self.assertEqual(len(v11_adjusted), len(v11_levels))
        self.assertEqual((7.360, 0.140, 2.700), v11_adjusted[1])
        self.assertAlmostEqual(6.820, v11_adjusted[2][0])
        self.assertAlmostEqual(0.140, v11_adjusted[2][1])
        self.assertAlmostEqual(2.700, v11_adjusted[2][2])
        self.assertAlmostEqual(6.820, v11_adjusted[3][0])
        self.assertAlmostEqual(0.140, v11_adjusted[3][1])
        self.assertAlmostEqual(3.480, v11_adjusted[3][2])
        self.assertEqual((5.920, 0.140, 3.480), v11_adjusted[4])
        self.assertEqual((5.920, 0.380, 3.480), v11_adjusted[5])
        self.assertEqual((5.920, 0.380, 3.480), v11_adjusted[6])
        self.assertEqual(recorded_v11_pre_adjust_path[5:], v11_adjusted[7:])

        # v15 的最后峰值由 24 cm 自由体素与二楼落点共同量化，形成 42 cm
        # 斜升；它后面只剩高处横移和下降落地。必须先把同 XY 的 3.18 m
        # 航点抬到 3.48 m，再跨楼板边缘，普通中间上升仍不得使用该放宽。
        recorded_v15_terminal_path = [
            (7.363, 0.826, 2.381),
            (7.360, 0.860, 2.940),
            (7.060, 0.860, 2.940),
            (7.060, 0.860, 3.180),
            (6.640, 0.860, 3.480),
            (6.640, 0.860, 3.480),
            (6.160, 0.860, 3.480),
            (6.160, 0.860, 3.480),
            (6.300, 0.800, 3.480),
            (6.300, 0.800, 3.000),
        ]
        v15_adjusted, _, v15_changed = adjust(
            recorded_v15_terminal_path,
            [1, 1, 1, 1, 1, 1, 1, 1, 1, -1],
            "observed_terminal_landing_corridor",
        )
        self.assertTrue(v15_changed)
        self.assertEqual((7.060, 0.860, 3.180), v15_adjusted[2])
        self.assertEqual((7.060, 0.860, 3.480), v15_adjusted[3])
        self.assertEqual(recorded_v15_terminal_path[4:], v15_adjusted[4:])

    def test_verified_return_can_advance_past_a_blocked_near_waypoint(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        planner_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "planning", "cross_floor_route_planner.py",
        )
        tolerance = load_pure_function(
            planner_path, "execution_waypoint_tolerance"
        )
        self.assertAlmostEqual(0.32, tolerance(0.26, 0.32, True, True))
        self.assertAlmostEqual(0.17, tolerance(0.17, 0.22, True, False))
        self.assertAlmostEqual(
            0.32, tolerance(0.26, 0.32, True, False, True)
        )
        self.assertAlmostEqual(0.14, tolerance(0.14, 0.22, False, True))
        terminal_tolerance = load_pure_function(
            planner_path, "terminal_alignment_waypoint_tolerance"
        )
        self.assertAlmostEqual(
            0.12, terminal_tolerance(0.32, 0.12, True, True)
        )
        self.assertAlmostEqual(
            0.32, terminal_tolerance(0.32, 0.12, True, False)
        )

        reached = load_pure_function(
            planner_path, "transition_waypoint_reached"
        )
        self.assertTrue(
            reached(0.12, 1.18, 1.00, 0.32, 0.10, True, True),
            "下视 ToF 把机器人抬高后，应允许越过较低的中间爬升航点",
        )
        self.assertFalse(
            reached(0.12, 0.82, 1.00, 0.32, 0.10, True, True),
            "实际高度尚未达到上升航点时不能提前通过",
        )
        self.assertFalse(
            reached(
                0.12,
                1.18,
                1.00,
                0.32,
                0.10,
                True,
                True,
                transition_recovery=True,
            ),
            "返航下降仍必须到达指定高度，不能借用正向爬升特例",
        )
        self.assertFalse(
            reached(
                0.12,
                3.18,
                3.00,
                0.32,
                0.10,
                True,
                True,
                landing=True,
            ),
            "最终落地仍必须接近楼层高度",
        )

        commanded_height = load_pure_function(
            planner_path, "committed_transition_setpoint_height"
        )
        self.assertAlmostEqual(
            1.61,
            commanded_height(1.42, 1.65, True, False, False, 0.04),
            places=6,
            msg="正向跨层横移不能按旧体素航点主动下降二十多厘米",
        )
        self.assertAlmostEqual(
            1.42,
            commanded_height(1.42, 1.65, True, True, False, 0.04),
            places=6,
            msg="显式安全返航仍必须能够下降",
        )
        landing_needs_support = load_pure_function(
            planner_path,
            "transition_landing_requires_support_confirmation",
        )
        self.assertTrue(
            landing_needs_support(True, "landing", False),
            "只到达二楼高度但下视没有平台时不能宣告上楼成功",
        )
        self.assertFalse(landing_needs_support(True, "landing", True))
        self.assertFalse(landing_needs_support(False, "landing", False))

        duplicate_goal = load_pure_function(
            planner_path, "duplicate_transition_goal_should_be_ignored"
        )
        self.assertTrue(
            duplicate_goal(True, True, False, True, False, False, False),
            "跨层航点执行期间的重复目标不能清空当前路线",
        )
        self.assertTrue(
            duplicate_goal(True, True, False, False, True, False, False),
            "楼梯中段悬停扫描也属于同一个跨层事务",
        )
        self.assertFalse(
            duplicate_goal(True, True, False, False, False, False, False),
            "任务已经完整结束后必须允许管理器重新尝试",
        )
        self.assertTrue(
            duplicate_goal(
                True, True, False, False, False, False, False, True
            ),
            "已提交事务在扫描与规划切换的空窗期也不能被重复目标清空",
        )

        preserve_candidate = load_pure_function(
            planner_path, "trusted_transition_failure_preserves_candidate"
        )
        self.assertTrue(
            preserve_candidate(2, "observed_free_voxel_corridor")
        )
        self.assertTrue(
            preserve_candidate(3, "observed_terminal_landing_corridor")
        )
        self.assertFalse(
            preserve_candidate(1, "observed_free_voxel_corridor")
        )
        self.assertFalse(preserve_candidate(3, "vertical_shaft"))

        airborne_failure = load_pure_function(
            planner_path,
            "airborne_transition_failure_requires_recovery",
        )
        self.assertTrue(airborne_failure(True, True, 2.63, 0.0))
        self.assertFalse(airborne_failure(True, True, 0.16, 0.0))
        self.assertFalse(airborne_failure(False, True, 2.63, 0.0))
        self.assertFalse(airborne_failure(True, False, 2.63, 0.0))

        launch_root = ET.parse(
            os.path.join(
                workspace_src, "tabv_autonomous_exploration",
                "launch",
                "tabv_autonomous_exploration.launch",
            )
        ).getroot()
        planner = launch_root.find("node[@name='cross_floor_route_planner']")
        params = {
            param.attrib["name"]: param.attrib["value"]
            for param in planner.findall("param")
        }
        self.assertAlmostEqual(
            0.32, float(params["transition_recovery_flight_tolerance"])
        )
        self.assertAlmostEqual(0.24, float(params["waypoint_tolerance"]))
        self.assertAlmostEqual(0.26, float(params["flight_tolerance"]))
        self.assertAlmostEqual(0.38, float(params["goal_tolerance"]))
        self.assertAlmostEqual(
            0.12,
            float(params["transition_terminal_landing_xy_tolerance"]),
        )
        self.assertGreaterEqual(
            float(params["transition_terminal_landing_support_radius"]),
            0.45,
        )
        self.assertGreaterEqual(
            int(params["transition_terminal_landing_min_support_points"]),
            32,
        )
        self.assertEqual(
            4,
            int(params["transition_terminal_landing_min_support_quadrants"]),
        )
        self.assertGreaterEqual(
            int(
                params[
                    "transition_terminal_landing_min_points_per_quadrant"
                ]
            ),
            6,
        )
        with open(planner_path, encoding="utf-8") as stream:
            planner_source = stream.read()
        self.assertIn('debug["terminal_goal_blacklisted"]', planner_source)
        self.assertIn(
            '"observed_terminal_landing_corridor",\n                            )',
            planner_source,
            "轨迹复核否决的落地区域必须在同一次上楼事务内被记住",
        )
        self.assertLessEqual(
            float(params["transition_forward_max_execution_descent"]),
            0.05,
        )
        self.assertAlmostEqual(
            0.22,
            float(params["transition_upper_floor_commit_height_tolerance"]),
        )
        self.assertAlmostEqual(
            0.80,
            float(params["transition_upper_floor_rescue_height_margin"]),
        )
        self.assertGreaterEqual(
            int(params["transition_upper_floor_rescue_replan_limit"]), 4
        )
        self.assertGreaterEqual(
            float(params["transition_upper_floor_rescue_dwell_seconds"]),
            4.5,
        )
        self.assertGreaterEqual(
            float(params["transition_upper_floor_rescue_goal_radius"]), 3.5
        )
        self.assertGreater(
            float(params["transition_upper_floor_rescue_probe_radius"]),
            float(params["transition_terminal_probe_radius"]),
        )
        self.assertLessEqual(
            float(params["transition_upper_floor_rescue_probe_radius"]),
            float(params["transition_upper_floor_rescue_goal_radius"]),
        )
        self.assertGreater(
            float(params["transition_upper_floor_rescue_path_radius"]),
            float(params["transition_upper_floor_rescue_goal_radius"]),
        )
        self.assertGreaterEqual(
            float(params["transition_upper_floor_rescue_landing_radius"]),
            3.5,
        )
        self.assertGreaterEqual(
            float(params["transition_upper_floor_rescue_max_corridor_cost"]),
            4.5,
        )

    def test_observed_upper_portal_does_not_add_an_unsearched_corner_cut(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        planner_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "planning", "cross_floor_route_planner.py",
        )
        connector_is_local = load_pure_function(
            planner_path, "observed_portal_connector_is_local"
        )

        # v12 录包的 A* 只走到 (6.64,-0.82,3.18)，随后未搜索地直连
        # (6.30,-0.60,3.48)。水平补线约 40 cm，实际 /scan 仅 15 cm。
        self.assertFalse(
            connector_is_local(
                (6.64, -0.82, 3.18),
                (6.30, -0.60),
                0.24,
            )
        )
        self.assertTrue(
            connector_is_local(
                (6.64, -0.82, 3.18),
                (6.48, -0.70),
                0.24,
            )
        )
        self.assertFalse(connector_is_local(None, (0.0, 0.0), 0.24))

    def test_ground_approach_failure_does_not_blacklist_the_stair(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        planner_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "planning", "cross_floor_route_planner.py",
        )
        should_blacklist = load_pure_function(
            planner_path,
            "should_blacklist_stalled_transition_candidate",
        )
        self.assertFalse(should_blacklist(0.0, 0.0))
        self.assertFalse(should_blacklist(0.16, 0.0))
        self.assertTrue(should_blacklist(0.17, 0.0))
        self.assertTrue(should_blacklist(1.20, 0.0))

        should_rescan = load_pure_function(
            planner_path,
            "should_rescan_stalled_observed_transition",
        )
        self.assertTrue(
            should_rescan(
                1.20,
                0.0,
                2,
                True,
                "observed_supported_ascent_probe",
                0,
                2,
            ),
            "已验证楼梯中段停滞应先局部重扫，不能立即返航",
        )
        self.assertTrue(
            should_rescan(
                1.20,
                0.0,
                0,
                True,
                "observed_supported_ascent_probe",
                0,
                2,
            )
        )
        self.assertFalse(
            should_rescan(
                0.30,
                0.0,
                0,
                True,
                "observed_supported_ascent_probe",
                0,
                2,
            )
        )
        self.assertFalse(
            should_rescan(
                1.20,
                0.0,
                2,
                True,
                "vertical_shaft",
                0,
                2,
            )
        )
        self.assertFalse(
            should_rescan(
                1.20,
                0.0,
                2,
                True,
                "observed_supported_ascent_probe",
                2,
                2,
            )
        )

    def test_ceiling_rejection_continues_only_a_verified_observed_ascent(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        planner_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "planning", "cross_floor_route_planner.py",
        )
        can_continue = load_pure_function(
            planner_path, "ceiling_block_can_continue_observed_ascent"
        )
        self.assertTrue(can_continue(True, False, 0, ""))
        self.assertTrue(
            can_continue(
                False, True, 3, "observed_free_voxel_corridor"
            )
        )
        self.assertFalse(
            can_continue(
                False, True, 0, "observed_free_voxel_corridor"
            )
        )
        self.assertFalse(
            can_continue(
                False, False, 3, "observed_free_voxel_corridor"
            )
        )
        self.assertFalse(
            can_continue(
                False, True, 3, "observed_terminal_landing_corridor"
            )
        )

    def test_verified_ascent_continuation_handles_intermediate_stair_turn(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        module_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "src",
            "tabv_autonomous_exploration",
            "observed_transition_corridor.py",
        )
        corridor = load_module(module_path, "verified_continuation_test")
        origin = (0.0, -2.0, 0.0)
        resolution = 0.24
        current_pose = (3.0, -0.68, 1.67)
        # 中间平台后的第二跑楼梯已经转向，局部支撑仍连续增高，但不足以重新
        # 形成一条 0.95 m 长的直线剖面；多高度层能把它与平坦桌面区分开。
        turning_stair = {
            (x_index, y_index, 9): (
                1.78 + 0.10 * (x_index - 12) + 0.05 * (y_index - 5)
            )
            for x_index in range(12, 15)
            for y_index in range(5, 8)
        }
        accepted = corridor.verified_ascent_continuation_scores(
            turning_stair,
            origin,
            resolution,
            current_pose,
            previous_support_z=1.45,
            upper_floor_z=3.0,
        )
        self.assertTrue(accepted)

        flat_furniture = {key: 1.90 for key in turning_stair}
        self.assertFalse(
            corridor.verified_ascent_continuation_scores(
                flat_furniture,
                origin,
                resolution,
                current_pose,
                previous_support_z=1.45,
                upper_floor_z=3.0,
            )
        )
        support_below_hover = {key: 1.68 for key in turning_stair}
        self.assertFalse(
            corridor.verified_ascent_continuation_scores(
                support_below_hover,
                origin,
                resolution,
                current_pose,
                previous_support_z=1.45,
                upper_floor_z=3.0,
            )
        )
        distant_turn = {
            (x_index + 10, y_index, z_index): support_z
            for (x_index, y_index, z_index), support_z in turning_stair.items()
        }
        self.assertFalse(
            corridor.verified_ascent_continuation_scores(
                distant_turn,
                origin,
                resolution,
                current_pose,
                previous_support_z=1.45,
                upper_floor_z=3.0,
            )
        )

        launch_root = ET.parse(
            os.path.join(
                workspace_src, "tabv_autonomous_exploration",
                "launch",
                "tabv_autonomous_exploration.launch",
            )
        ).getroot()
        planner = launch_root.find("node[@name='cross_floor_route_planner']")
        params = {
            param.attrib["name"]: param.attrib["value"]
            for param in planner.findall("param")
        }
        self.assertEqual(
            "3", params["transition_continuation_min_support_levels"]
        )
        self.assertAlmostEqual(
            0.18,
            float(params["transition_continuation_min_support_span"]),
        )
        self.assertAlmostEqual(
            0.04,
            float(
                params[
                    "transition_continuation_min_support_above_current"
                ]
            ),
        )
        # 只有 60° 水平视场时，第一段爬升后的 U 形下一跑就可能在身后。
        self.assertEqual("1", params["transition_probe_turn_scan_min_stages"])
        self.assertAlmostEqual(
            math.pi / 3.0,
            float(params["transition_probe_turn_scan_yaw_step"]),
            places=6,
        )

        planner_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "planning", "cross_floor_route_planner.py",
        )
        with open(planner_path, encoding="utf-8") as stream:
            planner_source = stream.read()
        self.assertIn("verified_continuation", planner_source)

    def test_airborne_probe_continuation_stays_local_and_does_not_descend(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        planner_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "planning", "cross_floor_route_planner.py",
        )
        is_local = load_pure_function(
            planner_path, "probe_continuation_route_is_local"
        )
        pose = (8.134, -0.102, 1.648)
        local_u_turn = [
            pose,
            (7.84, -0.10, 1.74),
            (7.84, 0.86, 1.98),
            (6.88, 0.86, 2.22),
        ]
        self.assertTrue(is_local(pose, local_u_turn, 2.20, 0.18))

        # v7 真实失败路线先下降约 0.39 m，再横穿近 8 m 去追逐远处支撑。
        recorded_false_continuation = [
            pose,
            (7.84, -0.10, 1.26),
            (-0.08, -0.10, 1.26),
            (-0.08, -0.82, 2.46),
        ]
        self.assertFalse(
            is_local(pose, recorded_false_continuation, 2.20, 0.18)
        )
        self.assertFalse(
            is_local(pose, [pose, (8.00, -0.10, 1.40)], 2.20, 0.18)
        )

        launch_root = ET.parse(
            os.path.join(
                workspace_src, "tabv_autonomous_exploration",
                "launch",
                "tabv_autonomous_exploration.launch",
            )
        ).getroot()
        planner = launch_root.find("node[@name='cross_floor_route_planner']")
        params = {
            param.attrib["name"]: param.attrib["value"]
            for param in planner.findall("param")
        }
        self.assertAlmostEqual(
            1.80, float(params["transition_probe_continuation_goal_radius"])
        )
        self.assertAlmostEqual(
            2.20, float(params["transition_probe_continuation_path_radius"])
        )
        self.assertAlmostEqual(
            0.18, float(params["transition_probe_continuation_max_descent"])
        )
        self.assertAlmostEqual(
            2.40,
            float(params["transition_probe_continuation_max_goal_radius"]),
        )
        self.assertAlmostEqual(
            2.80,
            float(params["transition_probe_continuation_max_path_radius"]),
        )
        adaptive_radius = load_pure_function(
            planner_path, "adaptive_probe_continuation_radius"
        )
        self.assertAlmostEqual(1.80, adaptive_radius(1.80, 0, 0.30, 2.40))
        self.assertAlmostEqual(2.10, adaptive_radius(1.80, 1, 0.30, 2.40))
        self.assertAlmostEqual(2.40, adaptive_radius(1.80, 5, 0.30, 2.40))

    def test_staged_probe_return_reverses_every_verified_segment(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        script_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "planning", "cross_floor_route_planner.py",
        )
        merge_route = load_pure_function(script_path, "merge_verified_route")
        build_return = load_pure_function(
            script_path, "build_verified_return_route"
        )
        ceiling_limited_prefix = load_pure_function(
            script_path, "build_ceiling_limited_probe_prefix"
        )
        scan_yaw = load_pure_function(
            script_path, "transition_probe_scan_yaw"
        )
        self.assertAlmostEqual(0.20, scan_yaw(0.20, 0.0, 0.8, 0.45))
        self.assertAlmostEqual(0.65, scan_yaw(0.20, 0.9, 0.8, 0.45))
        self.assertAlmostEqual(-0.25, scan_yaw(0.20, 1.7, 0.8, 0.45))
        self.assertAlmostEqual(1.10, scan_yaw(0.20, 2.5, 0.8, 0.45))
        self.assertAlmostEqual(-0.70, scan_yaw(0.20, 3.3, 0.8, 0.45))
        self.assertAlmostEqual(
            math.atan2(math.sin(0.20 + math.pi), math.cos(0.20 + math.pi)),
            scan_yaw(0.20, 2.5, 0.8, math.pi / 3.0, full_turn=True),
        )
        self.assertAlmostEqual(
            math.atan2(
                math.sin(0.20 + 5.0 * math.pi / 3.0),
                math.cos(0.20 + 5.0 * math.pi / 3.0),
            ),
            scan_yaw(0.20, 4.1, 0.8, math.pi / 3.0, full_turn=True),
        )
        points, levels = merge_route(
            [(0.0, 0.0, 0.0), (0.0, 0.0, 0.6)],
            [0, 1],
            [(0.0, 0.0, 0.6), (1.0, 0.0, 1.2)],
            [1, 1],
        )
        self.assertEqual(3, len(points))
        recovery_points, recovery_levels = build_return(
            (1.0, 0.0, 1.2, 0.0), points, levels, 0.0, 0
        )
        self.assertEqual((0.0, 0.0, 0.0), recovery_points[-1])
        self.assertEqual(0, recovery_levels[-1])
        prefix_points, prefix_levels = ceiling_limited_prefix(
            (0.5, 0.0, 1.05, 0.0),
            [
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.64),
                (0.5, 0.0, 1.26),
            ],
            [0, 1, 1],
            2,
        )
        self.assertEqual((0.5, 0.0, 1.05), prefix_points[-1])
        self.assertEqual([0, 1, 1], prefix_levels)
        self.assertIn((0.0, 0.0, 0.6), recovery_points)

    def test_ground_recovery_selects_recent_safe_flight_escape_point(self):
        workspace_src = os.path.dirname(PACKAGE_DIR)
        script_path = os.path.join(
            workspace_src, "tabv_autonomous_exploration",
            "scripts", "exploration", "ground_frontier_explorer.py",
        )
        choose_escape = load_pure_function(
            script_path, "choose_recent_escape_point"
        )
        visited = [(0.0, 0.0), (0.8, 0.0), (1.6, 0.0), (2.4, 0.0)]
        selected = choose_escape(
            (3.0, 0.0),
            visited,
            1.0,
            2.5,
            lambda point: point != (1.6, 0.0),
        )
        self.assertEqual((0.8, 0.0), selected)

        launch_root = ET.parse(
            os.path.join(
                workspace_src, "tabv_autonomous_exploration",
                "launch",
                "tabv_autonomous_exploration.launch",
            )
        ).getroot()
        explorer = launch_root.find("node[@name='ground_frontier_explorer']")
        params = {
            param.attrib["name"]: param.attrib["value"]
            for param in explorer.findall("param")
        }
        self.assertEqual("true", params["enable_flight_escape"])
        self.assertGreaterEqual(int(params["flight_escape_after_attempts"]), 2)


if __name__ == "__main__":
    unittest.main()
