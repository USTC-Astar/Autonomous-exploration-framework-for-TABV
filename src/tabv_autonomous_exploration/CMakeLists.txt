cmake_minimum_required(VERSION 3.0.2)
project(tabv_autonomous_exploration)

find_package(catkin REQUIRED COMPONENTS
  rospy
)

catkin_python_setup()
catkin_package()

# 脚本按“控制、探索、建图、任务、感知、规划、传感器”分类存放。
# catkin 安装后仍会在 devel/lib/tabv_autonomous_exploration 下生成可执行入口，
# 因此 roslaunch 只需使用清晰的文件名，不依赖源码目录层级。
catkin_install_python(PROGRAMS
  scripts/control/terrestrial_aerial_controller.py
  scripts/exploration/ground_frontier_explorer.py
  scripts/exploration/aerial_viewpoint_tsp_explorer.py
  scripts/mapping/sparse_tof_voxel_mapper.py
  scripts/mission/hierarchical_exploration_manager.py
  scripts/monitoring/mission_energy_monitor.py
  scripts/perception/nanodet_semantic_perception.py
  scripts/planning/cross_floor_route_planner.py
  scripts/sensing/simulated_tof_range_image.py
  scripts/sensing/tof_range_image_decoder.py
  scripts/sensing/tof_planar_scan_projection.py
  scripts/sensing/legacy_pointcloud_adapter.py
  scripts/simulation/spawn_tabv_robot.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch meshes models rviz urdf worlds
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
