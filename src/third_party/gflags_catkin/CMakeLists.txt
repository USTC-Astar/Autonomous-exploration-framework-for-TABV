cmake_minimum_required(VERSION 2.8.3)
project(gflags_catkin)

find_package(catkin_simple REQUIRED)
catkin_simple()

# 原包会在编译阶段再从 GitHub 下载 gflags，会让一个已经完整的
# 研究仓库仍受外部网络影响。Ubuntu 20.04 已提供 ABI 兼容的 2.2.2 开发包，
# 因此这里仅保留 catkin 包名作为 Voxblox 的依赖适配层，并导出系统库。
find_path(GFLAGS_INCLUDE_DIR gflags/gflags.h)
find_library(GFLAGS_LIBRARY gflags)
if(NOT GFLAGS_INCLUDE_DIR OR NOT GFLAGS_LIBRARY)
  message(FATAL_ERROR "System gflags development files were not found")
endif()

cs_export(
  INCLUDE_DIRS ${GFLAGS_INCLUDE_DIR}
  LIBRARIES ${GFLAGS_LIBRARY}
)
