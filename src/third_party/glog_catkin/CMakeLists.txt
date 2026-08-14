cmake_minimum_required(VERSION 3.0.2)
project(glog_catkin)

find_package(catkin_simple REQUIRED)
catkin_simple()

# 官方包装包会在构建时再次从 GitHub 下载旧版 glog。当前机器已经安装
# libgoogle-glog-dev；直接导出系统库可避免不稳定网络，同时不改变调用接口。
find_path(GLOG_INCLUDE_DIR glog/logging.h)
find_library(GLOG_LIBRARY glog)
if(NOT GLOG_INCLUDE_DIR OR NOT GLOG_LIBRARY)
  message(FATAL_ERROR "System glog development files were not found")
endif()

cs_export(
  INCLUDE_DIRS ${GLOG_INCLUDE_DIR}
  LIBRARIES ${GLOG_LIBRARY}
)
