#!/usr/bin/env bash

# 这个文件只设置当前终端的 ROS/Gazebo 环境，不修改系统配置。
workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -f /opt/ros/noetic/setup.bash ]]; then
  echo "ROS Noetic was not found at /opt/ros/noetic." >&2
  echo "Install ROS Noetic Desktop Full before building this workspace." >&2
  return 1 2>/dev/null || exit 1
fi

source /opt/ros/noetic/setup.bash
if [[ -f "$workspace/devel/setup.bash" ]]; then
  source "$workspace/devel/setup.bash"
fi

# 默认使用独立端口，避免与本机其他 ROS/Gazebo 实验互相抢占节点和模型名。
export ROS_MASTER_URI="${TABV_ROS_MASTER_URI:-http://127.0.0.1:11322}"
export GAZEBO_MASTER_URI="${TABV_GAZEBO_MASTER_URI:-http://127.0.0.1:11352}"
export ROS_HOSTNAME="${ROS_HOSTNAME:-127.0.0.1}"
export GAZEBO_MODEL_DATABASE_URI="${GAZEBO_MODEL_DATABASE_URI:-}"
export ALLOW_MULTIPLE_GAZEBO=1
export DISABLE_ROS1_EOL_WARNINGS="${DISABLE_ROS1_EOL_WARNINGS:-1}"

