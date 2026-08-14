#!/usr/bin/env bash
set -euo pipefail

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$workspace/setup_env.sh"

if ! command -v catkin >/dev/null 2>&1; then
  echo "catkin-tools is missing. Install package: python3-catkin-tools" >&2
  exit 1
fi

cd "$workspace"
catkin init >/dev/null 2>&1 || true
catkin config \
  --extend /opt/ros/noetic \
  -DCMAKE_BUILD_TYPE=Release \
  -DCATKIN_ENABLE_TESTING=OFF

# Voxblox 的模板编译占用内存较高；默认两个并行任务对普通工作站更稳妥。
catkin build \
  --jobs "${TABV_BUILD_JOBS:-2}" \
  --summarize \
  --no-status

