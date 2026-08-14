#!/usr/bin/env bash
set -euo pipefail

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
gazebo_gui=false
rviz=true
autonomous_mapping=true

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gazebo-gui)
      gazebo_gui=true
      ;;
    --no-rviz)
      rviz=false
      ;;
    --manual)
      autonomous_mapping=false
      ;;
    -h|--help)
      echo "Usage: $0 [--gazebo-gui] [--no-rviz] [--manual]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
  shift
done

export TABV_ROS_MASTER_URI="${TABV_ROS_MASTER_URI:-http://127.0.0.1:${TABV_ROS_PORT:-11322}}"
export TABV_GAZEBO_MASTER_URI="${TABV_GAZEBO_MASTER_URI:-http://127.0.0.1:${TABV_GAZEBO_PORT:-11352}}"
source "$workspace/setup_env.sh"

default_model="$workspace/src/tabv_autonomous_exploration/models/nanodet/nanodet-plus-m_320_stair-v21-priority.onnx"
default_checksum="$default_model.sha256"
export NANODET_ONNX_MODEL="${NANODET_ONNX_MODEL:-$default_model}"
export NANODET_CLASS_NAMES="${NANODET_CLASS_NAMES:-person,cat,dog,stair}"

if [[ ! -s "$NANODET_ONNX_MODEL" ]]; then
  echo "NanoDet stair model is missing: $NANODET_ONNX_MODEL" >&2
  exit 1
fi
if [[ "$NANODET_ONNX_MODEL" == "$default_model" ]]; then
  (
    cd "$(dirname "$default_model")"
    sha256sum --check "$(basename "$default_checksum")"
  )
fi

if [[ ! -x "$workspace/devel/lib/voxblox_ros/tsdf_server" ]] || \
   [[ ! -x "$workspace/devel/lib/tabv_voxblox_reconstruction/voxblox_map_exporter.py" ]]; then
  echo "Workspace is not built. Run: $workspace/build.sh" >&2
  exit 1
fi

output_dir="${TABV_OUTPUT_DIR:-$workspace/results/maps/latest}"
mkdir -p "$output_dir" "$workspace/runtime/ros" "$workspace/runtime/gazebo"
output_dir="$(cd "$output_dir" && pwd -P)"
export ROS_LOG_DIR="$workspace/runtime/ros"
export GAZEBO_LOG_PATH="$workspace/runtime/gazebo"

echo "Starting TABV autonomous exploration and Voxblox reconstruction."
echo "  ROS master:    $ROS_MASTER_URI"
echo "  Gazebo master: $GAZEBO_MASTER_URI"
echo "  Output:        $output_dir"
echo "  Autonomy:      $autonomous_mapping"
echo "  NanoDet:       $NANODET_ONNX_MODEL"

exec roslaunch tabv_voxblox_reconstruction tabv_voxblox_reconstruction.launch \
  gazebo_gui:="$gazebo_gui" \
  rviz:="$rviz" \
  autonomous_mapping:="$autonomous_mapping" \
  output_dir:="$output_dir"

