# Third-party notices

本仓库为了做到独立编译，随源码保留了下列开源组件的固定快照。每个组件的完整许可证和版权声明以它在 `src/third_party/` 中的原始文件为准。

| 目录 | 上游项目 | 主要用途 |
|---|---|---|
| `src/third_party/voxblox` | ethz-asl/voxblox，ntnu-arl Noetic 分支快照 | TSDF/ESDF、网格生成、ROS 节点和 RViz 插件 |
| `src/third_party/catkin_simple` | catkin/catkin_simple | 简化 Voxblox Catkin 构建 |
| `src/third_party/eigen_catkin` | ethz-asl/eigen_catkin | Eigen 依赖适配 |
| `src/third_party/eigen_checks` | ethz-asl/eigen_checks | Eigen 运行时检查 |
| `src/third_party/gflags_catkin` | ethz-asl/gflags_catkin | gflags Catkin 适配；本快照改为导出 Ubuntu 系统库，避免构建时下载 |
| `src/third_party/glog_catkin` | ethz-asl/glog_catkin | glog Catkin 适配；导出 Ubuntu 系统库 |
| `src/third_party/minkindr` | ethz-asl/minkindr | 刚体变换数学类型 |
| `src/third_party/minkindr_ros` | ethz-asl/minkindr_ros | ROS 几何消息转换 |
| `src/third_party/protobuf_catkin` | ethz-asl/protobuf_catkin | Voxblox 地图序列化依赖适配 |

`src/tabv_autonomous_exploration/models/` 包含随 Gazebo 场景分发的 AWS RoboMaker Residential 家具资产。相关授权与归属信息位于同目录的 `RESIDENTIAL_ASSET_LICENSE.md`。

楼梯感知使用 NanoDet-Plus 兼容 ONNX 输出。NanoDet 上游项目采用 Apache-2.0；本仓库不包含 NanoDet 训练框架源码。随仓库的 `nanodet-plus-m_320_stair-v21-priority.onnx` 是项目部署权重，其 SHA-256 清单与模型文件同目录保存。

