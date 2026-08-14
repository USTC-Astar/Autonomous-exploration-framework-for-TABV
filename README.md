# Autonomous Exploration Framework for TABV

面向可地面行驶与空中飞行的双模态机器人，在复式室内场景中进行自主探索、楼梯候选验证和 Voxblox 三维重建。

这是一个独立的 ROS 1 Catkin 工作空间，从早期实验仓库的 `e3daba9` 快照整理而来。它不包含 GBPlanner 源码，也不依赖 GBPlanner 消息、节点或启动文件；保留的只有 TABV 地空探索链、稀疏 3D ToF 处理、楼梯感知、复式场景和完整 Voxblox 建图依赖。

## 主要能力

- 处理带采集时间戳的 `30×40` 径向距离数组，水平/垂直视场角均为 `60°`，单位为米，`NaN` 表示无效回波。
- 使用随距离增长的邻域一致性过滤，避免固定半径过滤误删远墙。
- 地面前沿探索、目标承诺、失败记忆和受约束的可信地面近邻补全。
- 以房间观察任务构建空中开放式旅行商路径（Open Travelling Salesman Path），对位置、高度和朝向分别记账。
- NanoDet-Plus ONNX 低频 CPU 推理，输出楼梯框、置信度和候选方向；视觉不会绕过 ToF 几何和净空检查。
- 地面、空中和跨层任务分阶段管理，支持注册楼梯候选并在空中补扫后验证上楼。
- Voxblox 截断符号距离场（Truncated Signed Distance Field, TSDF）融合、Marching Cubes 网格生成，并导出 `.vxblx` 与 `.ply`。

## 系统数据流

```mermaid
flowchart LR
    A[30×40 3D ToF<br/>32FC1 + timestamp] --> B[ToF range decoder]
    B --> C[Distance-adaptive<br/>neighborhood filter]
    C --> D[NanoDet semantic filter]
    D -->|static cloud| E[VoxelGrid 6 cm]
    E --> F[Voxblox TSDF 12 cm]
    F --> G[Marching Cubes mesh]
    G --> H[RViz / PLY / VXBLX]

    C --> I[Sparse online voxel map]
    I --> J[Ground frontier explorer]
    I --> K[Aerial viewpoint TSP]
    D --> L[Stair candidate]
    J --> M[Hierarchical mission manager]
    K --> M
    L --> N[Cross-floor route planner]
    M --> N
    N --> O[Terrestrial-aerial controller]
```

一个具体例子：机器人在一楼走廊只看到墙面的一小块时，稀疏体素图用于判断“下一个可观测前沿在哪里”；同一帧过滤后的静态点云同时进入 Voxblox，多帧融合后把稀疏回波变成连续墙面网格。前者服务实时决策，后者服务最终三维重建。

## 目录结构

```text
Autonomous_exploration_framework_for_TABV/
├── build.sh                         # 配置并编译 Catkin 工作空间
├── run_simulation.sh                # 启动 Gazebo、自主探索、Voxblox 和 RViz
├── save_map.sh                      # 运行中手动导出地图
├── setup_env.sh                     # 独立 ROS/Gazebo 端口环境
├── test.sh                          # Python 语法与集成契约测试
└── src/
    ├── tabv_autonomous_exploration/
    │   ├── launch/                  # 仿真总启动与实机 ToF 适配启动
    │   ├── scripts/control/         # 地面/空中运动控制
    │   ├── scripts/exploration/     # 地面前沿和空中 TSP 探索
    │   ├── scripts/mapping/         # 轻量稀疏 ToF 体素图
    │   ├── scripts/mission/         # 地面、空中、跨层阶段管理
    │   ├── scripts/perception/      # NanoDet 语义过滤与楼梯提示
    │   ├── scripts/planning/        # 自由体素与跨层路线规划
    │   ├── scripts/sensing/         # 3D ToF 数组、点云和平面扫描转换
    │   ├── models/                  # Gazebo 家具和 NanoDet ONNX 模型
    │   ├── urdf/                    # TABV 双模态机器人
    │   └── worlds/                  # 复式室内 Gazebo 场景
    ├── tabv_voxblox_reconstruction/  # Voxblox 接线、RViz 和地图导出
    └── third_party/                   # Voxblox 及其完整 Catkin 依赖快照
```

## 环境要求

- Ubuntu 20.04
- ROS Noetic Desktop Full
- Gazebo 11
- Python 3
- `catkin-tools`
- 建议至少 8 GB 内存，Voxblox 编译时默认只开 2 个并行任务

已安装 ROS Noetic 后，补充编译依赖：

```bash
sudo apt update
sudo apt install -y \
  python3-catkin-tools python3-numpy python3-opencv python3-yaml \
  libeigen3-dev libgflags-dev libgoogle-glog-dev \
  libprotobuf-dev protobuf-compiler
```

ROS 节点依赖由两个项目 `package.xml` 声明；Voxblox 源码和它需要的 Catkin 包已放在 `src/third_party/`，无需再从其他工作空间复制。

## 编译

```bash
cd Autonomous_exploration_framework_for_TABV
./build.sh
```

正常结果是 Catkin 完成 14 个功能/依赖包，并生成：

```text
devel/lib/voxblox_ros/tsdf_server
devel/lib/tabv_voxblox_reconstruction/voxblox_map_exporter.py
```

如果内存充足，可以临时提高并发数：

```bash
TABV_BUILD_JOBS=4 ./build.sh
```

## 运行

默认启动 Gazebo 服务端、自主探索、Voxblox 和 RViz：

```bash
cd Autonomous_exploration_framework_for_TABV
./run_simulation.sh
```

常用选项：

```bash
./run_simulation.sh --gazebo-gui  # 同时显示 Gazebo 窗口
./run_simulation.sh --no-rviz     # 不打开 RViz
./run_simulation.sh --manual      # 只启动场景和建图链，不自主遍历
```

RViz 中应能看到 Voxblox 三角网格、黄色地面路线、蓝色空中 TSP 路线、楼梯检测框和单帧 3D ToF 回波。

## 导出地图

自主探索完成后会自动导出。运行中也可在另一个终端执行：

```bash
cd Autonomous_exploration_framework_for_TABV
./save_map.sh
```

默认输出到 `results/maps/latest/`：

- `tabv_reconstruction.vxblx`：Voxblox TSDF 原生地图；
- `tabv_reconstruction.ply`：Marching Cubes 三角网格；
- `metadata.json`：分辨率、场景、坐标系和生成时间。

## 实机 3D ToF 接口

实机驱动需要发布 `sensor_msgs/Image`：

| 字段 | 要求 |
|---|---|
| encoding | `32FC1` |
| 尺寸 | 30 行 × 40 列 |
| 数值 | 真实径向距离，单位米 |
| 无效值 | `NaN` |
| `header.stamp` | 实际测距时刻 |
| 视场 | 水平 60°、垂直 60° |

仅启动 ToF 数组到点云/平面扫描的适配器：

```bash
source /opt/ros/noetic/setup.bash
source devel/setup.bash
roslaunch tabv_autonomous_exploration tof3d_hardware_adapter.launch \
  range_image_topic:=/your_driver/range_image \
  tof_frame:=laser3d_link
```

完整实机上车还需要提供已标定的相机—ToF 外参、`CameraInfo`、IMU/轮式里程计、上视/下视单点 ToF 以及对应的真实运动控制接口。

## 测试

```bash
cd Autonomous_exploration_framework_for_TABV
./test.sh
```

`test.sh` 会检查 Python 语法，并在不启动 Gazebo 的情况下验证 ToF 参数、Voxblox 接线、地面完成条件、空中补扫、楼梯几何和跨层恢复等关键契约。

### 当前快照验证记录

2026-08-14 在 Ubuntu 20.04 + ROS Noetic + Gazebo 11 上从空工作区验证：

- Python/集成契约测试：`35/35` 通过；
- Catkin 独立构建：`14/14` 包成功；
- Gazebo 无 RViz 启动：18 个项目节点正常上线；
- 3D ToF 运行输出：`40×30` 的 `32FC1`，实测约 `20 Hz`；
- Voxblox 点云输入、`generate_mesh`、`save_map` 和 `/tabv/reconstruction/save` 接口均正常建立。

## 已知限制

- ROS Noetic 已结束官方维护，当前仓库以 Ubuntu 20.04 + ROS Noetic 作为可复现基线。
- 楼梯路线在目标快照上曾完整执行成功，但尚没有足够多次独立回归来给出稳定成功率。
- NanoDet 验证集指标不等于真实相机效果，相机曝光、镜头畸变和安装外参仍需实机验证。
- 默认参数按 `30×40` ToF 和当前 TABV 机器人尺寸调整；更换机体或传感器后必须重新标定碰撞外形、离地高度和安全距离。
- ARM A76 上的长时实时性、动态人/宠物环境和重复上楼成功率仍需实机量化。

## 许可证与归属

项目自研集成包和地空探索包分别保留 BSD-3-Clause 与 Apache-2.0 许可证。`src/third_party/` 中每个上游项目保留自身许可证和版权声明；Gazebo 住宅家具资产的额外条款位于 `src/tabv_autonomous_exploration/models/RESIDENTIAL_ASSET_LICENSE.md`。详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
