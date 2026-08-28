# 双臂遥操作数据采集与 LeRobot 导出

本仓库提供一套 ROS 2 双臂机器人数据采集流程：记录遥操作期间的多相机图像、关节状态、TCP 位姿和左右夹爪数据，将异步 Raw 数据对齐为 Canonical episode，最后导出为 LeRobot v2.1 数据集。

## 数据流程

```text
ROS 2 topics
    │
    ▼
recorder_node ──► data_raw/ep_xxxxxx
                        │
                        ▼
           export_raw_to_canonical
                        │
                        ▼
              data_canonical/episodes/ep_xxxxxx
                        │
                        ▼
         export_canonical_to_lerobot
                        │
                        ▼
                   data_lerobot/ (v2.1)
```

主要节点：

- `recorder_node`：订阅机器人、相机和记录用夹爪话题，按 episode 保存 Raw 数据。
- `episode_marker`：选择任务并通过键盘控制开始、成功结束、失败结束和丢弃。
- `trajectory_arbiter`：可选的回位/遥操作轨迹仲裁节点；当前配置已停用。
- `export_raw_to_canonical`：按30 Hz时间轴对齐各路异步数据。
- `export_canonical_to_lerobot`：生成 LeRobot v2.1 Parquet、H.264视频和元数据。
- `qc_report`：生成基础 episode汇总；当前尚未执行 `qc_spec.yaml` 中的全部质量阈值。

## 当前数据定义

Canonical 中 `state.npy` 和 `action_abs.npy` 均为44维。默认导出到 LeRobot v2.1 时只保留双臂关节位置和夹爪，最终 `observation.state` 和 `action` 均为16维。`action` 来自下一帧 state，不包含 `action_delta`。

如果导出时加入 `--include-tcp`，LeRobot 的 `observation.state` 和 `action` 会变为30维，在默认16维后追加左右TCP位姿。

LeRobot 最终维度：

| 维度 | 内容 |
| --- | --- |
| 0–6 | 左臂7个关节位置 |
| 7 | 左夹爪PLC原始值 |
| 8–14 | 右臂7个关节位置 |
| 15 | 右夹爪PLC原始值 |

加入 `--include-tcp` 后的 LeRobot 30维：

| 维度 | 内容 |
| --- | --- |
| 0–6 | 左臂7个关节位置 |
| 7 | 左夹爪PLC原始值 |
| 8–14 | 右臂7个关节位置 |
| 15 | 右夹爪PLC原始值 |
| 16–22 | 左臂TCP位置与四元数 `x,y,z,qx,qy,qz,qw` |
| 23–29 | 右臂TCP位置与四元数 `x,y,z,qx,qy,qz,qw` |

Canonical 44维中间表示：

| 维度 | 内容 |
| --- | --- |
| 0–6 | 左臂7个关节位置 |
| 7–13 | 左臂7个关节速度 |
| 14–20 | 右臂7个关节位置 |
| 21–27 | 右臂7个关节速度 |
| 28–29 | 左、右夹爪PLC原始值 |
| 30–36 | 左臂TCP位置与四元数 `x,y,z,qx,qy,qz,qw` |
| 37–43 | 右臂TCP位置与四元数 `x,y,z,qx,qy,qz,qw` |

夹爪值保持PLC语义：`1`表示打开，`2`表示关闭；缺失值填充为 `1`。

## 当前主要话题

| 数据 | 话题 |
| --- | --- |
| 机器人关节状态 | `/joint_states` |
| 左臂TCP | `/planner/left_tcp_pose` |
| 右臂TCP | `/planner/right_tcp_pose` |
| 夹爪状态记录 | `/io_teleop/gripper_state_for_record` |
| 顶部相机 | `/top/image_raw` |
| episode事件 | `/episode_event` |
| 任务事件 | `/task_event` |

当前夹爪记录链路：

```text
/io_teleop/target_gripper_status
    -> nzlz_arm_robot_controller_node
    -> /io_teleop/gripper_state_for_record
    -> recorder_node 写入 gripper_state.jsonl
```

`/io_teleop/gripper_state_for_record` 的 `JointState.position` 顺序为 `right,left`，数值为Modbus语义：`1=打开`，`2=关闭`。配置中仍保留 YSRobot SDK `read_modbus` 和旧 ROS2 Modbus topic 示例，但当前默认不使用。

夹爪PLC寄存器：

- `9661`：左夹爪
- `9662`：右夹爪

所有话题、关节顺序、相机和存储配置以 [`robdata_recorder/configs`](robdata_recorder/configs) 中的YAML文件为准。

## 环境要求

- Ubuntu 22.04
- ROS 2 Humble
- Python 3.10
- FFmpeg，且包含 `libx264`
- Python包：NumPy、PyYAML、OpenCV、pandas、PyArrow

本机遥操作入口为：

```text
/home/pc/VLA/io_teleop_v3_YS_DualArm_ros2/run.sh
```

## 安装

进入工作空间并安装ROS依赖：

```bash
cd /home/pc/VLA/lerobot_data_collection
source /opt/ros/humble/setup.bash
source /home/pc/ysrobot_ws2/common/install/setup.bash
rosdep install --from-paths robdata_recorder --ignore-src -r -y
```

如果系统没有Python数据处理依赖：

```bash
python3 -m pip install --user pandas pyarrow pyyaml numpy opencv-python
```

编译并加载环境：

```bash
PYTHONNOUSERSITE=1 colcon build --packages-select robdata_recorder
source install/setup.bash
```

修改 `nodes/`、`configs/`、`setup.py` 或 `package.xml` 后，需要重新执行上述编译和 `source`。已经运行的节点还需重启才能加载新内容。

## 采集数据

先手动启动NZLZ遥操作，再启动采集和episode控制节点：

```bash
cd /home/pc/VLA/lerobot_data_collection
bash /home/pc/VLA/io_teleop_v3_YS_DualArm_ros2/run.sh

ros2 run robdata_recorder recorder_node
ros2 run robdata_recorder episode_marker
```

`episode_marker` 常用按键：

- `1`：选择当前配置的唯一任务。
- `空格`：未录制时开始episode；录制中再次按下则成功结束并保存。
- `f`：失败结束并保存。
- `d`：丢弃并删除当前episode。
- `v`：显示当前任务。
- `q`：退出；录制中应先按空格结束当前episode。

当前已停用双臂回位、轨迹源切换和遥操作进程托管。`episode_marker`退出时也不会停止遥操作。

## 数据转换

Raw转Canonical：

```bash
python3 -m robdata_recorder.nodes.export_raw_to_canonical \
  --raw_root data_raw \
  --out_root data_canonical \
  --recursive
```

Canonical转LeRobot v2.1：

```bash
python3 -m robdata_recorder.nodes.export_canonical_to_lerobot \
  --canonical_root data_canonical \
  --out_root data_lerobot \
  --recursive \
  --fps 30 \
  --chunks_size 1000 \
  --cameras top
```

Canonical转LeRobot v2.1，并追加TCP位姿为30维：

```bash
python3 -m robdata_recorder.nodes.export_canonical_to_lerobot \
  --canonical_root data_canonical \
  --out_root data_lerobot_tcp \
  --recursive \
  --fps 30 \
  --chunks_size 1000 \
  --cameras top \
  --include-tcp
```

导出器会检查：文件结构、Parquet字段、episode长度、全局索引连续性、相对时间戳以及视频文件是否存在。视频编码为H.264、像素格式为 `yuv420p`。

## 输出结构

```text
data_lerobot/
├── data/chunk-000/
│   ├── episode_000000.parquet
│   └── episode_000001.parquet
├── videos/chunk-000/
│   └── observation.images.top/episode_000000.mp4
└── meta/
    ├── info.json
    ├── tasks.jsonl
    ├── episodes.jsonl
    └── episodes_stats.jsonl
```

LeRobot v2.1中的 `timestamp` 是episode内相对时间 `frame_index / fps`；Raw和Canonical仍保留原始采集时间信息。

## 仓库目录

```text
robdata_recorder/
├── configs/                  # 采集、动作、状态、相机和存储配置
├── nodes/                    # ROS节点与数据导出程序
├── robdata_recorder/utils/   # 配置、IO、位姿和时间对齐工具
├── package.xml
└── setup.py
```

`build/`、`install/`、`log/`、`__pycache__/` 均为生成内容，已通过 `.gitignore` 排除。删除前三个目录后再次执行 `colcon build` 会自动重新生成。
