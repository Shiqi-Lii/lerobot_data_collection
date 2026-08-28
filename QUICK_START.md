# 快捷启动指令

## 1. 编译

修改程序或配置后执行：
其中 PYTHONNOUSERSITE=1 它让编译避开用户目录里不兼容的 Python 包
```bash
cd /home/pc/VLA/lerobot_data_collection
source /opt/ros/humble/setup.bash
# source /home/pc/ysrobot_ws2/common/install/setup.bash
PYTHONNOUSERSITE=1 colcon build --packages-select robdata_recorder
source install/setup.bash
```

只打开新终端、没有修改文件时，无需重新编译：

```bash
cd /home/pc/VLA/lerobot_data_collection
source install/setup.bash
```

启动相机
```bash
ros2 run v4l2_camera v4l2_camera_node --ros-args   -p video_device:=/dev/video6   -p pixel_format:=YUYV   -p image_size:="[640,480]"   -p output_encoding:=yuv422_yuy2   -r image_raw:=/top/image_raw

```
## 2. 启动遥操作与采集

终端1：

```bash
cd /home/pc/VLA/io_teleop_v3_YS_DualArm_ros2
bash run.sh
```

终端2：

```bash
cd /home/pc/VLA/lerobot_data_collection
source install/setup.bash
ros2 run robdata_recorder recorder_node
```

终端3：

```bash
cd /home/pc/VLA/lerobot_data_collection
source install/setup.bash
ros2 run robdata_recorder episode_marker
```

当前 `episode_marker` 不会启动、停止或重启遥操作，也不会执行双臂回位或切换轨迹源。

## 3. Episode按键

```text
1        选择当前配置的唯一任务
空格     开始采集 / 成功结束并保存（交替切换）
f        失败结束并保存
d        丢弃当前episode
v        查看当前任务
h        查看帮助
q        退出（先结束正在录制的episode）
```

## 4. Raw转Canonical

```bash
cd /home/pc/VLA/lerobot_data_collection
python3 -m robdata_recorder.nodes.export_raw_to_canonical \
  --raw_root data_raw \
  --out_root data_canonical \
  --recursive
```

只转换一个episode：

```bash
python3 -m robdata_recorder.nodes.export_raw_to_canonical \
  --raw_root data_raw \
  --out_root data_canonical \
  --episode ep_000001
```

## 5. Canonical转LeRobot v2.1

```bash
cd /home/pc/VLA/lerobot_data_collection
python3 -m robdata_recorder.nodes.export_canonical_to_lerobot \
  --canonical_root data_canonical \
  --out_root data_lerobot \
  --recursive \
  --fps 30 \
  --chunks_size 1000 \
  --cameras top
```

默认导出 `observation.state` 和 `action` 为16维：

```text
左臂7关节, 左夹爪, 右臂7关节, 右夹爪
```

如果需要在16维后追加左右TCP位姿，加入 `--include-tcp`，导出为30维：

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

30维顺序：

```text
0:7     左臂7关节
7       左夹爪
8:15    右臂7关节
15      右夹爪
16:23   左TCP x,y,z,qx,qy,qz,qw
23:30   右TCP x,y,z,qx,qy,qz,qw
```

## 6. 常用检查

检查话题：

```bash
ros2 topic list -t
ros2 topic hz /joint_states
ros2 topic hz /top/image_raw
ros2 topic hz /io_teleop/gripper_state_for_record
```

当前夹爪状态通过 `/io_teleop/gripper_state_for_record` 记录。该topic由 `nzlz_arm_robot_controller_node` 收到 `/io_teleop/target_gripper_status` 后转发，数值已是Modbus语义。

配置中仍保留旧的 `read_modbus` 和 ROS2 Modbus topic 示例，但当前默认不使用。

夹爪数值：`1=打开`，`2=关闭`。

## 7. 完整清理后重编译

只在怀疑编译缓存或安装残留时使用：

```bash
cd /home/pc/VLA/lerobot_data_collection
rm -rf build install log
source /opt/ros/humble/setup.bash
# source /home/pc/ysrobot_ws2/common/install/setup.bash
PYTHONNOUSERSITE=1 colcon build --packages-select robdata_recorder
source install/setup.bash
```
