# 收到start/stop,创建episode目录，保存imgs/state/action

import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional, List

import cv2
import numpy as np

import rclpy
from rclpy.node import Node

from std_msgs.msg import String
from std_msgs.msg import UInt8
from sensor_msgs.msg import Image, JointState
from geometry_msgs.msg import PoseStamped

from robdata_recorder.utils.config import SpecBundle, is_empty_topic
from robdata_recorder.utils.io import write_json, append_jsonl

try:
    from interfaces.msg import Modbus
except ImportError:
    Modbus = None


def resolve_cfg_dir() -> str:
    env_cfg = os.getenv("RECORDER_CFG_DIR")
    candidates: List[str] = []
    if env_cfg and env_cfg.strip():
        candidates.append(os.path.abspath(os.path.expanduser(env_cfg.strip())))
    candidates.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs")))
    try:
        from ament_index_python.packages import get_package_share_directory

        candidates.append(os.path.join(get_package_share_directory("robdata_recorder"), "configs"))
    except Exception:
        pass
    candidates.append(os.path.abspath(os.path.join(os.getcwd(), "robdata_recorder", "configs")))
    for cfg_dir in candidates:
        if os.path.isfile(os.path.join(cfg_dir, "camera_spec.yaml")):
            return cfg_dir
    raise FileNotFoundError("Cannot locate config directory. Tried: " + ", ".join(candidates))


class Recorder(Node):
    def __init__(self):
        super().__init__("robdata_recorder")

        cfg_dir = resolve_cfg_dir()
        self.spec = SpecBundle.from_dir(cfg_dir)

        self.raw_root = self.spec.storage.get("raw_storage", {}).get("root_dir", "data_raw")
        self.raw_root = os.path.abspath(self.raw_root)
        os.makedirs(self.raw_root, exist_ok=True)

        # episode 状态（是否录制中、当前ep id、目录等）
        self.ep_active = False
        self.ep_id = self.get_last_ep_id()  # 启动时自动续号
        self.ep_dir = ""  # 当前episode路径
        self.ep_meta: Dict[str, Any] = {}
        self.t_start_wall: Optional[float] = None
        self.t_stop_wall: Optional[float] = None

        # 后续订阅topic后，把每条记录append到这里
        self.buf_joint = []  # 关节状态
        self.buf_tcp_pose = []  # 末端位姿状态
        self.buf_action_cmd = []  # 现在是将trajectory当作控制命令
        self.buf_gripper_state = []  # 爪子状态
        self.buf_gripper_cmd = []  # 爪子控制命令，现在是将爪子状态当作控制命令

        self.image_frame_counters: Dict[str, int] = {}  # 每个相机一个计数器
        self.image_index_buffers: Dict[str, list] = {}  # 每个相机一个索引缓存，用于记录时间戳与文件名

        self.latest_gripper_state_left_raw: Optional[str] = None  # 保存最近一次观测到的左爪原始状态
        self.latest_gripper_state_right_raw: Optional[str] = None 
        self.latest_gripper_cmd_left_raw: Optional[str] = None
        self.latest_gripper_cmd_right_raw: Optional[str] = None
        self.gripper_robot = None
        self.gripper_modbus_timer = None
        self.gripper_modbus_warned = False

        self.subsriptions = []

        # task config
        task_cfg = self.spec.episode.get("task", {})
        self.task_table = task_cfg.get("task_table", {})
        if not self.task_table:
            raise RuntimeError("No task configured in episode_spec.yaml task_table")
        self.current_task_id = next(iter(self.task_table.keys()))
        initial_item = self.task_table[self.current_task_id]
        self.current_instruction = str(initial_item.get("instruction", ""))

        # subscribe episode_event
        ep_topic = self.spec.episode.get("episode_event", {}).get("topic", "/episode_event")  # 读取topic
        self.sub_ep = self.create_subscription(String, ep_topic, self.on_episode_event, 10) # 创建对/episode_event的订阅
        self.subsriptions.append(self.sub_ep)

        # subscribe task_event
        task_topic = task_cfg.get("task_topic", "/task_event")
        self.sub_task = self.create_subscription(String, task_topic, self.on_task_event, 10)
        self.subsriptions.append(self.sub_task)
        
        self.setup_camera_subscriptions()
        self.setup_state_subscriptions()
        # CMD streams are no longer recorded. Keep this subscription logic available
        # for future recovery, but do not enable it during state-only collection.
        # self.setup_action_subscriptions()
        self.setup_gripper_modbus_reader()
        
        self.get_logger().info(f"Recorder started. cfg_dir={cfg_dir}, raw_root={self.raw_root}")
        self.get_logger().info(f"Resume episode id from existing raw_root, current max ep_id={self.ep_id}")
        self.get_logger().info(
            f"Task loaded: task_id={self.current_task_id}, instruction={self.current_instruction}"
        )
        # self.get_logger().info("Minimal mode: only listens episode_event; streams are placeholders.")

    def destroy_node(self) -> bool:
        if self.gripper_robot is not None:
            try:
                self.gripper_robot.disconnect()
            except Exception as e:
                self.get_logger().warn(f"[gripper_modbus] disconnect failed: {e}")
            self.gripper_robot = None
        return super().destroy_node()
    
    # 扫描 raw_root 下已有的 ep_* 目录，返回当前最大的 ep_id
    def get_last_ep_id(self) -> int:
        max_id = 0
        if not os.path.exists(self.raw_root):
            return 0
        
        for name in os.listdir(self.raw_root):
            if not name.startswith("ep_"):
                continue
            suffix = name[3:]
            if suffix.isdigit():
                max_id = max(max_id, int(suffix))
        
        return max_id
    
    # subscribe camera
    def setup_camera_subscriptions(self) -> None:
        cameras = self.spec.camera.get("cameras", [])
        for camera in cameras:
            camera_name = camera.get("name", "unknown_camera")
            camera_topic = camera.get("topic", "")
            msg_type = camera.get("msg_type", "")
            if is_empty_topic(camera_topic):
                self.get_logger().warn(f"[camera] skip {camera_name}: empty topic")
                continue
            if msg_type != "sensor_msgs/msg/Image":
                self.get_logger().warn(f"[camera] skip {camera_name}: unsupported msg_type={msg_type}") 
                continue
            self.image_frame_counters[camera_name] = 0
            self.image_index_buffers[camera_name] = []
            sub = self.create_subscription(
                Image, 
                camera_topic, 
                lambda msg, c=camera_name:self.on_image(msg, c), # 用 lambda 把相机名 cam_name 绑定进回调函数
                10)  #创建相机订阅
            self.subsriptions.append(sub)
            self.get_logger().info(f"[camera] subscribed: {camera_name} <- {camera_topic}")

    # subscribe state
    def setup_state_subscriptions(self) -> None:
        joint_cfg = self.spec.state.get("joint_states", {}) 
        joint_topic = joint_cfg.get("topic", "") 
        joint_type = joint_cfg.get("msg_type", "") 
        if (not is_empty_topic(joint_topic)) and (joint_type == "sensor_msgs/msg/JointState"):
            sub = self.create_subscription(
                JointState,
                joint_topic,
                self.on_joint_state,
                50,
            )
            self.subsriptions.append(sub)
            self.get_logger().info(f"[state] subscribed joint_state <- {joint_topic}")
        
        ee_cfg = self.spec.state.get("ee_pose", {}) 
        if ee_cfg.get("enabled", False):
            for side in ["left", "right"]:
                side_cfg = ee_cfg.get(side, {})
                topic = side_cfg.get("topic", "")
                msg_type = side_cfg.get("msg_type", "")
                if is_empty_topic(topic):
                    self.get_logger().warn(f"[state] skip ee_pose {side}: empty topic")
                    continue
                if msg_type != "geometry_msgs/msg/PoseStamped":
                    self.get_logger().warn(f"[state] skip ee_pose {side}: unsupported msg_type={msg_type}")
                    continue
                sub = self.create_subscription(
                    PoseStamped,
                    topic,
                    lambda msg, s=side: self.on_tcp_pose(msg, s),  # 用 lambda 固定 left/right
                    20,
                )
                self.subsriptions.append(sub)
                self.get_logger().info(f"[state] subscribed tcp_pose {side} <- {topic}")

        gripper_cfg = self.spec.state.get("gripper_state", {})
        if gripper_cfg.get("enabled", False):
            if self.gripper_uses_sdk_modbus(gripper_cfg):
                self.get_logger().info("[state] gripper_state uses YSRobot SDK read_modbus")
                return
            topic = gripper_cfg.get("topic", "")
            msg_type = gripper_cfg.get("msg_type", "")
            if (
                self.gripper_uses_teleop_joint_state(gripper_cfg)
                and (not is_empty_topic(topic))
                and msg_type == "sensor_msgs/msg/JointState"
            ):
                sub = self.create_subscription(
                    JointState,
                    topic,
                    self.on_gripper_state_teleop_joint_state,
                    50,
                )
                self.subsriptions.append(sub)
                self.get_logger().info(f"[state] subscribed gripper_state teleop JointState <- {topic}")
            elif (not is_empty_topic(topic)) and (msg_type == "interfaces/msg/Modbus"):
                if Modbus is None:
                    self.get_logger().error("[state] cannot subscribe gripper_state: interfaces.msg.Modbus is not available")
                    return
                sub = self.create_subscription(
                    Modbus,
                    topic,
                    self.on_gripper_state,
                    50,
                )
                self.subsriptions.append(sub)
                self.get_logger().info(f"[state] subscribed gripper_state <- {topic}")
            elif (not is_empty_topic(topic)) and (msg_type == "std_msgs/msg/UInt8"):
                sub = self.create_subscription(
                    UInt8,
                    topic,
                    self.on_gripper_state_uint8,
                    50,
                )
                self.subsriptions.append(sub)
                self.get_logger().info(f"[state] subscribed gripper_state(UInt8) <- {topic}")
            else:
                self.get_logger().warn(
                    f"[state] skip gripper_state: unsupported source_type={gripper_cfg.get('source_type')} "
                    f"topic={topic} msg_type={msg_type}"
                )

    # subscribe action
    def setup_action_subscriptions(self) -> None:
        action_src = self.spec.action.get("action_source", {})
        joint_cfg = action_src.get("joint_states", {})
        joint_topic = joint_cfg.get("topic", "")
        joint_type = joint_cfg.get("msg_type", "")
        if (not is_empty_topic(joint_topic)) and (joint_type == "sensor_msgs/msg/JointState"):
            sub = self.create_subscription(
                JointState,
                joint_topic,
                self.on_action_cmd,
                50,
            )
            self.subsriptions.append(sub)
            self.get_logger().info(f"[action] subscribed joint_state <- {joint_topic}")
        
        gripper_cfg = action_src.get("gripper_cmd_abs", {})
        if gripper_cfg.get("enabled", False):
            if self.gripper_uses_sdk_modbus(gripper_cfg):
                self.get_logger().info("[action] gripper_cmd follows YSRobot SDK read_modbus state")
                return
            topic = gripper_cfg.get("topic", "")
            msg_type = gripper_cfg.get("msg_type", "")
            if (
                self.gripper_uses_teleop_joint_state(gripper_cfg)
                and (not is_empty_topic(topic))
                and msg_type == "sensor_msgs/msg/JointState"
            ):
                sub = self.create_subscription(
                    JointState,
                    topic,
                    self.on_gripper_cmd_teleop_joint_state,
                    50,
                )
                self.subsriptions.append(sub)
                self.get_logger().info(f"[action] subscribed gripper_cmd teleop JointState <- {topic}")
            elif (not is_empty_topic(topic)) and (msg_type == "interfaces/msg/Modbus"):
                if Modbus is None:
                    self.get_logger().error("[action] cannot subscribe gripper_cmd: interfaces.msg.Modbus is not available")
                    return
                sub = self.create_subscription(
                    Modbus,
                    topic,
                    self.on_gripper_cmd,
                    50,
                )
                self.subsriptions.append(sub)
                self.get_logger().info(f"[action] subscribed gripper_cmd <- {topic}")
            elif (not is_empty_topic(topic)) and (msg_type == "std_msgs/msg/UInt8"):
                sub = self.create_subscription(
                    UInt8,
                    topic,
                    self.on_gripper_cmd_uint8,
                    50,
                )
                self.subsriptions.append(sub)
                self.get_logger().info(f"[action] subscribed gripper_cmd(UInt8) <- {topic}")
            else:
                self.get_logger().warn(
                    f"[action] skip gripper_cmd: unsupported source_type={gripper_cfg.get('source_type')} "
                    f"topic={topic} msg_type={msg_type}"
                )

        
    # 生成下一个episode的目录名
    def next_episode_dir(self) -> str:
        prefix = self.spec.episode.get("naming", {}).get("episode_prefix", "ep_")
        zpad = int(self.spec.episode.get("naming", {}).get("zero_pad", 6))
        name = f"{prefix}{self.ep_id:0{zpad}d}"
        return os.path.join(self.raw_root, name)
    
    # 清空所有缓存，开始新episode时调用
    def reset_buffers(self):
        self.buf_joint.clear()
        self.buf_tcp_pose.clear()
        self.buf_gripper_state.clear()

        self.buf_action_cmd.clear()
        self.buf_gripper_cmd.clear()

        for camera_name in self.image_index_buffers.keys():
            self.image_index_buffers[camera_name].clear()
            self.image_frame_counters[camera_name] = 0
        self.latest_gripper_state_left_raw = None
        self.latest_gripper_state_right_raw = None
        self.latest_gripper_cmd_left_raw = None
        self.latest_gripper_cmd_right_raw = None

    def ros_time_to_float(self, stamp) -> float:
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9
    
    def map_gripper_value(self, raw_value: Optional[str], value_map: Dict[str, str], output_values: Dict[str, float]) -> float:
        if raw_value is None:
            return float(output_values.get("default", 1.0))
        if raw_value == value_map.get("open"):
            return float(output_values.get("open", 1.0))
        if raw_value == value_map.get("closed"):
            return float(output_values.get("closed", 2.0))
        return float(output_values.get("default", 1.0))

    def extract_gripper_val_from_modbus(self, msg, left_key: str, right_key: str):
        left_val = None
        right_val = None
        names = list(msg.in_out)
        values = list(msg.values)

        for i, name in enumerate(names):
            if i >= len(values):
                break
            if name == left_key:
                left_val = str(values[i])
            elif name == right_key:
                right_val = str(values[i])

        return left_val, right_val

    @staticmethod
    def gripper_uses_sdk_modbus(gripper_cfg: Dict[str, Any]) -> bool:
        source_type = str(gripper_cfg.get("source_type", "")).strip().lower()
        return source_type in {"ysrobot_modbus", "sdk_modbus", "read_modbus"}

    @staticmethod
    def gripper_uses_teleop_joint_state(gripper_cfg: Dict[str, Any]) -> bool:
        source_type = str(gripper_cfg.get("source_type", "")).strip().lower()
        return source_type in {"teleop_gripper_status", "io_teleop_gripper_status", "joint_state_gripper"}

    def teleop_gripper_raw_values(self, msg: JointState, gripper_cfg: Dict[str, Any]):
        positions = list(msg.position)
        order = list(gripper_cfg.get("position_order", ["right", "left"]))
        open_value = float(gripper_cfg.get("teleop_open_value", 0.0))
        value_map = gripper_cfg.get("value_map", {})
        open_raw = str(value_map.get("open", "1"))
        closed_raw = str(value_map.get("closed", "2"))

        by_side = {}
        for i, side in enumerate(order):
            if i >= len(positions):
                break
            side_key = str(side).strip().lower()
            raw_value = open_raw if abs(float(positions[i]) - open_value) < 1e-6 else closed_raw
            by_side[side_key] = raw_value

        return by_side.get("left"), by_side.get("right")

    def setup_gripper_modbus_reader(self) -> None:
        gripper_cfg = self.spec.state.get("gripper_state", {})
        if not gripper_cfg.get("enabled", False) or not self.gripper_uses_sdk_modbus(gripper_cfg):
            return

        try:
            self.gripper_robot = self.connect_ysrobot(gripper_cfg)
        except Exception as e:
            self.get_logger().error(f"[gripper_modbus] YSRobot connection failed: {e}")
            return

        expected_hz = float(gripper_cfg.get("expected_hz", self.spec.state.get("timebase_hz", 30)))
        period = 1.0 / max(expected_hz, 1.0)
        self.gripper_modbus_timer = self.create_timer(period, self.poll_gripper_modbus)
        self.get_logger().info(
            "[gripper_modbus] polling read_modbus "
            f"left={gripper_cfg.get('left_modbus_address')}, "
            f"right={gripper_cfg.get('right_modbus_address')}, hz={expected_hz:g}"
        )

    def connect_ysrobot(self, gripper_cfg: Dict[str, Any]):
        sdk_path = str(Path(gripper_cfg.get("ysrobot_sdk_path", "/home/pc/VLA/python_sdk")).expanduser())
        if sdk_path not in sys.path:
            sys.path.insert(0, sdk_path)
        try:
            from ysrobot import RobotClient
        except ImportError as exc:
            raise RuntimeError(f"YSRobot SDK is not available from {sdk_path}") from exc

        robot = RobotClient(
            str(gripper_cfg.get("ysrobot_host", "192.168.2.123")),
            port=int(gripper_cfg.get("ysrobot_port", 5010)),
            timeout_ms=int(gripper_cfg.get("ysrobot_timeout_ms", 5000)),
        )
        result = robot.login(
            str(gripper_cfg.get("ysrobot_login_level", "L4")),
            str(gripper_cfg.get("ysrobot_login_pin", "admin")),
        )
        if not result:
            raise RuntimeError(f"YSRobot login failed: {result.message}")
        result = robot.connect()
        if not result:
            raise RuntimeError(f"YSRobot connect failed: {result.message}")
        return robot

    def read_gripper_modbus_values(self, gripper_cfg: Dict[str, Any]) -> Dict[int, int]:
        left_addr = int(gripper_cfg.get("left_modbus_address", 9661))
        right_addr = int(gripper_cfg.get("right_modbus_address", 9662))
        start = min(left_addr, right_addr)
        count = max(left_addr, right_addr) - start + 1
        registers = self.gripper_robot.device.read_modbus(start, count)
        return {int(reg.address): int(reg.value) for reg in registers}

    def poll_gripper_modbus(self) -> None:
        if not self.ep_active or self.gripper_robot is None:
            return

        gripper_cfg = self.spec.state.get("gripper_state", {})
        # CMD streams are no longer recorded. Keep the config access here as a
        # reminder of the old gripper_cmd mirroring path.
        # action_gripper_cfg = self.spec.action.get("action_source", {}).get("gripper_cmd_abs", {})
        try:
            t_read_start = time.time()
            values_by_address = self.read_gripper_modbus_values(gripper_cfg)
            t_read_end = time.time()
        except Exception as e:
            if not self.gripper_modbus_warned:
                self.get_logger().warn(f"[gripper_modbus] read_modbus failed: {e}")
                self.gripper_modbus_warned = True
            return

        left_addr = int(gripper_cfg.get("left_modbus_address", 9661))
        right_addr = int(gripper_cfg.get("right_modbus_address", 9662))
        left_val = values_by_address.get(left_addr)
        right_val = values_by_address.get(right_addr)
        if left_val is None and right_val is None:
            return

        now = 0.5 * (t_read_start + t_read_end)
        read_latency_ms = (t_read_end - t_read_start) * 1000.0
        if left_val is not None:
            self.latest_gripper_state_left_raw = str(left_val)
            self.latest_gripper_cmd_left_raw = str(left_val)
        if right_val is not None:
            self.latest_gripper_state_right_raw = str(right_val)
            self.latest_gripper_cmd_right_raw = str(right_val)

        value_map = gripper_cfg.get("value_map", {})
        output_values = gripper_cfg.get("output_values", {})
        state_row = {
            "t_wall": now,
            "source": "ysrobot_read_modbus",
            "left_modbus_address": left_addr,
            "right_modbus_address": right_addr,
            "read_latency_ms": read_latency_ms,
            "gripper_left_raw": self.latest_gripper_state_left_raw,
            "gripper_right_raw": self.latest_gripper_state_right_raw,
            "gripper_left": self.map_gripper_value(self.latest_gripper_state_left_raw, value_map, output_values),
            "gripper_right": self.map_gripper_value(self.latest_gripper_state_right_raw, value_map, output_values),
        }
        self.buf_gripper_state.append(state_row)

        # if action_gripper_cfg.get("enabled", False) and self.gripper_uses_sdk_modbus(action_gripper_cfg):
        #     action_value_map = action_gripper_cfg.get("value_map", value_map)
        #     action_output_values = action_gripper_cfg.get("output_values", output_values)
        #     self.buf_gripper_cmd.append({
        #         "t_wall": now,
        #         "source": "ysrobot_read_modbus",
        #         "left_modbus_address": left_addr,
        #         "right_modbus_address": right_addr,
        #         "read_latency_ms": read_latency_ms,
        #         "gripper_left_raw": self.latest_gripper_cmd_left_raw,
        #         "gripper_right_raw": self.latest_gripper_cmd_right_raw,
        #         "gripper_left": self.map_gripper_value(
        #             self.latest_gripper_cmd_left_raw, action_value_map, action_output_values
        #         ),
        #         "gripper_right": self.map_gripper_value(
        #             self.latest_gripper_cmd_right_raw, action_value_map, action_output_values
        #         ),
        #         "semantics": "executed_gripper_modbus_state",
        #     })
    
    # episode_event 回调
    def on_episode_event(self, msg: String) -> None:
        event = msg.data.strip()
        if event == "start":
            self.start_episode()
        elif event in ("stop_success", "stop_fail"):
            self.stop_episode(success=(event == "stop_success"))
        elif event == "discard":
            self.discard_episode()
        else:
            self.get_logger().warn(f"Unknown episode_event: {event} (ignore)")

    # task_event 回调
    def on_task_event(self, msg: String) -> None:
        if self.ep_active:
            self.get_logger().warn(f"Cannot change task while recording. Ignore task_event.")
            return
        
        task_id = msg.data.strip()
        if not task_id:
            self.get_logger().warn(f"Empty task received. Ignore.")
            return
        
        if task_id not in self.task_table:
            self.get_logger().warn(f"Unknown task: {task_id}. Ignore.")
            return
        
        item = self.task_table[task_id]
        self.current_task_id = task_id
        self.current_instruction = item.get("instruction", "")

        self.get_logger().info(
            f"Current task updated: task_id={self.current_task_id},"
            f"Instruction={self.current_instruction}"
        )

    # 开始episode
    def start_episode(self) -> None:
        if self.ep_active:
            self.get_logger().warn("Episode already active, ignoring start.")
            return
        
        self.ep_id += 1
        self.ep_dir = self.next_episode_dir()
        os.makedirs(self.ep_dir, exist_ok=True)
        os.makedirs(os.path.join(self.ep_dir, "streams"), exist_ok=True)
        os.makedirs(os.path.join(self.ep_dir, "images"), exist_ok=True)
        for camera_name in self.image_frame_counters.keys():
            os.makedirs(os.path.join(self.ep_dir, "images", camera_name), exist_ok=True)

        self.reset_buffers()
        self.ep_active = True
        self.t_start_wall = time.time()

        # 写meta,将各spec版本写进去，可追溯
        self.ep_meta = {  # 构造字典
            "episode_id": self.ep_id,  # episode编号
            "start_wall_time": self.t_start_wall,  # 开始时间
            "spec_versions": {  # spec版本集合（bundle）
                "camera": self.spec.camera.get("version"),
                "state": self.spec.state.get("version"),
                "action": self.spec.action.get("version"),
                "timebase": self.spec.timebase.get("version"),
                "episode": self.spec.episode.get("version"),
                "frame": self.spec.frame.get("version"),
                "storage": self.spec.storage.get("version"),
                "qc": self.spec.qc.get("version"),
            },
            "task_id": self.current_task_id,  # task_id
            "instruction": self.current_instruction,  # 指令
            "operator_id": "luze",  # 操作员
            "robot_id": "yongsun",  # 机器人编号
            "camera_setup_version": "0.3.0",  # 相机安装版本
            "controller_version": "0.3.0",  # 控制器版本
        }
        write_json(os.path.join(self.ep_dir, "meta.json"), self.ep_meta)
        self.get_logger().info(
            f"Starting episode with task_id={self.current_task_id},"
            f"instruction={self.current_instruction}"
        )
        self.get_logger().info(f"Episode START: {self.ep_dir}")

    def stop_episode(self, success: bool) -> None:
        if not self.ep_active:
            self.get_logger().warn("No activate episode, ignore stop.")
            return
        
        self.t_stop_wall = time.time()
        self.ep_active = False

        # 将缓存写成jsonl
        append_jsonl(os.path.join(self.ep_dir, "streams", "joint_states.jsonl"), self.buf_joint)  # 写 joint_states 缓存
        append_jsonl(os.path.join(self.ep_dir, "streams", "tcp_pose.jsonl"), self.buf_tcp_pose)  # 写 tcp pose 缓存
        append_jsonl(os.path.join(self.ep_dir, "streams", "gripper_state.jsonl"), self.buf_gripper_state)  # 写 gripper state 缓存
        # CMD streams are no longer written during state-only collection.
        # append_jsonl(os.path.join(self.ep_dir, "streams", "action_cmd.jsonl"), self.buf_action_cmd)  # 写 action 命令缓存
        # append_jsonl(os.path.join(self.ep_dir, "streams", "gripper_cmd.jsonl"), self.buf_gripper_cmd)  # 写 gripper cmd 缓存

        for camera_name, rows in self.image_index_buffers.items():
            append_jsonl(os.path.join(self.ep_dir, "streams", f"{camera_name}_images_index.jsonl"), rows)  # 写该相机的图像索引文件

        self.ep_meta["stop_wall_time"] = self.t_stop_wall
        self.ep_meta["duration_sec"] = float(self.t_stop_wall - self.t_start_wall)
        self.ep_meta["success"] = bool(success)

        if not success:
            self.ep_meta["failure_reason"] = ""

        write_json(os.path.join(self.ep_dir, "meta.json"), self.ep_meta)

        self.get_logger().info(
            f"Episode STOP: success={success}, duration={self.ep_meta['duration_sec']: .2f}s, dir={self.ep_dir}"
        )

    def discard_episode(self) -> None:
        if not self.ep_active:
            self.get_logger().warn("No activate episode, ignore discard.")
            return

        discard_dir = self.ep_dir
        discarded_id = self.ep_id
        self.ep_active = False
        self.t_stop_wall = time.time()
        self.reset_buffers()

        if discard_dir and os.path.isdir(discard_dir):
            try:
                shutil.rmtree(discard_dir)
                # Reuse the discarded episode id on next start.
                self.ep_id = max(0, discarded_id - 1)
                self.get_logger().info(f"Episode DISCARD: removed dir={discard_dir}")
            except Exception as e:
                self.get_logger().error(f"Episode DISCARD failed to remove dir={discard_dir}, err={e}")
        else:
            self.get_logger().warn(f"Episode DISCARD: dir not found, skip remove: {discard_dir}")

    # 处理图像信息
    @staticmethod
    def image_msg_to_bgr(msg: Image) -> np.ndarray:
        """Convert common 8-bit ROS Image encodings without cv_bridge."""
        encoding = msg.encoding.lower()
        channels_by_encoding = {
            "mono8": 1,
            "rgb8": 3,
            "bgr8": 3,
            "rgba8": 4,
            "bgra8": 4,
            "yuv422_yuy2": 2,
            "yuyv": 2,
            "yuy2": 2,
        }
        if encoding not in channels_by_encoding:
            raise ValueError(f"unsupported image encoding: {msg.encoding}")

        channels = channels_by_encoding[encoding]
        row_bytes = int(msg.width) * channels
        if int(msg.step) < row_bytes:
            raise ValueError(f"invalid image step={msg.step}, expected at least {row_bytes}")
        expected_bytes = int(msg.height) * int(msg.step)
        data = np.frombuffer(msg.data, dtype=np.uint8)
        if data.size < expected_bytes:
            raise ValueError(f"image data too short: {data.size} < {expected_bytes}")

        rows = data[:expected_bytes].reshape(int(msg.height), int(msg.step))
        image = rows[:, :row_bytes].reshape(int(msg.height), int(msg.width), channels)
        if encoding == "rgb8":
            return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if encoding == "rgba8":
            return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        if encoding == "bgra8":
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        if encoding == "mono8":
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if encoding in {"yuv422_yuy2", "yuyv", "yuy2"}:
            return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_YUY2)
        return image.copy()

    def on_image(self, msg: Image, camera_name: str) -> None:
        if not self.ep_active:
            return
        try:
            cv_img = self.image_msg_to_bgr(msg)
            frame_idx = self.image_frame_counters[camera_name]
            file_name = f"{frame_idx:06d}.jpg"
            file_path = os.path.join(self.ep_dir, "images", camera_name, file_name)
            cv2.imwrite(file_path, cv_img)
            t_ros = self.ros_time_to_float(msg.header.stamp)
            self.image_index_buffers[camera_name].append({
                "t_ros": t_ros,
                "frame_idx": frame_idx,
                "file": os.path.join("images", camera_name, file_name),
            })
            self.image_frame_counters[camera_name] += 1
        except Exception as e:
            self.get_logger().error(f"[image] failed to save {camera_name}: {e}")
    
    # 处理joint state
    def on_joint_state(self, msg: JointState) -> None:
        if not self.ep_active:
            return
        row = {
            "t_ros": self.ros_time_to_float(msg.header.stamp),
            "name": list(msg.name),
            "q": list(msg.position),
            "dq": list(msg.velocity),
            "effort": list(msg.effort),
        }
        self.buf_joint.append(row)
    
    def on_tcp_pose(self, msg: PoseStamped, side: str) -> None:
        if not self.ep_active:
            return
        row = {  
            "t_ros": self.ros_time_to_float(msg.header.stamp),  # ROS 时间戳
            "side": side,  
            "frame_id": msg.header.frame_id,  
            "pos": [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],  
            "quat": [msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w],  
        }
        self.buf_tcp_pose.append(row)

    def on_gripper_state(self, msg) -> None:
        if not self.ep_active:
            return
        gripper_cfg = self.spec.state.get("gripper_state", {})
        left_key = gripper_cfg.get("mapping", {}).get("left_key", "an_out_d9710")
        right_key = gripper_cfg.get("mapping", {}).get("right_key", "an_out_d9711")
        value_map = gripper_cfg.get("value_map", {})
        output_values = gripper_cfg.get("output_values", {})

        left_val, right_val = self.extract_gripper_val_from_modbus(msg, left_key, right_key)

        if left_val is None and right_val is None:
            return

        if left_val is not None:
            self.latest_gripper_state_left_raw = left_val
        if right_val is not None:
            self.latest_gripper_state_right_raw = right_val

        row = {
            "t_wall": time.time(),
            "source": "ros2_modbus_topic",
            "gripper_left_raw": self.latest_gripper_state_left_raw,
            "gripper_right_raw": self.latest_gripper_state_right_raw,
            "gripper_left": self.map_gripper_value(self.latest_gripper_state_left_raw, value_map, output_values),
            "gripper_right": self.map_gripper_value(self.latest_gripper_state_right_raw, value_map, output_values),
        }
        self.buf_gripper_state.append(row)

    def on_gripper_state_uint8(self, msg: UInt8) -> None:
        if not self.ep_active:
            return
        gripper_cfg = self.spec.state.get("gripper_state", {})
        side = str(gripper_cfg.get("side", "left")).strip().lower()
        raw_val = str(int(msg.data))
        val = float(msg.data)

        if side == "right":
            self.latest_gripper_state_right_raw = raw_val
            gripper_right = val
            gripper_left = 1.0 if self.latest_gripper_state_left_raw is None else float(self.latest_gripper_state_left_raw)
        else:
            self.latest_gripper_state_left_raw = raw_val
            gripper_left = val
            gripper_right = 1.0 if self.latest_gripper_state_right_raw is None else float(self.latest_gripper_state_right_raw)

        row = {
            "t_wall": time.time(),
            "source": "ros2_uint8_topic",
            "gripper_left_raw": self.latest_gripper_state_left_raw,
            "gripper_right_raw": self.latest_gripper_state_right_raw,
            "gripper_left": gripper_left,
            "gripper_right": gripper_right,
        }
        self.buf_gripper_state.append(row)

    def on_gripper_state_teleop_joint_state(self, msg: JointState) -> None:
        if not self.ep_active:
            return
        gripper_cfg = self.spec.state.get("gripper_state", {})
        value_map = gripper_cfg.get("value_map", {})
        output_values = gripper_cfg.get("output_values", {})

        left_val, right_val = self.teleop_gripper_raw_values(msg, gripper_cfg)
        if left_val is None and right_val is None:
            self.get_logger().warning("Invalid teleop gripper state: expected JointState.position with left/right values")
            return

        if left_val is not None:
            self.latest_gripper_state_left_raw = left_val
        if right_val is not None:
            self.latest_gripper_state_right_raw = right_val

        row = {
            "t_wall": time.time(),
            "source": "io_teleop_target_gripper_status",
            "topic": gripper_cfg.get("topic", "/io_teleop/target_gripper_status"),
            "position_order": list(gripper_cfg.get("position_order", ["right", "left"])),
            "position": list(msg.position),
            "gripper_left_raw": self.latest_gripper_state_left_raw,
            "gripper_right_raw": self.latest_gripper_state_right_raw,
            "gripper_left": self.map_gripper_value(self.latest_gripper_state_left_raw, value_map, output_values),
            "gripper_right": self.map_gripper_value(self.latest_gripper_state_right_raw, value_map, output_values),
        }
        t_ros = self.ros_time_to_float(msg.header.stamp)
        if t_ros > 0.0:
            row["t_ros"] = t_ros
        self.buf_gripper_state.append(row)
    
    def on_action_cmd(self, msg: JointState) -> None:
        if not self.ep_active:
            return
        # points = []  # 用来保存轨迹点列表
        # for p in msg.points:
        #     points.append({  # 每个 point 记录成一个 dict
        #         "positions": list(p.positions),  # 目标关节角
        #         "velocities": list(p.velocities),  # 目标关节速度
        #         "accelerations": list(p.accelerations),  # 目标关节加速度
        #         "effort": list(p.effort),  # effort
        #         "time_from_start_sec": float(p.time_from_start.sec) + float(p.time_from_start.nanosec) * 1e-9,  # 该点相对轨迹起点的时间
        #     })
        # row = {  
        #     "t_wall": time.time(),  # 这里先用 wall time 记录收到 action 的时间（因为 JointTrajectory 没有 header）
        #     "side": side,  
        #     "joint_names": list(msg.joint_names), 
        #     "points": points,  
        # }
        row = {
            "t_ros": self.ros_time_to_float(msg.header.stamp),
            "name": list(msg.name),
            "q": list(msg.position),
            "dq": list(msg.velocity),
            "effort": list(msg.effort),
        }
        
        # CMD streams are disabled for state-only collection.
        # self.buf_action_cmd.append(row)

    def on_gripper_cmd(self, msg) -> None:
        if not self.ep_active:
            return
        gripper_cfg = self.spec.action.get("action_source", {}).get("gripper_cmd_abs", {})
        left_key = gripper_cfg.get("mapping", {}).get("left_key", "an_out_d9710")
        right_key = gripper_cfg.get("mapping", {}).get("right_key", "an_out_d9711")
        value_map = gripper_cfg.get("value_map", {})
        output_values = gripper_cfg.get("output_values", {})

        left_val, right_val = self.extract_gripper_val_from_modbus(msg, left_key, right_key)

        if left_val is None and right_val is None:
            return

        if left_val is not None:
            self.latest_gripper_cmd_left_raw = left_val
        if right_val is not None:
            self.latest_gripper_cmd_right_raw = right_val

        row = {
            "t_wall": time.time(),
            "source": "ros2_modbus_topic",
            "gripper_left_raw": self.latest_gripper_cmd_left_raw,
            "gripper_right_raw": self.latest_gripper_cmd_right_raw,
            "gripper_left": self.map_gripper_value(self.latest_gripper_cmd_left_raw, value_map, output_values),
            "gripper_right": self.map_gripper_value(self.latest_gripper_cmd_right_raw, value_map, output_values),
            "semantics": "executed_gripper_output_state",
        }
        # CMD streams are disabled for state-only collection.
        # self.buf_gripper_cmd.append(row)

    def on_gripper_cmd_uint8(self, msg: UInt8) -> None:
        if not self.ep_active:
            return
        gripper_cfg = self.spec.action.get("action_source", {}).get("gripper_cmd_abs", {})
        side = str(gripper_cfg.get("side", "left")).strip().lower()
        raw_val = str(int(msg.data))
        val = float(msg.data)

        if side == "right":
            self.latest_gripper_cmd_right_raw = raw_val
            gripper_right = val
            gripper_left = 1.0 if self.latest_gripper_cmd_left_raw is None else float(self.latest_gripper_cmd_left_raw)
        else:
            self.latest_gripper_cmd_left_raw = raw_val
            gripper_left = val
            gripper_right = 1.0 if self.latest_gripper_cmd_right_raw is None else float(self.latest_gripper_cmd_right_raw)

        row = {
            "t_wall": time.time(),
            "source": "ros2_uint8_topic",
            "gripper_left_raw": self.latest_gripper_cmd_left_raw,
            "gripper_right_raw": self.latest_gripper_cmd_right_raw,
            "gripper_left": gripper_left,
            "gripper_right": gripper_right,
            "semantics": "executed_gripper_output_state",
        }
        # CMD streams are disabled for state-only collection.
        # self.buf_gripper_cmd.append(row)

    def on_gripper_cmd_teleop_joint_state(self, msg: JointState) -> None:
        if not self.ep_active:
            return
        gripper_cfg = self.spec.action.get("action_source", {}).get("gripper_cmd_abs", {})
        value_map = gripper_cfg.get("value_map", {})
        output_values = gripper_cfg.get("output_values", {})

        left_val, right_val = self.teleop_gripper_raw_values(msg, gripper_cfg)
        if left_val is None and right_val is None:
            self.get_logger().warning("Invalid teleop gripper cmd: expected JointState.position with left/right values")
            return

        if left_val is not None:
            self.latest_gripper_cmd_left_raw = left_val
        if right_val is not None:
            self.latest_gripper_cmd_right_raw = right_val

        row = {
            "t_wall": time.time(),
            "source": "io_teleop_target_gripper_status",
            "topic": gripper_cfg.get("topic", "/io_teleop/target_gripper_status"),
            "position_order": list(gripper_cfg.get("position_order", ["right", "left"])),
            "position": list(msg.position),
            "gripper_left_raw": self.latest_gripper_cmd_left_raw,
            "gripper_right_raw": self.latest_gripper_cmd_right_raw,
            "gripper_left": self.map_gripper_value(self.latest_gripper_cmd_left_raw, value_map, output_values),
            "gripper_right": self.map_gripper_value(self.latest_gripper_cmd_right_raw, value_map, output_values),
            "semantics": "teleop_gripper_command_as_state",
        }
        t_ros = self.ros_time_to_float(msg.header.stamp)
        if t_ros > 0.0:
            row["t_ros"] = t_ros
        # CMD streams are disabled for state-only collection.
        # self.buf_gripper_cmd.append(row)

def main() -> None:
    rclpy.init()
    node = Recorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()




    
    
