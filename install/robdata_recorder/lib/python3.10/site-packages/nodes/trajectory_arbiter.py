import os
from typing import List

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory

from robdata_recorder.utils.config import SpecBundle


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
        if os.path.exists(os.path.join(cfg_dir, "camera_spec.yaml")):
            return cfg_dir

    raise FileNotFoundError("Cannot locate config directory: " + ", ".join(candidates))


class TrajectoryArbiter(Node):
    def __init__(self) -> None:
        super().__init__("trajectory_arbiter")

        cfg_dir = resolve_cfg_dir()
        spec = SpecBundle.from_dir(cfg_dir)
        cfg = spec.episode.get("trajectory_arbiter", {})

        self.enabled = bool(cfg.get("enabled", True))
        self.teleop_source_name = str(cfg.get("teleop_source_name", "teleop"))
        self.homing_source_name = str(cfg.get("homing_source_name", "homing"))
        self.active_source = str(cfg.get("default_source", self.teleop_source_name))
        self.source_topic = str(cfg.get("source_select_topic", "/trajectory_arbiter/active_source"))

        left_cfg = cfg.get("left_arm", {})
        right_cfg = cfg.get("right_arm", {})

        self.left_teleop_topic = str(left_cfg.get("teleop_topic", "/teleop_left/joint_trajectory"))
        self.left_homing_topic = str(left_cfg.get("homing_topic", "/homing_left/joint_trajectory"))
        self.left_output_topic = str(left_cfg.get("output_topic", "/arm_left_controller/joint_trajectory"))

        self.right_teleop_topic = str(right_cfg.get("teleop_topic", "/teleop_right/joint_trajectory"))
        self.right_homing_topic = str(right_cfg.get("homing_topic", "/homing_right/joint_trajectory"))
        self.right_output_topic = str(right_cfg.get("output_topic", "/arm_right_controller/joint_trajectory"))

        self.pub_left = self.create_publisher(JointTrajectory, self.left_output_topic, 20)
        self.pub_right = self.create_publisher(JointTrajectory, self.right_output_topic, 20)

        self.create_subscription(
            String,
            self.source_topic,
            self.on_source_select,
            20,
        )
        self.create_subscription(JointTrajectory, self.left_teleop_topic, self.on_left_teleop, 20)
        self.create_subscription(JointTrajectory, self.left_homing_topic, self.on_left_homing, 20)
        self.create_subscription(JointTrajectory, self.right_teleop_topic, self.on_right_teleop, 20)
        self.create_subscription(JointTrajectory, self.right_homing_topic, self.on_right_homing, 20)

        self.get_logger().info(
            f"TrajectoryArbiter ready. active_source={self.active_source}, source_topic={self.source_topic}"
        )
        self.get_logger().info(
            f"left: teleop={self.left_teleop_topic}, homing={self.left_homing_topic}, output={self.left_output_topic}"
        )
        self.get_logger().info(
            f"right: teleop={self.right_teleop_topic}, homing={self.right_homing_topic}, output={self.right_output_topic}"
        )

    def on_source_select(self, msg: String) -> None:
        source = msg.data.strip()
        if source not in {self.teleop_source_name, self.homing_source_name}:
            self.get_logger().warn(
                f"Unknown source '{source}', expected {self.teleop_source_name}/{self.homing_source_name}"
            )
            return
        if source != self.active_source:
            self.active_source = source
            self.get_logger().info(f"Active source switched to: {self.active_source}")

    def _forward_if_active(self, incoming_source: str, msg: JointTrajectory, publisher) -> None:
        if not self.enabled:
            publisher.publish(msg)
            return
        if incoming_source == self.active_source:
            publisher.publish(msg)

    def on_left_teleop(self, msg: JointTrajectory) -> None:
        self._forward_if_active(self.teleop_source_name, msg, self.pub_left)

    def on_left_homing(self, msg: JointTrajectory) -> None:
        self._forward_if_active(self.homing_source_name, msg, self.pub_left)

    def on_right_teleop(self, msg: JointTrajectory) -> None:
        self._forward_if_active(self.teleop_source_name, msg, self.pub_right)

    def on_right_homing(self, msg: JointTrajectory) -> None:
        self._forward_if_active(self.homing_source_name, msg, self.pub_right)


def main() -> None:
    rclpy.init()
    node = TrajectoryArbiter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

