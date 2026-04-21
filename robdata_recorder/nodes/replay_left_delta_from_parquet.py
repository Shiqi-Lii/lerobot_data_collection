import argparse
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node
from std_srvs.srv import Trigger


@dataclass
class ServoConfig:
    command_in_type: str
    linear_scale: float
    rotational_scale: float


def read_servo_cfg(path: str) -> ServoConfig:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    command_in_type = str(cfg.get("command_in_type", "unitless")).strip()
    scale = cfg.get("scale", {}) or {}
    linear_scale = float(scale.get("linear", 0.4))
    rotational_scale = float(scale.get("rotational", 1.0))
    return ServoConfig(
        command_in_type=command_in_type,
        linear_scale=linear_scale,
        rotational_scale=rotational_scale,
    )


def euler_from_quat_xyzw(qx: float, qy: float, qz: float, qw: float) -> Tuple[float, float, float]:
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = float(np.arctan2(sinr_cosp, cosr_cosp))

    sinp = 2.0 * (qw * qy - qz * qx)
    if abs(sinp) >= 1:
        pitch = float(np.sign(sinp) * (np.pi / 2.0))
    else:
        pitch = float(np.arcsin(sinp))

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = float(np.arctan2(siny_cosp, cosy_cosp))
    return roll, pitch, yaw


class LeftDeltaPlayer(Node):
    def __init__(
        self,
        action_seq: np.ndarray,
        replay_hz: float,
        servo_cfg: ServoConfig,
        source_hz: float,
        frame_id: str,
        start_servo: bool,
    ) -> None:
        super().__init__("left_delta_player")
        self.action_seq = action_seq
        self.replay_hz = replay_hz
        self.servo_cfg = servo_cfg
        self.source_hz = source_hz
        self.frame_id = frame_id
        self.start_servo_flag = start_servo

        self.pub = self.create_publisher(TwistStamped, "/left_servo_node/delta_twist_cmds", 50)
        self.pose_sub = self.create_subscription(
            PoseStamped,
            "/planner/left_tcp_pose",
            self._pose_cb,
            10,
        )
        self._latest_pose: Optional[PoseStamped] = None

    def _pose_cb(self, msg: PoseStamped) -> None:
        self._latest_pose = msg

    def _call_start_servo(self) -> None:
        cli = self.create_client(Trigger, "/left_servo_node/start_servo")
        if not cli.wait_for_service(timeout_sec=3.0):
            raise RuntimeError("/left_servo_node/start_servo service not available")
        req = Trigger.Request()
        future = cli.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=3.0)
        if future.result() is None or (not future.result().success):
            raise RuntimeError("start_servo failed")
        self.get_logger().info("start_servo success")

    def _wait_pose(self, timeout_sec: float = 3.0) -> PoseStamped:
        t0 = time.time()
        while rclpy.ok() and (time.time() - t0) < timeout_sec:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self._latest_pose is not None:
                return self._latest_pose
        raise RuntimeError("No /planner/left_tcp_pose received")

    def _compose_cmd(self, delta6: np.ndarray) -> np.ndarray:
        dpos = delta6[:3]
        drot = delta6[3:6]
        if self.servo_cfg.command_in_type == "speed_units":
            # action stores per-step delta, convert to per-second twist
            return np.concatenate([dpos * self.source_hz, drot * self.source_hz], axis=0)
        if self.servo_cfg.command_in_type == "unitless":
            # unitless input in [-1, 1], map delta/step -> speed -> normalize by scale
            lin = (dpos * self.source_hz) / max(self.servo_cfg.linear_scale, 1e-9)
            ang = (drot * self.source_hz) / max(self.servo_cfg.rotational_scale, 1e-9)
            return np.concatenate([lin, ang], axis=0)
        raise ValueError(f"Unsupported command_in_type: {self.servo_cfg.command_in_type}")

    def run(self) -> None:
        self.get_logger().info(
            f"Replay frames={len(self.action_seq)}, replay_hz={self.replay_hz}, "
            f"command_in_type={self.servo_cfg.command_in_type}, source_hz={self.source_hz}"
        )
        if self.start_servo_flag:
            self._call_start_servo()

        start_pose = self._wait_pose()
        rate_dt = 1.0 / self.replay_hz
        sat_count = 0

        for i in range(len(self.action_seq)):
            cmd = self._compose_cmd(self.action_seq[i])
            if self.servo_cfg.command_in_type == "unitless":
                before = cmd.copy()
                cmd = np.clip(cmd, -1.0, 1.0)
                if np.any(np.abs(before - cmd) > 1e-9):
                    sat_count += 1

            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.frame_id
            msg.twist.linear.x = float(cmd[0])
            msg.twist.linear.y = float(cmd[1])
            msg.twist.linear.z = float(cmd[2])
            msg.twist.angular.x = float(cmd[3])
            msg.twist.angular.y = float(cmd[4])
            msg.twist.angular.z = float(cmd[5])
            self.pub.publish(msg)

            rclpy.spin_once(self, timeout_sec=0.0)
            time.sleep(rate_dt)

        # Publish zero twist briefly to stop motion.
        for _ in range(int(max(3, round(self.replay_hz * 0.3)))):
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.frame_id
            self.pub.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.0)
            time.sleep(rate_dt)

        end_pose = self._wait_pose(timeout_sec=2.0)
        p0 = np.array(
            [start_pose.pose.position.x, start_pose.pose.position.y, start_pose.pose.position.z],
            dtype=np.float64,
        )
        p1 = np.array(
            [end_pose.pose.position.x, end_pose.pose.position.y, end_pose.pose.position.z],
            dtype=np.float64,
        )
        dpos_measured = p1 - p0
        dpos_cmd = np.sum(self.action_seq[:, :3], axis=0)

        q0 = start_pose.pose.orientation
        q1 = end_pose.pose.orientation
        rpy0 = np.array(euler_from_quat_xyzw(q0.x, q0.y, q0.z, q0.w), dtype=np.float64)
        rpy1 = np.array(euler_from_quat_xyzw(q1.x, q1.y, q1.z, q1.w), dtype=np.float64)
        drpy_measured = rpy1 - rpy0
        drot_cmd = np.sum(self.action_seq[:, 3:6], axis=0)

        self.get_logger().info(f"Replay done. unitless clipped frames: {sat_count}/{len(self.action_seq)}")
        self.get_logger().info(f"Commanded sum dpos  (m): {dpos_cmd.tolist()}")
        self.get_logger().info(f"Measured  delta pos (m): {dpos_measured.tolist()}")
        self.get_logger().info(f"Commanded sum drot (rad,rotvec approx): {drot_cmd.tolist()}")
        self.get_logger().info(f"Measured  delta rpy (rad): {drpy_measured.tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay left-arm TCP delta action from LeRobot parquet.")
    parser.add_argument(
        "--parquet",
        type=str,
        default="/home/f/data_collection/robdata_recorder_3.0/data_lerobot/data/chunk-000/file-000.parquet",
    )
    parser.add_argument("--start-index", type=int, default=0, help="Start frame index in parquet.")
    parser.add_argument("--num-frames", type=int, default=120, help="Number of frames to replay.")
    parser.add_argument("--replay-hz", type=float, default=30.0, help="Publish rate.")
    parser.add_argument(
        "--source-hz",
        type=float,
        default=30.0,
        help="Dataset step frequency used when converting delta/step to speed.",
    )
    parser.add_argument("--frame-id", type=str, default="base_link")
    parser.add_argument(
        "--left-servo-config",
        type=str,
        default="/home/f/ysrobot_ws2/robot/ys_dual_arm/install/pick_place_service_config/share/pick_place_service_config/config/left_servo_config.yaml",
    )
    parser.add_argument("--no-start-servo", action="store_true", help="Do not call /left_servo_node/start_servo.")
    args = parser.parse_args()

    df = pd.read_parquet(args.parquet)
    action = np.stack(df["action"].values).astype(np.float32)
    if action.shape[1] < 50:
        raise RuntimeError(f"action dim too small: {action.shape[1]}, need >= 50")

    s = int(args.start_index)
    e = min(len(action), s + int(args.num_frames))
    if s < 0 or s >= len(action) or e <= s:
        raise RuntimeError(f"Invalid slice: start={s}, end={e}, len={len(action)}")

    # left tcp delta in action: [44:47] dpos + [47:50] drotvec
    left_delta = np.concatenate([action[s:e, 44:47], action[s:e, 47:50]], axis=1)
    servo_cfg = read_servo_cfg(args.left_servo_config)

    rclpy.init()
    node = LeftDeltaPlayer(
        action_seq=left_delta,
        replay_hz=float(args.replay_hz),
        servo_cfg=servo_cfg,
        source_hz=float(args.source_hz),
        frame_id=args.frame_id,
        start_servo=(not args.no_start_servo),
    )
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
