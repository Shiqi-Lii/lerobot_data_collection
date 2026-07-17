# 用键盘输入发布/episode_event，用于切episode
import os
import select
import subprocess
import sys
import termios
import time
import tty
from typing import Dict, List, Optional, Tuple

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from robdata_recorder.utils.config import SpecBundle


def resolve_cfg_dir() -> str:
    env_cfg = os.getenv("RECORDER_CFG_DIR")
    candidates: List[str] = []

    if env_cfg and env_cfg.strip():
        candidates.append(os.path.abspath(os.path.expanduser(env_cfg.strip())))

    # source tree layout: robdata_recorder/nodes/../configs
    candidates.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs")))

    # install tree layout: <share>/robdata_recorder/configs
    try:
        from ament_index_python.packages import get_package_share_directory

        candidates.append(
            os.path.join(get_package_share_directory("robdata_recorder"), "configs")
        )
    except Exception:
        pass

    # fallback when running from workspace root
    candidates.append(os.path.abspath(os.path.join(os.getcwd(), "robdata_recorder", "configs")))

    for cfg_dir in candidates:
        if os.path.exists(os.path.join(cfg_dir, "camera_spec.yaml")):
            return cfg_dir

    raise FileNotFoundError(
        "Cannot locate config directory. Tried: "
        + ", ".join(candidates)
    )


# 定义一个ROS2节点类
class EpisodeMarker(Node):
    def __init__(self):
        super().__init__("episode_marker")

        cfg_dir = resolve_cfg_dir()
        self.spec = SpecBundle.from_dir(cfg_dir)

        ep_cfg = self.spec.episode.get("episode_event", {})
        task_cfg = self.spec.episode.get("task", {})
        homing_cfg = self.spec.episode.get("start_homing", {})
        arbiter_cfg = self.spec.episode.get("trajectory_arbiter", {})
        teleop_guard_cfg = self.spec.episode.get("teleop_guard", {})

        ep_topic = ep_cfg.get("topic", "/episode_event")
        task_topic = task_cfg.get("task_topic", "/task_event")

        # 创建publisher：话题/episode_event，队列长度10
        self.pub_ep = self.create_publisher(String, ep_topic, 10)
        self.pub_task = self.create_publisher(String, task_topic, 10)
        self.left_home_traj_topic = str(homing_cfg.get("left_topic", "/homing_left/joint_trajectory"))
        self.right_home_traj_topic = str(homing_cfg.get("right_topic", "/homing_right/joint_trajectory"))
        self.pub_left_home_traj = self.create_publisher(JointTrajectory, self.left_home_traj_topic, 10)
        self.pub_right_home_traj = self.create_publisher(JointTrajectory, self.right_home_traj_topic, 10)
        self.arbiter_enabled = bool(arbiter_cfg.get("enabled", False))
        self.arbiter_source_topic = str(arbiter_cfg.get("source_select_topic", "/trajectory_arbiter/active_source"))
        self.arbiter_teleop_source_name = str(arbiter_cfg.get("teleop_source_name", "teleop"))
        self.arbiter_homing_source_name = str(arbiter_cfg.get("homing_source_name", "homing"))
        self.pub_arbiter_source = self.create_publisher(String, self.arbiter_source_topic, 10)
        self.teleop_guard_enabled = bool(teleop_guard_cfg.get("enabled", False))
        raw_patterns = teleop_guard_cfg.get("process_patterns", None)
        if isinstance(raw_patterns, list) and raw_patterns:
            self.teleop_process_patterns = [str(p).strip() for p in raw_patterns if str(p).strip()]
        else:
            single_pattern = str(teleop_guard_cfg.get("process_pattern", "tele_operation_node_main")).strip()
            self.teleop_process_patterns = [single_pattern] if single_pattern else []
        self.teleop_restart_delay_sec = float(teleop_guard_cfg.get("restart_delay_sec", 0.0))
        self.teleop_launch_enabled = bool(teleop_guard_cfg.get("launch_enabled", True))
        self.teleop_launch_silent = bool(teleop_guard_cfg.get("launch_silent", True))
        self.teleop_stop_on_exit = bool(teleop_guard_cfg.get("stop_on_exit", False))
        raw_setup_scripts = teleop_guard_cfg.get("setup_scripts", [])
        if isinstance(raw_setup_scripts, list):
            self.teleop_setup_scripts = [str(s).strip() for s in raw_setup_scripts if str(s).strip()]
        else:
            self.teleop_setup_scripts = []
        self.teleop_launch_command = str(
            teleop_guard_cfg.get("launch_command", "ros2 launch tele_operation tele_operation.launch.py")
        ).strip()
        self.teleop_proc: Optional[subprocess.Popen] = None

        self.allowed_events: List[str] = list(ep_cfg.get("allowed_values", ["start", "stop_success", "stop_fail", "discard"]))
        self.task_table: Dict[str, Dict] = dict(task_cfg.get("task_table", {}))
        self.start_with_homing = bool(homing_cfg.get("enabled", True))
        self.left_homing_enabled = bool(homing_cfg.get("left_enabled", True))
        self.right_homing_enabled = bool(homing_cfg.get("right_enabled", False))
        self.left_home_joint_names = list(
            homing_cfg.get(
                "left_joint_names",
                [
                    "left_joint1",
                    "left_joint2",
                    "left_joint3",
                    "left_joint4",
                    "left_joint5",
                    "left_joint6",
                    "left_joint7",
                ],
            )
        )
        self.left_home_positions = [
            float(v)
            for v in homing_cfg.get("left_positions", [-0.2, 0.0, -0.2, -1.0, 0.0, -0.4, 0.0])
        ]
        self.left_home_time_sec = float(homing_cfg.get("left_time_from_start_sec", 2.0))
        self.right_home_joint_names = list(
            homing_cfg.get(
                "right_joint_names",
                [
                    "right_joint1",
                    "right_joint2",
                    "right_joint3",
                    "right_joint4",
                    "right_joint5",
                    "right_joint6",
                    "right_joint7",
                ],
            )
        )
        self.right_home_positions = [
            float(v)
            for v in homing_cfg.get("right_positions", [-0.2, 0.0, -0.2, -1.0, 0.0, -0.4, 0.0])
        ]
        self.right_home_time_sec = float(homing_cfg.get("right_time_from_start_sec", 2.0))
        self.home_extra_wait_sec = float(homing_cfg.get("extra_wait_sec", 0.2))

        if not self.task_table:
            raise RuntimeError("No task configured in episode_spec.yaml task_table")

        self.current_task = next(iter(self.task_table.keys()))

        self.command_key_map: Dict[str, str] = {
            "f": "stop_fail",
            "d": "discard",
            "v": "show",
            "h": "help",
            "q": "quit",
        }
        self.task_num_map: Dict[str, str] = {}
        self.recording_active = False
        self._build_task_shortcuts()

        self.get_logger().info("EpisodeMarker ready.")
        self.get_logger().info(f"cfg_dir={os.path.abspath(cfg_dir)}")
        self.get_logger().info(f"loaded tasks={list(self.task_table.keys())}")
        self.get_logger().info(
            "start_with_homing="
            f"{self.start_with_homing}, "
            f"left_homing_enabled={self.left_homing_enabled}, "
            f"right_homing_enabled={self.right_homing_enabled}"
        )
        self.get_logger().info(
            f"trajectory_arbiter_enabled={self.arbiter_enabled}, source_topic={self.arbiter_source_topic}"
        )
        self.get_logger().info(
            "teleop_guard_enabled="
            f"{self.teleop_guard_enabled}, process_patterns={self.teleop_process_patterns}, "
            f"restart_delay_sec={self.teleop_restart_delay_sec}, launch_enabled={self.teleop_launch_enabled}, "
            f"launch_silent={self.teleop_launch_silent}, stop_on_exit={self.teleop_stop_on_exit}, "
            f"launch_command={self.teleop_launch_command}"
        )

    def _build_task_shortcuts(self) -> None:
        task_ids = list(self.task_table.keys())

        for idx, task_id in enumerate(task_ids, start=1):
            self.task_num_map[str(idx)] = task_id

    def publish_task(self, task: str) -> None:
        msg = String()
        msg.data = task
        self.pub_task.publish(msg)
        self.current_task = task
        instruction = str(self.task_table.get(task, {}).get("instruction", ""))
        self.get_logger().info(f"任务已切换为: {task} | 指令: {instruction}")

    def publish_episode_event(self, event: str) -> None:
        if event == "start" and self.recording_active:
            self.get_logger().warn("当前episode已在录制，忽略重复start。")
            return
        if event in {"stop_success", "stop_fail", "discard"} and not self.recording_active:
            self.get_logger().warn(f"当前没有正在录制的episode，忽略{event}。")
            return

        if event == "start":
            if self.start_with_homing:
                if self.teleop_guard_enabled:
                    self._stop_teleop_processes()
                self._set_arbiter_source(self.arbiter_homing_source_name)
                self._publish_home_trajectories_and_wait()
                if self.teleop_restart_delay_sec > 0.0:
                    self.get_logger().info(f"回位完成，额外等待 {self.teleop_restart_delay_sec:.1f}s 后重启tele...")
                    time.sleep(self.teleop_restart_delay_sec)
                if self.teleop_guard_enabled:
                    self._start_teleop_process()
                self._set_arbiter_source(self.arbiter_teleop_source_name)
            msg = String()
            msg.data = event
            self.pub_ep.publish(msg)
            self.recording_active = True
            self.get_logger().info(f"任务为 {self.current_task}，开始录入数据...")
            return

        msg = String()
        msg.data = event
        self.pub_ep.publish(msg)
        if event in {"stop_success", "stop_fail", "discard"}:
            self.recording_active = False
        if event == "stop_success":
            self.get_logger().info(f"任务为 {self.current_task}，停止录入，并成功。")
        elif event == "stop_fail":
            self.get_logger().info(f"任务为 {self.current_task}，停止录入，并标记失败。")
        elif event == "discard":
            self.get_logger().info(f"任务为 {self.current_task}，当前episode已丢弃，不保存。")
        else:
            self.get_logger().info(f"任务为 {self.current_task}，收到事件: {event}")

    def toggle_recording(self) -> None:
        event = "stop_success" if self.recording_active else "start"
        self.publish_episode_event(event)

    def _build_home_trajectory(self, joint_names: List[str], positions: List[float], time_sec: float) -> JointTrajectory:
        point = JointTrajectoryPoint()
        point.positions = list(positions)
        whole = int(time_sec)
        frac = max(0.0, time_sec - whole)
        point.time_from_start.sec = whole
        point.time_from_start.nanosec = int(frac * 1e9)

        traj = JointTrajectory()
        traj.joint_names = list(joint_names)
        traj.points = [point]
        return traj

    def _publish_one_arm_home(self, arm_name: str, enabled: bool, joint_names: List[str], positions: List[float], time_sec: float, topic: str, publisher) -> float:
        if not enabled:
            return 0.0
        if len(joint_names) != len(positions):
            self.get_logger().warn(
                f"{arm_name}回位轨迹配置错误：joint_names 与 positions 长度不一致，跳过该侧回位。"
            )
            return 0.0

        traj = self._build_home_trajectory(joint_names, positions, time_sec)
        publisher.publish(traj)
        self.get_logger().info(f"已发送{arm_name}回位轨迹到 {topic}。")
        return max(0.0, time_sec)

    def _publish_home_trajectories_and_wait(self) -> None:
        wait_left = self._publish_one_arm_home(
            "左臂",
            self.left_homing_enabled,
            self.left_home_joint_names,
            self.left_home_positions,
            self.left_home_time_sec,
            self.left_home_traj_topic,
            self.pub_left_home_traj,
        )
        wait_right = self._publish_one_arm_home(
            "右臂",
            self.right_homing_enabled,
            self.right_home_joint_names,
            self.right_home_positions,
            self.right_home_time_sec,
            self.right_home_traj_topic,
            self.pub_right_home_traj,
        )
        total_wait = max(wait_left, wait_right) + max(0.0, self.home_extra_wait_sec)
        if total_wait > 0.0:
            self.get_logger().info(f"等待 {total_wait:.1f}s 以完成回位轨迹执行...")
            time.sleep(total_wait)

    def _set_arbiter_source(self, source_name: str) -> None:
        if not self.arbiter_enabled:
            return
        msg = String()
        msg.data = source_name
        self.pub_arbiter_source.publish(msg)
        self.get_logger().info(f"已切换轨迹源: {source_name}")

    def _stop_teleop_processes(self) -> None:
        for pattern in self.teleop_process_patterns:
            term_cmd = ["pkill", "-TERM", "-f", pattern]
            term_result = subprocess.run(term_cmd, check=False)
            if term_result.returncode == 0:
                self.get_logger().info(f"已停止tele进程: pattern={pattern}")
                time.sleep(0.15)
                kill_cmd = ["pkill", "-KILL", "-f", pattern]
                subprocess.run(kill_cmd, check=False)
            else:
                self.get_logger().warn(
                    f"未找到可停止的tele进程（可能未运行）: pattern={pattern}"
                )
        self.teleop_proc = None

    def _start_teleop_process(self) -> None:
        if not self.teleop_launch_enabled:
            self.get_logger().info("tele自动启动已禁用，跳过重启。")
            return
        if not self.teleop_launch_command:
            self.get_logger().warn("tele启动命令为空，跳过重启。")
            return

        cmd_parts = [f"source {p}" for p in self.teleop_setup_scripts]
        cmd_parts.append(self.teleop_launch_command)
        full_cmd = "; ".join(cmd_parts)

        try:
            stdout_target = subprocess.DEVNULL if self.teleop_launch_silent else None
            stderr_target = subprocess.STDOUT if self.teleop_launch_silent else None
            self.teleop_proc = subprocess.Popen(
                ["bash", "-lc", full_cmd],
                start_new_session=True,
                stdout=stdout_target,
                stderr=stderr_target,
            )
            self.get_logger().info(f"已启动tele进程，pid={self.teleop_proc.pid}")
        except Exception as ex:
            self.get_logger().error(f"启动tele失败: {ex}")

    def cleanup_on_exit(self) -> None:
        if self.teleop_guard_enabled and self.teleop_stop_on_exit:
            self.get_logger().info("episode_marker退出，按配置停止tele进程...")
            self._stop_teleop_processes()

    def show_current_task(self) -> None:
        instruction = str(self.task_table.get(self.current_task, {}).get("instruction", ""))
        print(f"当前任务: {self.current_task} | 指令: {instruction}")

    def print_help(self) -> None:
        print("\n可用快捷键:")
        print("  空格 -> 开始录制 / 成功结束并保存（交替切换）")
        print("  f -> stop_fail")
        print("  d -> discard（丢弃当前episode，不保存）")
        print("  v -> show current task")
        print("  h -> help")
        print("  q -> quit")

        print("\n任务编号:")
        for idx, task_id in self.task_num_map.items():
            instruction = str(self.task_table.get(task_id, {}).get("instruction", ""))
            print(f"  {idx} -> task {task_id} ({instruction})")
        print("\n请输入任务编号并按回车确认")

        # print("\nCompatible text commands:")
        # print("  start / stop_success / stop_fail")
        # print("  task <task_id>")
        # print("  show / help / quit\n")

    def _execute_mapped_command(self, mapped_cmd: str) -> bool:
        if mapped_cmd == "help":
            self.print_help()
        elif mapped_cmd == "show":
            self.show_current_task()
        elif mapped_cmd == "quit":
            print("bye.")
            return False
        elif mapped_cmd in self.allowed_events:
            self.publish_episode_event(mapped_cmd)
        else:
            print(f"Event '{mapped_cmd}' not allowed by episode_spec.yaml")
        return True

    def _handle_line_command(self, s: str) -> bool:
        if s == "help":
            self.print_help()
            return True

        if s == "show":
            self.show_current_task()
            return True

        if s == "quit":
            print("bye.")
            return False

        if s in ["start", "stop_success", "stop_fail", "discard"]:
            self.publish_episode_event(s)
            return True

        if s in self.task_num_map:
            self.publish_task(self.task_num_map[s])
            return True

        if s.startswith("task "):
            parts = s.split(maxsplit=1)
            if len(parts) != 2:
                print("Usage: task <task_id>")
                return True

            task = parts[1].strip()
            if task not in self.task_table:
                print(f"Unknown task: {task}")
                print(f"Allowed: {', '.join(self.task_table.keys())}")
                return True

            self.publish_task(task)
            return True

        print(f"Unknown command: {s}")
        print("Type 'help' for available commands.")
        return True

    # 循环读键盘输入并发布
    def run(self):
        self.print_help()

        if not sys.stdin.isatty():
            # Fallback for non-interactive stdin.
            try:
                while rclpy.ok():
                    s = input("> ").strip()
                    if not s:
                        continue
                    if not self._handle_line_command(s):
                        break
            except KeyboardInterrupt:
                pass
            return

        line_buffer = ""
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        print("> ", end="", flush=True)

        try:
            tty.setcbreak(fd)
            while rclpy.ok():
                ready, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not ready:
                    continue

                ch = sys.stdin.read(1)
                if ch == "\x03":  # Ctrl+C
                    break

                if ch == " ":
                    print("")
                    self.toggle_recording()
                    line_buffer = ""
                    print("> ", end="", flush=True)
                    continue

                key = ch.lower()
                mapped_cmd = self.command_key_map.get(key)
                if mapped_cmd is not None:
                    if mapped_cmd != "help":
                        print("")
                    if not self._execute_mapped_command(mapped_cmd):
                        break
                    line_buffer = ""
                    print("> ", end="", flush=True)
                    continue

                if ch in ("\r", "\n"):
                    s = line_buffer.strip()
                    line_buffer = ""
                    print("")
                    if s:
                        if not self._handle_line_command(s):
                            break
                    print("> ", end="", flush=True)
                    continue

                if ch == "\x7f":  # Backspace
                    if line_buffer:
                        line_buffer = line_buffer[:-1]
                        sys.stdout.write("\b \b")
                        sys.stdout.flush()
                    continue

                line_buffer += ch
                sys.stdout.write(ch)
                sys.stdout.flush()

        except KeyboardInterrupt:
            pass
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)




def main():
    rclpy.init()
    node = EpisodeMarker()
    try:
        node.run()
    finally:
        node.cleanup_on_exit()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
