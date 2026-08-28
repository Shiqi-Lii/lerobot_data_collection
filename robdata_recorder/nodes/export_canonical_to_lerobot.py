"""Export Canonical episodes to the LeRobot v2.1 on-disk format."""

import argparse
import glob
import json
import os
import subprocess
from typing import Any, Dict, List, Set, Tuple

import cv2
import numpy as np
import pandas as pd

try:
    # Installed ROS 2 Python package.
    from robdata_recorder.utils.io import load_json, write_json, write_jsonl, write_parquet
except ModuleNotFoundError:
    # Source-tree invocation: python -m robdata_recorder.nodes...
    from robdata_recorder.robdata_recorder.utils.io import load_json, write_json, write_jsonl, write_parquet


CODEBASE_VERSION = "v2.1"
DEFAULT_CHUNKS_SIZE = 1000
LEROBOT_16_INDICES = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    28,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    29,
)
LEROBOT_16_FEATURE_NAMES = [
    *(f"left_joint_{index}_position" for index in range(1, 8)),
    "left_gripper",
    *(f"right_joint_{index}_position" for index in range(1, 8)),
    "right_gripper",
]
LEROBOT_TCP_INDICES = (
    30,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
)
LEROBOT_30_INDICES = LEROBOT_16_INDICES + LEROBOT_TCP_INDICES
LEROBOT_TCP_FEATURE_NAMES = [
    "left_tcp_x",
    "left_tcp_y",
    "left_tcp_z",
    "left_tcp_qx",
    "left_tcp_qy",
    "left_tcp_qz",
    "left_tcp_qw",
    "right_tcp_x",
    "right_tcp_y",
    "right_tcp_z",
    "right_tcp_qx",
    "right_tcp_qy",
    "right_tcp_qz",
    "right_tcp_qw",
]
LEROBOT_30_FEATURE_NAMES = LEROBOT_16_FEATURE_NAMES + LEROBOT_TCP_FEATURE_NAMES


def scan_episode_dirs(canonical_root: str, recursive: bool = False) -> List[str]:
    canonical_root = os.path.abspath(canonical_root)
    patterns = (
        [os.path.join(canonical_root, "**", "episodes", "ep_*"), os.path.join(canonical_root, "**", "ep_*")]
        if recursive
        else [os.path.join(canonical_root, "episodes", "ep_*"), os.path.join(canonical_root, "ep_*")]
    )
    ep_dirs: Set[str] = set()
    for pattern in patterns:
        ep_dirs.update(os.path.abspath(path) for path in glob.glob(pattern, recursive=recursive) if os.path.isdir(path))
    return sorted(ep_dirs)


def read_task(ep_dir: str) -> str:
    instruction_path = os.path.join(ep_dir, "instruction.txt")
    if os.path.isfile(instruction_path):
        with open(instruction_path, "r", encoding="utf-8") as file:
            task = file.read().strip()
            if task:
                return task
    meta_path = os.path.join(ep_dir, "meta.json")
    if os.path.isfile(meta_path):
        task = str(load_json(meta_path).get("instruction", "")).strip()
        if task:
            return task
    return "unknown task"


def build_task_map(ep_dirs: List[str]) -> Dict[str, int]:
    return {task: index for index, task in enumerate(sorted({read_task(ep_dir) for ep_dir in ep_dirs}))}


def discover_camera_names(ep_dir: str) -> List[str]:
    obs_dir = os.path.join(ep_dir, "obs")
    if not os.path.isdir(obs_dir):
        return []
    return sorted(name for name in os.listdir(obs_dir) if os.path.isdir(os.path.join(obs_dir, name)))


def collect_image_paths(ep_dir: str, camera_name: str) -> List[str]:
    image_dir = os.path.join(ep_dir, "obs", camera_name)
    paths: List[str] = []
    for extension in ("*.jpg", "*.jpeg", "*.png"):
        paths.extend(glob.glob(os.path.join(image_dir, extension)))
    return sorted(paths)


def load_episode_arrays(ep_dir: str, include_tcp: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    timestamps = np.asarray(np.load(os.path.join(ep_dir, "timestamps.npy"))).reshape(-1)
    state = np.asarray(np.load(os.path.join(ep_dir, "state.npy")), dtype=np.float32)
    action = np.asarray(np.load(os.path.join(ep_dir, "action_abs.npy")), dtype=np.float32)
    if state.ndim != 2 or action.ndim != 2:
        raise ValueError(f"{ep_dir}: state/action must be 2-D, got {state.shape}/{action.shape}")
    if not (len(timestamps) == len(state) == len(action)) or len(timestamps) == 0:
        raise ValueError(
            f"{ep_dir}: timestamps/state/action lengths must be equal and non-zero, "
            f"got {len(timestamps)}/{len(state)}/{len(action)}"
        )
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError(f"{ep_dir}: state/action contains NaN or Inf")
    state = project_to_lerobot(state, ep_dir, "state", include_tcp=include_tcp)
    action = project_to_lerobot(action, ep_dir, "action", include_tcp=include_tcp)
    return timestamps, state, action


def project_to_lerobot(array: np.ndarray, ep_dir: str, name: str, include_tcp: bool = False) -> np.ndarray:
    indices = LEROBOT_30_INDICES if include_tcp else LEROBOT_16_INDICES
    target_dim = len(indices)
    if array.shape[1] == target_dim:
        return array
    required_dim = max(indices) + 1
    if array.shape[1] < required_dim:
        raise ValueError(
            f"{ep_dir}: cannot export {name} as {target_dim}D vector; "
            f"expected at least {required_dim} dims or already {target_dim} dims, got {array.shape[1]}"
        )
    return array[:, indices].astype(np.float32, copy=False)


def validate_episode_images(ep_dir: str, camera_names: List[str], frame_count: int) -> Dict[str, List[str]]:
    actual = discover_camera_names(ep_dir)
    missing = sorted(set(camera_names) - set(actual))
    if missing:
        raise ValueError(f"{ep_dir}: missing selected cameras {missing}; available cameras are {actual}")
    result: Dict[str, List[str]] = {}
    for camera_name in camera_names:
        paths = collect_image_paths(ep_dir, camera_name)
        if len(paths) != frame_count:
            raise ValueError(
                f"{ep_dir}: camera {camera_name} has {len(paths)} images, expected {frame_count}; "
                "LeRobot v2.1 requires one video frame per tabular frame"
            )
        result[camera_name] = paths
    return result


def build_h264_video(image_paths: List[str], output_path: str, fps: int) -> Tuple[int, int]:
    first = cv2.imread(image_paths[0], cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Cannot read image: {image_paths[0]}")
    height, width = first.shape[:2]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s:v", f"{width}x{height}",
        "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", output_path,
    ]
    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg is required for H.264 export") from exc
    try:
        assert process.stdin is not None
        for image_path in image_paths:
            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (height, width):
                raise RuntimeError(f"Unreadable image or inconsistent resolution: {image_path}")
            process.stdin.write(image.tobytes())
        process.stdin.close()
        return_code = process.wait()
        error = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        if return_code:
            raise RuntimeError(f"FFmpeg H.264 encoding failed: {error.strip()}")
    except Exception:
        if process.stdin and not process.stdin.closed:
            process.stdin.close()
        if process.poll() is None:
            process.kill()
        process.wait()
        raise
    return height, width


def numeric_stats(array: np.ndarray) -> Dict[str, Any]:
    array = np.asarray(array)
    if array.ndim == 1:
        array = array[:, None]
    return {
        "min": np.min(array, axis=0).tolist(),
        "max": np.max(array, axis=0).tolist(),
        "mean": np.mean(array, axis=0).tolist(),
        "std": np.std(array, axis=0).tolist(),
        "count": [int(len(array))],
    }


def image_stats(image_paths: List[str], max_samples: int = 100) -> Dict[str, Any]:
    sample_indices = np.linspace(0, len(image_paths) - 1, min(max_samples, len(image_paths)), dtype=int)
    pixels = []
    for index in sample_indices:
        image = cv2.imread(image_paths[int(index)], cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Cannot read image for statistics: {image_paths[int(index)]}")
        pixels.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float64) / 255.0)
    values = np.concatenate(pixels, axis=0)
    reshape = lambda value: np.asarray(value).reshape(3, 1, 1).tolist()
    return {
        "min": reshape(values.min(axis=0)),
        "max": reshape(values.max(axis=0)),
        "mean": reshape(values.mean(axis=0)),
        "std": reshape(values.std(axis=0)),
        "count": [int(len(sample_indices))],
    }


def feature_names(dimension: int) -> List[str]:
    if dimension == len(LEROBOT_16_FEATURE_NAMES):
        return list(LEROBOT_16_FEATURE_NAMES)
    if dimension == len(LEROBOT_30_FEATURE_NAMES):
        return list(LEROBOT_30_FEATURE_NAMES)
    if dimension != 44:
        return [f"value_{index}" for index in range(dimension)]
    names: List[str] = []
    for side in ("left", "right"):
        names.extend(f"{side}_joint_{index}_position" for index in range(1, 8))
        names.extend(f"{side}_joint_{index}_velocity" for index in range(1, 8))
    names.extend(["left_gripper", "right_gripper"])
    for side in ("left", "right"):
        names.extend([
            f"{side}_tcp_x", f"{side}_tcp_y", f"{side}_tcp_z",
            f"{side}_tcp_qx", f"{side}_tcp_qy", f"{side}_tcp_qz", f"{side}_tcp_qw",
        ])
    return names


def video_feature(height: int, width: int, fps: int) -> Dict[str, Any]:
    return {
        "dtype": "video",
        "shape": [height, width, 3],
        "names": ["height", "width", "channels"],
        "info": {
            "video.height": height,
            "video.width": width,
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": fps,
            "video.channels": 3,
            "has_audio": False,
        },
    }


def build_info(
    total_episodes: int,
    total_frames: int,
    total_tasks: int,
    camera_shapes: Dict[str, Tuple[int, int]],
    state_dim: int,
    action_dim: int,
    fps: int,
    chunks_size: int,
) -> Dict[str, Any]:
    scalar_int = {"dtype": "int64", "shape": [1], "names": None}
    features: Dict[str, Any] = {
        "action": {"dtype": "float32", "shape": [action_dim], "names": feature_names(action_dim)},
        "observation.state": {"dtype": "float32", "shape": [state_dim], "names": feature_names(state_dim)},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": dict(scalar_int),
        "episode_index": dict(scalar_int),
        "index": dict(scalar_int),
        "task_index": dict(scalar_int),
    }
    for camera_name, (height, width) in camera_shapes.items():
        features[f"observation.images.{camera_name}"] = video_feature(height, width, fps)
    return {
        "codebase_version": CODEBASE_VERSION,
        "robot_type": "youngsun_dual_arm",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": total_tasks,
        "total_videos": total_episodes * len(camera_shapes),
        "total_chunks": (total_episodes + chunks_size - 1) // chunks_size,
        "chunks_size": chunks_size,
        "fps": fps,
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }


def validate_output(out_root: str, episodes: List[Dict[str, Any]], info: Dict[str, Any]) -> None:
    required_meta = ("info.json", "tasks.jsonl", "episodes.jsonl", "episodes_stats.jsonl")
    for name in required_meta:
        if not os.path.isfile(os.path.join(out_root, "meta", name)):
            raise RuntimeError(f"Missing v2.1 metadata file: meta/{name}")
    if info["codebase_version"] != CODEBASE_VERSION or info["total_episodes"] != len(episodes):
        raise RuntimeError("Invalid v2.1 info.json totals/version")
    expected_global_index = 0
    for episode in episodes:
        episode_index = episode["episode_index"]
        chunk = episode_index // info["chunks_size"]
        parquet = os.path.join(out_root, "data", f"chunk-{chunk:03d}", f"episode_{episode_index:06d}.parquet")
        frame = pd.read_parquet(parquet)
        length = episode["length"]
        required_columns = {"action", "observation.state", "timestamp", "frame_index", "episode_index", "index", "task_index"}
        if set(frame.columns) != required_columns or len(frame) != length:
            raise RuntimeError(f"Invalid v2.1 Parquet schema/length: {parquet}")
        expected_time = np.arange(length, dtype=np.float32) / info["fps"]
        if not np.allclose(frame["timestamp"].to_numpy(), expected_time, atol=1e-5):
            raise RuntimeError(f"Timestamp synchronization failed: {parquet}")
        if frame["index"].tolist() != list(range(expected_global_index, expected_global_index + length)):
            raise RuntimeError(f"Global indices are not contiguous: {parquet}")
        expected_global_index += length
        for feature in (key for key, value in info["features"].items() if value["dtype"] == "video"):
            video = os.path.join(out_root, "videos", f"chunk-{chunk:03d}", feature, f"episode_{episode_index:06d}.mp4")
            if not os.path.isfile(video) or os.path.getsize(video) == 0:
                raise RuntimeError(f"Missing video: {video}")
    print("[check] LeRobot v2.1 structure, schemas, indices and timestamps: OK")


def export(
    canonical_root: str,
    out_root: str,
    recursive: bool,
    fps: int,
    chunks_size: int,
    camera_names: List[str],
    include_tcp: bool = False,
) -> None:
    if fps <= 0 or chunks_size <= 0:
        raise ValueError("fps and chunks_size must be positive")
    ep_dirs = scan_episode_dirs(canonical_root, recursive)
    if not ep_dirs:
        raise RuntimeError(f"No Canonical episodes found under {canonical_root}")
    os.makedirs(os.path.join(out_root, "data"), exist_ok=True)
    os.makedirs(os.path.join(out_root, "videos"), exist_ok=True)
    os.makedirs(os.path.join(out_root, "meta"), exist_ok=True)

    task_map = build_task_map(ep_dirs)
    write_jsonl(
        os.path.join(out_root, "meta", "tasks.jsonl"),
        [{"task_index": task_index, "task": task} for task, task_index in sorted(task_map.items(), key=lambda item: item[1])],
    )
    camera_names = list(dict.fromkeys(camera_names))
    if not camera_names:
        raise ValueError("At least one camera must be selected")
    episodes_meta: List[Dict[str, Any]] = []
    episodes_stats: List[Dict[str, Any]] = []
    camera_shapes: Dict[str, Tuple[int, int]] = {}
    state_dim = action_dim = -1
    global_index = 0

    for episode_index, ep_dir in enumerate(ep_dirs):
        _, state, action = load_episode_arrays(ep_dir, include_tcp=include_tcp)
        if state_dim < 0:
            state_dim, action_dim = state.shape[1], action.shape[1]
        if state.shape[1] != state_dim or action.shape[1] != action_dim:
            raise ValueError(f"{ep_dir}: inconsistent state/action dimensions")
        length = len(state)
        images = validate_episode_images(ep_dir, camera_names, length)
        task = read_task(ep_dir)
        task_index = task_map[task]
        frame_index = np.arange(length, dtype=np.int64)
        timestamp = frame_index.astype(np.float32) / np.float32(fps)
        dataframe = pd.DataFrame({
            "action": [row.tolist() for row in action],
            "observation.state": [row.tolist() for row in state],
            "timestamp": timestamp,
            "frame_index": frame_index,
            "episode_index": np.full(length, episode_index, dtype=np.int64),
            "index": np.arange(global_index, global_index + length, dtype=np.int64),
            "task_index": np.full(length, task_index, dtype=np.int64),
        })
        chunk = episode_index // chunks_size
        parquet_path = os.path.join(out_root, "data", f"chunk-{chunk:03d}", f"episode_{episode_index:06d}.parquet")
        write_parquet(dataframe, parquet_path)

        stats = {
            "action": numeric_stats(action),
            "observation.state": numeric_stats(state),
            "timestamp": numeric_stats(timestamp),
            "frame_index": numeric_stats(frame_index),
            "episode_index": numeric_stats(np.full(length, episode_index, dtype=np.int64)),
            "index": numeric_stats(np.arange(global_index, global_index + length, dtype=np.int64)),
            "task_index": numeric_stats(np.full(length, task_index, dtype=np.int64)),
        }
        for camera_name, image_paths in images.items():
            feature = f"observation.images.{camera_name}"
            video_path = os.path.join(out_root, "videos", f"chunk-{chunk:03d}", feature, f"episode_{episode_index:06d}.mp4")
            shape = build_h264_video(image_paths, video_path, fps)
            if camera_name in camera_shapes and camera_shapes[camera_name] != shape:
                raise ValueError(f"{ep_dir}: camera {camera_name} resolution changed")
            camera_shapes[camera_name] = shape
            stats[feature] = image_stats(image_paths)

        episodes_meta.append({"episode_index": episode_index, "tasks": [task], "length": length})
        episodes_stats.append({"episode_index": episode_index, "stats": stats})
        global_index += length
        print(f"[episode] {episode_index:06d}: frames={length}, task_index={task_index}, source={ep_dir}")

    write_jsonl(os.path.join(out_root, "meta", "episodes.jsonl"), episodes_meta)
    write_jsonl(os.path.join(out_root, "meta", "episodes_stats.jsonl"), episodes_stats)
    info = build_info(len(ep_dirs), global_index, len(task_map), camera_shapes, state_dim, action_dim, fps, chunks_size)
    write_json(os.path.join(out_root, "meta", "info.json"), info)
    validate_output(out_root, episodes_meta, info)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Canonical data as LeRobot v2.1")
    parser.add_argument("--canonical_root", required=True)
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--chunks_size", type=int, default=DEFAULT_CHUNKS_SIZE)
    parser.add_argument("--cameras", nargs="+", default=["top"], help="camera names to export (default: top)")
    parser.add_argument(
        "--include-tcp",
        action="store_true",
        help="append left/right TCP pose after the 16D arm+gripper vector",
    )
    args = parser.parse_args()
    export(
        os.path.abspath(args.canonical_root),
        os.path.abspath(args.out_root),
        args.recursive,
        args.fps,
        args.chunks_size,
        args.cameras,
        args.include_tcp,
    )


if __name__ == "__main__":
    main()
