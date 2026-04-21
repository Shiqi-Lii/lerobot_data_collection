import os
import json
import glob
import argparse
from typing import Any, Dict, List, Tuple, Set

import cv2
import numpy as np
import pandas as pd

from robdata_recorder.robdata_recorder.utils.io import load_json, load_jsonl, write_json, write_jsonl, write_parquet


# ============= slicing utils =============
def chunk_list(items: List[Any], chunk_size: int) -> List[List[Any]]:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must > 0, got {chunk_size}")
    return [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]

# ============= scan canonical episode ===============
def scan_episode_dirs(canonical_root: str, recursive: bool = False) -> List[str]:
    canonical_root = os.path.abspath(canonical_root)

    patterns = []
    if recursive:
        patterns.extend([
            os.path.join(canonical_root, "**", "episodes", "ep_*"),
            os.path.join(canonical_root, "**", "ep_*"),
        ])
    else:
        patterns.extend([
            os.path.join(canonical_root, "episodes", "ep_*"),
            os.path.join(canonical_root, "ep_*"),
        ])

    ep_dirs: Set[str] = set()
    for pat in patterns:
        for p in glob.glob(pat, recursive=recursive):
            if os.path.isdir(p):
                ep_dirs.add(os.path.abspath(p))
    
    return sorted(ep_dirs)

# ============= collect task and map =============
def read_instruction_from_episode(ep_dir: str) -> str:
    instruction_path = os.path.join(ep_dir, "instruction.txt")
    if os.path.exists(instruction_path):
        with open(instruction_path, "r", encoding="utf-8") as f:
            text = f.read().strip()
            if text:
                return text
    
    meta_path = os.path.join(ep_dir, "meta.json")
    if os.path.exists(meta_path):
        meta = load_json(meta_path)
        text = str(meta.get("instruction", "")).strip()
        if text:
            return text

    return ""

def read_task_info_from_episode(ep_dir: str) -> Dict[str, Any]:
    meta_path = os.path.join(ep_dir, "meta.json")
    task_id = None
    instruction = ""

    if os.path.exists(meta_path):
        meta = load_json(meta_path)
        task_id = meta.get("task_id", None)
        instruction = str(meta.get("instruction", "")).strip()

    if not instruction:
        instruction = read_instruction_from_episode(ep_dir)

    if not task_id:
        task_id = instruction if instruction else "unknown_task"

    return {
        "task_id": str(task_id),
        "instruction": instruction,
    }

def collect_task_records(ep_dirs: List[str]) -> List[Dict[str, Any]]:
    return [read_task_info_from_episode(ep_dir) for ep_dir in ep_dirs]

def build_task_map(task_records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    uniq: Dict[str, str] = {}
    for item in task_records:
        task_id = item["task_id"]
        instruction = item["instruction"]
        if task_id not in uniq:
            uniq[task_id] = instruction

    sorted_task_ids = sorted(uniq.keys())

    task_map: Dict[str, Dict[str, Any]] = {}
    for idx, task_id in enumerate(sorted_task_ids):
        task_map[task_id] = {
            "task_index": idx,
            "instruction": uniq[task_id],
        }
    return task_map

def save_tasks_jsonl(task_map: Dict[str, Dict[str, Any]], out_path: str) -> None:
    rows = []
    for task_id, item in sorted(task_map.items(), key=lambda x: x[1]["task_index"]):
        rows.append({
            "task_index": int(item["task_index"]),
            "task_id": task_id,
            "instruction": item["instruction"],
        })
    write_jsonl(out_path, rows)

def get_episode_task_index(ep_dir: str, task_map: Dict[str, Dict[str, Any]]) -> int:
    info = read_task_info_from_episode(ep_dir)
    task_id = info["task_id"]
    if task_id not in task_map:
        raise KeyError(f"task_id={task_id} not found in task_map")
    return int(task_map[task_id]["task_index"])

# ========== find cameras and build video
def discover_camera_names(ep_dir: str) -> List[str]:
    obs_dir = os.path.join(ep_dir, "obs")
    if not os.path.isdir(obs_dir):
        return []

    cams = []
    for name in sorted(os.listdir(obs_dir)):
        p = os.path.join(obs_dir, name)
        if os.path.isdir(p):
            cams.append(name)
    return cams

def collect_aligned_image_paths(file_ep_dirs: List[str], camera_name: str) -> List[str]:
    all_img_paths: List[str] = []

    for ep_dir in file_ep_dirs:
        img_dir = os.path.join(ep_dir, "obs", camera_name)
        if not os.path.isdir(img_dir):
            continue
        
        img_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
        if not img_paths:
            img_paths = sorted(glob.glob(os.path.join(img_dir, "*.png")))

        all_img_paths.extend(img_paths)

    return all_img_paths

def build_video_for_camera(file_ep_dirs: List[str], camera_name: str, out_video_path: str, fps: int = 30) -> None:
    img_paths = collect_aligned_image_paths(file_ep_dirs, camera_name)
    if not img_paths:
        raise RuntimeError(f"No images found for camera: {camera_name}")

    first_img = cv2.imread(img_paths[0])
    if first_img is None:
        raise RuntimeError(f"Failed to read first image: {img_paths[0]}")

    h, w = first_img.shape[:2]

    os.makedirs(os.path.dirname(out_video_path), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video_path, fourcc, fps, (w, h))

    count = 0
    for img_path in img_paths:
        img = cv2.imread(img_path)
        if img is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        if img.shape[:2] != (h, w):
            raise RuntimeError(f"Image size mismatch: {img_path}")
        writer.write(img)
        count += 1

    writer.release()

    print(f"[video] camera={camera_name}, frames={count}, size=({w},{h}), fps={fps}")
    print(f"[video] saved: {out_video_path}")

def build_all_camera_videos_for_file(
    file_ep_dirs: List[str],
    camera_names: List[str],
    out_root: str,
    chunk_idx: int,
    file_idx: int,
    fps: int = 30,
) -> None:
    for camera_name in camera_names:
        out_video_path = os.path.join(
            out_root,
            "videos",
            camera_name,
            f"chunk-{chunk_idx:03d}",
            f"file-{file_idx:03d}.mp4",
        )
        build_video_for_camera(file_ep_dirs, camera_name, out_video_path, fps=fps)

# =========== build tabular ==============
def load_episode_arrays(ep_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    timestamps = np.load(os.path.join(ep_dir, "timestamps.npy"))
    state = np.load(os.path.join(ep_dir, "state.npy"))
    action = np.load(os.path.join(ep_dir, "action_abs.npy"))
    return timestamps, state, action

def build_rows_from_one_episode(
    ep_dir: str,
    episode_index: int,
    task_index: int,
    global_index_start: int,
) -> Tuple[List[Dict[str, Any]], int]:
    ep_name = os.path.basename(ep_dir)

    timestamps, state, action = load_episode_arrays(ep_dir)

    rows: List[Dict[str, Any]] = []
    global_index = global_index_start
    num_frames = len(timestamps)

    for i in range(num_frames):
        rows.append({
            "index": int(global_index),
            "episode_index": int(episode_index),
            "frame_index": int(i),
            "timestamp": float(timestamps[i]),
            "observation.state": state[i].astype(np.float32).tolist(),
            "action": action[i].astype(np.float32).tolist(),
            "task_index": int(task_index),
        })
        global_index += 1

    return rows, global_index

def build_tabular_dataframe_for_file(
    file_ep_dirs: List[str],
    task_map: Dict[str, Dict[str, Any]],
    global_episode_index_start: int,
    global_index_start: int,
) -> Tuple[pd.DataFrame, int, int]:
    all_rows: List[Dict[str, Any]] = []
    global_index = global_index_start
    episode_index = global_episode_index_start

    for ep_dir in file_ep_dirs:
        task_index = get_episode_task_index(ep_dir, task_map)
        rows, global_index = build_rows_from_one_episode(
            ep_dir=ep_dir,
            episode_index=episode_index,
            task_index=task_index,
            global_index_start=global_index,
        )
        all_rows.extend(rows)

        print(
            f"[tabular] {os.path.basename(ep_dir)} -> "
            f"frames={len(rows)}, episode_index={episode_index}, task_index={task_index}"
        )
        episode_index += 1

    df = pd.DataFrame(all_rows)
    return df, episode_index, global_index

# =========== episode meta ============
def build_episodes_meta(df: pd.DataFrame, chunk_idx: int, file_idx: int) -> List[Dict[str, Any]]:
    episodes = []
    for episode_index, sub_df in df.groupby("episode_index", sort=True):
        item = {
            "episode_index": int(episode_index),
            "chunk_index": int(chunk_idx),
            "file_index": int(file_idx),
            "start_index": int(sub_df["index"].min()),
            "end_index": int(sub_df["index"].max()),
            "length": int(len(sub_df)),
            "task_index": int(sub_df["task_index"].iloc[0]),
        }
        episodes.append(item)
    return episodes

# ============ stats ===========
def compute_vector_stats(arr: np.ndarray) -> Dict[str, Any]:
    return {
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "min": arr.min(axis=0).tolist(),
        "max": arr.max(axis=0).tolist(),
    }

# =========== info.json ============
def infer_first_camera_shape(ep_dirs: List[str], camera_name: str) -> List[int]:
    for ep_dir in ep_dirs:
        img_dir = os.path.join(ep_dir, "obs", camera_name)
        if not os.path.isdir(img_dir):
            continue

        img_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
        if not img_paths:
            img_paths = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        if not img_paths:
            continue

        img = cv2.imread(img_paths[0])
        if img is None:
            continue
        h, w = img.shape[:2]
        return [int(h), int(w), 3]

    return [720, 1280, 3]

def build_info_json(
    camera_names: List[str],
    total_episodes: int,
    total_frames: int,
    fps: int = 30,
    state_dim: int = 44,
    action_dim: int = 44,
) -> Dict[str, Any]:
    info = {
        "codebase_version": "v0.3.0",
        "robot_type": "yongsun",
        "total_episodes": int(total_episodes),
        "total_frames": int(total_frames),
        "fps": int(fps),
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": {
            "index": {"dtype": "int64", "shape": []},
            "episode_index": {"dtype": "int64", "shape": []},
            "frame_index": {"dtype": "int64", "shape": []},
            "timestamp": {"dtype": "float64", "shape": []},
            "observation.state": {"dtype": "float32", "shape": [state_dim]},
            "action": {"dtype": "float32", "shape": [action_dim]},
            "task_index": {"dtype": "int64", "shape": []},
        },
    }

    for camera_name in camera_names:
        shape = infer_first_camera_shape([], camera_name)  
        info["features"][f"observation.images.{camera_name}"] = {
            "dtype": "video",
            "shape": shape,
            "video_path": f"videos/{camera_name}/chunk-{{chunk_index:03d}}/file-{{file_index:03d}}.mp4",
            "fps": int(fps),
        }

    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--canonical_root", type=str, required=True, help="canonical dataset root")
    parser.add_argument("--out_root", type=str, required=True, help="lerobot output root")
    parser.add_argument("--recursive", action="store_true", help="recursively find episodes")
    parser.add_argument("--fps", type=int, default=30, help="video fps")
    parser.add_argument("--episodes_per_chunk", type=int, default=100, help="how many episodes go into one chunk")
    parser.add_argument("--episodes_per_file", type=int, default=25, help="how many episodes go into one parquet/mp4 file")

    args = parser.parse_args()

    if args.episodes_per_chunk <= 0:
        raise ValueError("episodes_per_chunk must > 0")
    if args.episodes_per_file <= 0:
        raise ValueError("episodes_per_file must > 0")
    if args.episodes_per_file > args.episodes_per_chunk:
        raise ValueError("episodes_per_file must <= episodes_per_chunk")
    
    canonical_root = os.path.abspath(args.canonical_root)
    out_root = os.path.abspath(args.out_root)

    os.makedirs(out_root, exist_ok=True)
    os.makedirs(os.path.join(out_root, "data"), exist_ok=True)
    os.makedirs(os.path.join(out_root, "meta"), exist_ok=True)
    os.makedirs(os.path.join(out_root, "videos"), exist_ok=True)

    # scan episodes
    ep_dirs = scan_episode_dirs(canonical_root, recursive=args.recursive)
    if not ep_dirs:
        raise RuntimeError(f"No episode dirs found under: {canonical_root}")
    
    print(f"[scan] found episodes: {len(ep_dirs)}")

    # collect task
    task_records = collect_task_records(ep_dirs)
    task_map = build_task_map(task_records)
    save_tasks_jsonl(task_map, os.path.join(out_root, "meta", "tasks.jsonl"))
    print(f"[task] found tasks: {len(task_map)}")

    # find camera
    camera_names = set()
    for ep_dir in ep_dirs:
        camera_names.update(discover_camera_names(ep_dir))
    camera_names = sorted(camera_names)
    print(f"[camera] discovered cameras: {camera_names}")

    # split chunk, and then split file
    chunk_ep_groups = chunk_list(ep_dirs, args.episodes_per_chunk)
    print(
        f"[chunk] total_chunks={len(chunk_ep_groups)}, "
        f"episodes_per_chunk={args.episodes_per_chunk}, "
        f"episodes_per_file={args.episodes_per_file}"
    )

    all_episode_meta: List[Dict[str, Any]] = []
    all_state_arrays: List[np.ndarray] = []
    all_action_arrays: List[np.ndarray] = []

    global_episode_index = 0
    global_index = 0
    total_frames = 0

    for chunk_idx, chunk_ep_dirs in enumerate(chunk_ep_groups):
        print(f"\n[chunk] building chunk-{chunk_idx:03d}, episodes={len(chunk_ep_dirs)}")

        file_ep_groups = chunk_list(chunk_ep_dirs, args.episodes_per_file)

        for file_idx, file_ep_dirs in enumerate(file_ep_groups):
            print(
                f"[file] building chunk-{chunk_idx:03d}/file-{file_idx:03d}, "
                f"episodes={len(file_ep_dirs)}"
            )

            # build dataframe for this file
            df_file, global_episode_index, global_index = build_tabular_dataframe_for_file(
                file_ep_dirs=file_ep_dirs,
                task_map=task_map,
                global_episode_index_start=global_episode_index,
                global_index_start=global_index,
            )

            total_frames += len(df_file)

            # write parquet
            parquet_path = os.path.join(
                out_root,
                "data",
                f"chunk-{chunk_idx:03d}",
                f"file-{file_idx:03d}.parquet",
            )
            write_parquet(df_file, parquet_path)
            print(f"[parquet] saved: {parquet_path}, shape={df_file.shape}")

            # build videos for this file
            if camera_names:
                build_all_camera_videos_for_file(
                    file_ep_dirs=file_ep_dirs,
                    camera_names=camera_names,
                    out_root=out_root,
                    chunk_idx=chunk_idx,
                    file_idx=file_idx,
                    fps=args.fps,
                )

            # collect episode meta
            file_episode_meta = build_episodes_meta(df_file, chunk_idx=chunk_idx, file_idx=file_idx)
            all_episode_meta.extend(file_episode_meta)

            # collect stats arrays
            state_arr = np.stack(df_file["observation.state"].values).astype(np.float32)
            action_arr = np.stack(df_file["action"].values).astype(np.float32)
            all_state_arrays.append(state_arr)
            all_action_arrays.append(action_arr)

    # save global episodes.jsonl
    write_jsonl(os.path.join(out_root, "meta", "episodes.jsonl"), all_episode_meta)
    print(f"[episodes] saved meta, count={len(all_episode_meta)}")

    # save global stats.json
    state_all = np.vstack(all_state_arrays) if all_state_arrays else np.zeros((0, 44), dtype=np.float32)
    action_all = np.vstack(all_action_arrays) if all_action_arrays else np.zeros((0, 44), dtype=np.float32)

    stats = {
        "observation.state": compute_vector_stats(state_all),
        "action": compute_vector_stats(action_all),
    }
    write_json(os.path.join(out_root, "meta", "stats.json"), stats)
    print("[stats] saved")

    # save global info.json
    info = build_info_json(
        camera_names=camera_names,
        total_episodes=len(all_episode_meta),
        total_frames=total_frames,
        fps=args.fps,
        state_dim=44,
        action_dim=44,
    )
    write_json(os.path.join(out_root, "meta", "info.json"), info)
    print("[info] saved")

    print("\nDone.")

if __name__ == "__main__":
    main()

'''
# --------- usage -----------
python -m robdata_recorder.nodes.export_canonical_to_lerobot \
  --canonical_root /home/luzz/xiaomi-robotics-0/robdata_recorder_ws_3.0/src/data_canonical \
  --out_root /home/luzz/xiaomi-robotics-0/robdata_recorder_ws_3.0/src/data_lerobot \
  --recursive \
  --fps 30 \
  --episodes_per_chunk 5 \
  --episodes_per_file 1
'''
