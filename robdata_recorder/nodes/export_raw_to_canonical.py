# 导出 canonical 数据：
# state 按锚点时间对齐；action 直接使用下一帧 state（末帧复制最后一帧）
import os
import glob
# import json
import shutil
import argparse
import sys
from pathlib import Path
import numpy as np

from bisect import bisect_left, bisect_right
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    # Installed ROS 2 Python package.
    from robdata_recorder.utils.config import SpecBundle
    from robdata_recorder.utils.io import load_json, load_jsonl, write_json
except ModuleNotFoundError:
    # Source-tree invocation from the repository root.
    from robdata_recorder.robdata_recorder.utils.config import SpecBundle
    from robdata_recorder.robdata_recorder.utils.io import load_json, load_jsonl, write_json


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


def quat_conjugate_xyzw(q: List[float]) -> List[float]:
    return [-q[0], -q[1], -q[2], q[3]]


def quat_multiply_xyzw(q1: List[float], q2: List[float]) -> List[float]:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    return [x, y, z, w]


def quat_normalize_xyzw(q: List[float]) -> List[float]:
    n = float(np.linalg.norm(np.asarray(q, dtype=np.float64)))
    if n < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [float(v / n) for v in q]


def quat_relative_rotvec_xyzw(q_from: List[float], q_to: List[float]) -> List[float]:
    q1 = quat_normalize_xyzw(q_from)
    q2 = quat_normalize_xyzw(q_to)
    q_rel = quat_multiply_xyzw(q2, quat_conjugate_xyzw(q1))
    q_rel = quat_normalize_xyzw(q_rel)

    if q_rel[3] < 0.0:
        q_rel = [-q_rel[0], -q_rel[1], -q_rel[2], -q_rel[3]]

    x, y, z, w = q_rel
    sin_half = float(np.linalg.norm(np.asarray([x, y, z], dtype=np.float64)))
    if sin_half < 1e-12:
        return [0.0, 0.0, 0.0]

    angle = 2.0 * np.arctan2(sin_half, max(w, 1e-12))
    axis = np.asarray([x, y, z], dtype=np.float64) / sin_half
    rotvec = axis * angle
    return [float(rotvec[0]), float(rotvec[1]), float(rotvec[2])]


def get_time(row: Dict[str, Any]) -> Optional[float]:
    if "t_ros" in row and row["t_ros"] is not None:
        return float(row["t_ros"])
    if "t_wall" in row and row["t_wall"] is not None:
        return float(row["t_wall"])
    return None

def build_times(rows: List[Dict[str, Any]]) -> List[float]:
    out: List[float] = []
    for r in rows:
        t = get_time(r)
        if t is not None:
            out.append(float(t))
    return out

def split_tcp_pose_rows(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    left_rows: List[Dict[str, Any]] = []
    right_rows: List[Dict[str, Any]] = []
    for r in rows:
        side = r.get("side", "")
        if side == "left":
            left_rows.append(r)
        elif side == "right":
            right_rows.append(r)
    left_rows.sort(key=lambda x: get_time(x) if get_time(x) is not None else -1.0)
    right_rows.sort(key=lambda x: get_time(x) if get_time(x) is not None else -1.0)

    return left_rows, right_rows

def nearest_index(times: List[float], t: float) -> Optional[int]:
    if not times:
        return None
    pos = bisect_left(times, t)
    if pos == 0:
        return 0
    if pos == len(times):
        return len(times) - 1
    before = pos - 1
    after = pos
    if abs(times[after] - t) < abs(times[before] - t):
        return after
    return before

def hold_last_index(times: List[float], t: float) -> Optional[int]:
    if not times:
        return None
    pos = bisect_right(times, t)
    if pos == 0:
        return None
    return pos - 1

# 返回对齐后的state/action等记录 和 对齐误差（离图像时间有多远）
def align_nearest(
        rows: List[Dict[str, Any]],
        times: List[float],
        t: float
) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
    idx =  nearest_index(times, t)
    if idx is None:
        return None, None
    row = rows[idx]
    return row, abs(times[idx] - t)

def align_hold_last(
        rows: List[Dict[str, Any]],
        times: List[float],
        t: float,
) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
    idx = hold_last_index(times, t)
    if idx is None:
        return None, None
    row = rows[idx]
    return row, abs(times[idx] - t)

def safe_list(x: Any) -> List[Any]:
    if isinstance(x, list):
        return x
    return []

# 按照定义的关节顺序，将大表里的关节值提取成固定顺序向量
def extract_joint_values(
        names: List[str],
        values: List[float],
        target_joint_names: List[str],
        fill_value: float = 0.0,
) -> List[float]:
    name_to_idx = {n: i for i, n in enumerate(names)}
    out: List[float] = []
    for joint_name in target_joint_names:
        idx = name_to_idx.get(joint_name, None)
        if idx is None or idx >= len(values):
            out.append(fill_value)
        else:
            v = values[idx]
            out.append(float(v) if v is not None else fill_value)
    return out

# 将位姿这类字段变成固定长度的float list
def as_float_list(x: Any, expected_len: int, fill_value: float = 0.0) -> List[float]:
    arr = safe_list(x)
    out: List[float] = []
    for i in range(expected_len):
        if i < len(arr) and arr[i] is not None:
            out.append(float(arr[i]))
        else:
            out.append(fill_value)
    return out

# 找到 streams/ 下所有 *_images_index.jsonl
def discover_camera_index_files(ep_dir: str) -> Dict[str, str]:
    streams_dir = os.path.join(ep_dir, "streams")
    out: Dict[str, str] = {}
    for p in glob.glob(os.path.join(streams_dir, "*_images_index.jsonl")):
        name = os.path.basename(p)
        if not name.endswith("_images_index.jsonl"):
            continue
        cam_name = name[: -len("_images_index.jsonl")]
        out[cam_name] = p
    return out

def load_and_sort_image_rows(index_path: str) -> List[Dict[str, Any]]:
    rows = load_jsonl(index_path)
    rows = [r for r in rows if get_time(r) is not None]
    rows.sort(key=lambda x: float(get_time(x)))
    return rows

# 将其他路相机对齐到 target camera 的时间上,返回对齐后的相机row和 其与 target camera 的绝对时间差（ms）
def align_rows_nearest(
        rows: List[Dict[str, Any]],
        times: List[float],
        target_times: List[float],
) -> Tuple[List[Optional[Dict[str, Any]]], List[float]]:
    aligned_rows: List[Optional[Dict[str, Any]]] = []
    dt_ms: List[float] = []

    for t in target_times:
        row, dt = align_nearest(rows, times, t)
        aligned_rows.append(row)
        if dt is not None:
            dt_ms.append(float(dt) * 1000.0)
    
    return aligned_rows, dt_ms
    
# 复制图像
def copy_obs_images_for_camera(
        ep_dir: str, 
        out_ep_dir: str, 
        aligned_rows: List[Optional[Dict[str, Any]]], 
        cam_name: str
        ) -> None:
    '''
    将某一路相机对齐后的图像复制到 canonical/episodes/<ep>/obs/<cam_name>/
    文件名按 canonical step 重新编号，和timestamps一一对应
    '''
    dst_dir = os.path.join(out_ep_dir, "obs", cam_name)
    os.makedirs(dst_dir, exist_ok=True)

    image_index_out = []

    for i, row in enumerate(aligned_rows):
        if row is None:
            continue

        rel_file = row.get("file", "")
        if not rel_file:
            continue

        src = os.path.join(ep_dir, rel_file)
        ext = os.path.splitext(rel_file)[1].lower() or ".jpg"
        dst_name = f"{i:06d}{ext}"
        dst = os.path.join(dst_dir, dst_name)

        if os.path.exists(src):
            shutil.copy2(src, dst)
            image_index_out.append({
                "step_index": i,
                "file": os.path.join("obs", cam_name, dst_name),
                "src_file": rel_file,
                "t_src": float(get_time(row)) if get_time(row) is not None else None,
            })
    write_json(os.path.join(out_ep_dir, f"{cam_name}_images_index.json"), image_index_out)

def export_one_episode(ep_dir: str, out_root: str, spec: SpecBundle) -> None:
    # data_raw/ep_000001 -> data_canonical/episodes/ep_000001
    ep_name = os.path.basename(ep_dir)
    out_ep_dir = os.path.join(out_root, "episodes", ep_name)
    os.makedirs(out_ep_dir, exist_ok=True)

    meta_path = os.path.join(ep_dir, "meta.json")
    meta = load_json(meta_path) if os.path.exists(meta_path) else {}

    # load jsonl file of raw data
    # image_rows = load_jsonl(os.path.join(ep_dir, "streams", "top_images_index.jsonl"))
    joint_rows = load_jsonl(os.path.join(ep_dir, "streams", "joint_states.jsonl"))
    tcp_rows = load_jsonl(os.path.join(ep_dir, "streams", "tcp_pose.jsonl"))
    gripper_state_rows = load_jsonl(os.path.join(ep_dir, "streams", "gripper_state.jsonl"))

    camera_index_files = discover_camera_index_files(ep_dir)
    if not camera_index_files:
        print(f"[WARN] {ep_name}: not *_images_index.jsonl found, skip")
        return
    
    anchor_camera = (
        spec.storage.get("canonical_export", {}).get("anchor_camera", None)
        or "top"
    )
    if anchor_camera not in camera_index_files:
        anchor_camera = sorted(camera_index_files.keys())[0]

    camera_rows: Dict[str, List[Dict[str, Any]]] = {}
    camera_times: Dict[str, List[float]] = {}

    for cam_name, idx_path in camera_index_files.items():
        rows = load_and_sort_image_rows(idx_path)
        if rows:
            camera_rows[cam_name] = rows
            camera_times[cam_name] = build_times(rows)
    
    if anchor_camera not in camera_rows or not camera_rows[anchor_camera]:
        print(f"[WARN] {ep_name}: anchor camera {anchor_camera} has no valid frames, skip")
        return
    
    anchor_rows = camera_rows[anchor_camera]
    anchor_times = camera_times[anchor_camera]
    timestamps = np.asarray(anchor_times, dtype=np.float64)
    T = len(timestamps)

    
    # filter and sort raw data by time
    # image_rows = [r for r in image_rows if get_time(r) is not None]
    # image_rows.sort(key=lambda x: float(x["t_ros"]))
    # image_times = [float(r["t_ros"]) for r in image_rows]

    joint_rows = [r for r in joint_rows if get_time(r) is not None]
    joint_rows.sort(key=lambda x: float(get_time(x)))
    joint_times = build_times(joint_rows)

    tcp_left_rows, tcp_right_rows = split_tcp_pose_rows([r for r in tcp_rows if get_time(r) is not None])
    tcp_left_times = build_times(tcp_left_rows)
    tcp_right_times = build_times(tcp_right_rows)

    gripper_state_rows = [r for r in gripper_state_rows if get_time(r) is not None]
    gripper_state_rows.sort(key=lambda x: float(get_time(x)))
    gripper_state_times = build_times(gripper_state_rows)

    # get name of left and right joints
    state_joint_cfg = spec.state.get("joint_states", {})
    include_joints = state_joint_cfg.get("include_joints", {})
    left_joint_names = include_joints.get("left_arm", [])
    right_joint_names = include_joints.get("right_arm", [])

    # T = len(image_times)

    # timestamps = np.asarray(image_times, dtype=np.float64)
    
    # initialize output
    state = np.zeros((T, 44), dtype=np.float32)
    action_abs = np.zeros((T, 44), dtype=np.float32)

    # initialize output structure
    stats = {
        "episode": ep_name,
        "num_frames": T,
        "image_hz_est": float((T - 1) / (anchor_times[-1] - anchor_times[0])) if T > 1 else 0.0,
        "mean_abs_dt_ms": { # 对齐之后的平均偏差
            "joint_states": None,
            "tcp_left": None,
            "tcp_right": None,
            "gripper_state_nearest": None,
        },
        "max_abs_dt_ms": { # 对齐之后的最大偏差
            "joint_states": None,
            "tcp_left": None,
            "tcp_right": None,
            "gripper_state_nearest": None,
        }
    }

    dt_joint: List[float] = []
    dt_tcp_left: List[float] = []
    dt_tcp_right: List[float] = []
    dt_gripper_state: List[float] = []
    default_gripper = float(
        spec.state.get("gripper_state", {}).get("output_values", {}).get("default", 1.0)
    )

    # align camera images
    aligned_camera_rows: Dict[str, List[Optional[Dict[str, Any]]]] = {}
    camera_dt_stats: Dict[str, Dict[str, float]] = {}

    for cam_name, rows in camera_rows.items():
        if cam_name == anchor_camera:
            aligned_camera_rows[cam_name] = rows
            camera_dt_stats[cam_name] = {
                "mean_abs_dt_ms": 0.0,
                "max_abs_dt_ms": 0.0,
            }
        else:
            aligned_rows, dt_ms = align_rows_nearest(rows, camera_times[cam_name], anchor_times)
            aligned_camera_rows[cam_name] = aligned_rows
            camera_dt_stats[cam_name] = {
                "mean_abs_dt_ms": float(np.mean(dt_ms)) if dt_ms else 0.0,
                "max_abs_dt_ms": float(np.max(dt_ms)) if dt_ms else 0.0,
            }

    # using the timestamp of each image as a reference time, find other modal data correspondig to it
    for i, t in enumerate(anchor_times):
        # time alignment
        joint_row, d_joint = align_nearest(joint_rows, joint_times, t)
        left_pose_row, d_tcp_l = align_nearest(tcp_left_rows, tcp_left_times, t)
        right_pose_row, d_tcp_r = align_nearest(tcp_right_rows, tcp_right_times, t)
        gripper_state_row, d_grip_s = align_nearest(gripper_state_rows, gripper_state_times, t)

        if d_joint is not None:
            dt_joint.append(d_joint * 1000.0)
        if d_tcp_l is not None:
            dt_tcp_left.append(d_tcp_l * 1000.0)
        if d_tcp_r is not None:
            dt_tcp_right.append(d_tcp_r * 1000.0)
        if d_grip_s is not None:
            dt_gripper_state.append(d_grip_s * 1000.0)

        # ----------- state -----------
        if joint_row is not None:
            names = safe_list(joint_row.get("name", []))
            q = safe_list(joint_row.get("q", []))
            dq = safe_list(joint_row.get("dq", []))
            q_left = extract_joint_values(names, q, left_joint_names, 0.0)
            dq_left = extract_joint_values(names, dq, left_joint_names, 0.0)
            q_right = extract_joint_values(names, q, right_joint_names, 0.0)
            dq_right = extract_joint_values(names, dq, right_joint_names, 0.0)
        else:
            q_left = [0.0] * 7
            dq_left = [0.0] * 7
            q_right = [0.0] * 7
            dq_right = [0.0] * 7
        
        if gripper_state_row is not None:
            grip_left = float(gripper_state_row.get("gripper_left", default_gripper))
            grip_right = float(gripper_state_row.get("gripper_right", default_gripper))
        else:
            grip_left = default_gripper
            grip_right = default_gripper

        if left_pose_row is not None:
            ee_left_pos = as_float_list(left_pose_row.get("pos", []), 3, 0.0)
            ee_left_quat = as_float_list(left_pose_row.get("quat", []), 4, 0.0)
        else:
            ee_left_pos = [0.0, 0.0, 0.0]
            ee_left_quat = [0.0, 0.0, 0.0, 1.0]
        
        if right_pose_row is not None:
            ee_right_pos = as_float_list(right_pose_row.get("pos", []), 3, 0.0)
            ee_right_quat = as_float_list(right_pose_row.get("quat", []), 4, 0.0)
        else:
            ee_right_pos = [0.0, 0.0, 0.0]
            ee_right_quat = [0.0, 0.0, 0.0, 1.0]

        state_vec = (
            q_left
            + dq_left
            + q_right
            + dq_right
            + [grip_left, grip_right]
            + ee_left_pos
            + ee_left_quat
            + ee_right_pos
            + ee_right_quat
        )

        state[i] = np.asarray(state_vec, dtype=np.float32)

    # CMD streams are not used in canonical export. action_abs is kept as the
    # LeRobot training target and is derived only from the next state.
    # 最后一帧复制最后一帧。
    if T == 1:
        action_abs[0, :] = state[0, :]
    elif T > 1:
        action_abs[:-1, :] = state[1:, :]
        action_abs[-1, :] = state[-1, :]

    # alignment error statistics
    for key, arr in [
        ("joint_states", dt_joint),
        ("tcp_left", dt_tcp_left),
        ("tcp_right", dt_tcp_right),
        ("gripper_state_nearest", dt_gripper_state),
    ]:
        if arr:
            stats["mean_abs_dt_ms"][key] = float(np.mean(arr))
            stats["max_abs_dt_ms"][key] = float(np.max(arr))
    stats["anchor_camera"] = anchor_camera
    stats["camera_alignment"] = camera_dt_stats
    stats["available_cameras"] = sorted(list(camera_rows.keys()))
    
    # --------- save arrays -----------
    np.save(os.path.join(out_ep_dir, "timestamps.npy"), timestamps)
    np.save(os.path.join(out_ep_dir, "state.npy"), state)
    np.save(os.path.join(out_ep_dir, "action_abs.npy"), action_abs)

    # -------- copy aligned images for all cameras ----------
    for cam_name, rows in aligned_camera_rows.items():
        copy_obs_images_for_camera(ep_dir, out_ep_dir, rows, cam_name)

    # ---------- instruction ----------
    instruction = meta.get("instruction", "")
    with open(os.path.join(out_ep_dir, "instruction.txt"), "w", encoding="utf-8") as f:
        f.write(instruction)

    meta["anchor_camera"] = anchor_camera
    meta["available_cameras"] = sorted(list(camera_rows.keys()))
    meta["num_frames"] = T

    write_json(os.path.join(out_ep_dir, "meta.json"), meta)
    write_json(os.path.join(out_ep_dir, "alignment_stats.json"), stats)

    
    print(f"[OK] exported {ep_name} -> {out_ep_dir}")
    print(
        f" frames={T}, state.shape={state.shape},"
        f"action_abs.shape={action_abs.shape}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_root", type=str, default=None, help="Raw dataset root")
    parser.add_argument("--out_root", type=str, default=None, help="Output Canonical root")
    parser.add_argument("--episode", type=str, default=None, help="Only export one episode")
    parser.add_argument("--recursive", action="store_true", help="Recursively find ep_* under raw_root")
    args = parser.parse_args()

    spec = SpecBundle.from_dir(resolve_cfg_dir())

    raw_root = args.raw_root or spec.storage.get("raw_storage", {}).get("root_dir", "data_raw")
    out_root = args.out_root or spec.storage.get("canonical_export", {}).get("root_dir", "data_canonical")

    raw_root = os.path.abspath(raw_root)
    out_root = os.path.abspath(out_root)

    os.makedirs(raw_root, exist_ok=True)
    os.makedirs(out_root, exist_ok=True)

    if args.episode:
        ep_path = os.path.join(raw_root, args.episode)
        eps = [ep_path]
    else:
        if args.recursive:
            eps = sorted([
                p for p in glob.glob(os.path.join(raw_root, "**", "ep_*"), recursive=True)
                if os.path.isdir(p)
            ])
        else:
            eps = sorted([
                p for p in glob.glob(os.path.join(raw_root, "ep_*")) 
                if os.path.isdir(p)
            ])
    
    if not eps:
        print(f"[WARN] no episode found in {raw_root}")
        return
    print(f"[INFO] found {len(eps)} episode(s)")

    for ep_dir in eps:
        export_one_episode(ep_dir, out_root, spec)


if __name__  == "__main__":
    main()

'''
---------usage--------
cd ./src

# episode全都放在一个根目录下
python -m robdata_recorder.nodes.export_raw_to_canonical

# episode放在对应任务文件夹下面, 递归扫描
python -m robdata_recorder.nodes.export_raw_to_canonical --recursive

# 只导出某个子目录里的episode
python -m robdata_recorder.nodes.export_raw_to_canonical --episode data_raw/ep_000001
'''
