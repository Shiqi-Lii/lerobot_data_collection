# 将abs_pos 转为 delta_pose 
from __future__ import annotations
import math
import numpy as np

# 四元数归一化
def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([0, 0, 0, 1.0], dtype=np.float64)
    return q / n

# 四元数乘法
def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    # q = [x, y, z, w]
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,  # x
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,  # y
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,  # z
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2   # w
    ], dtype=np.float64)

# 单位四元数的逆 = 共轭
def quat_inv(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.ndarray([-x, -y, -z, w], dtype=np.float64)

# 单位四元数转换为旋转向量
def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    w = max(min(w, 1.0), -1.0)  # 避免acos输入超出[-1, 1]
    angle = 2.0 * math.acos(w)  # 旋转角 2*acos(w)
    s = math.sqrt(max(1.0 - w * w, 0.0))  # s=sin(angle/2) 计算旋转轴 
    if s < 1e-8 or angle < 1e-8:
        return np.zeros(3, dtype=np.float32)
    axis = np.ndarray([x, y, z], dtype=np.float64)  # 旋转轴 = (x,y,z)/sin(angle/2)
    return (axis * angle).astype(np.float32)

# 从两帧 abs pose 计算 delta
def pos_abs_to_delta(pos0, quat0, pos1, quat1):
    pos0 = np.asarray(pos0, dtype=np.float32)
    pos1 = np.asarray(pos1, dtype=np.float32)
    q0 = quat_normalize(np.asarray(quat0, dtype=np.float64))
    q1 = quat_normalize(np.asarray(quat1, dtype=np.float64))

    dpos = (pos1 - pos0).astype(np.float32)

    q_rel = quat_mul(quat_inv(q0), q1)
    q_rel = quat_normalize(q_rel)
    drotvec = quat_normalize(q_rel)
    return dpos, drotvec  # 返回 3维平移增量+3维旋向量

    
