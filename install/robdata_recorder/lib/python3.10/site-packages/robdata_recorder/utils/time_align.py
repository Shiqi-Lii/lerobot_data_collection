# 生成 30Hz 时间轴 + 最近邻/保持策略索引
from __future__ import annotations
import numpy as np
from typing import Optional


# 生成[t_start, ..., t_end] 的等间隔时间序列
def build_timebase(t_start: float, t_end: float, hz: float) -> np.ndarray:
    dt = 1.0 / hz  # 采样周期
    if t_end <= t_start:
        return np.array([t_start], dtype=np.float64)
    n = int(np.floor((t_end - t_start))) + 1  # +1 包括起点
    return (t_start + np.arange(n) * dt).astype(np.float64)  # arange生成[0..n-1]


# 找与t最近的索引
def nearest_index(times: np.ndarray, t: float) -> int:
    # time must be sorted
    return int(np.argmin(np.abs(times - t)))

# 找 <= t 的最后一个索引
def hold_last_index(times: np.ndarray, t: float) -> Optional[int]:
    idx = np.searchsorted(times, t, side="right") - 1  # searchsorted：插入点；-1得到<=t的最后位置
    if idx < 0:  # 如果t比最早时间还早，找不到
        return None 
    return int(idx)

