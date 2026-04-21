# 统一读取8个yaml文件
from __future__ import annotations
import os
import yaml
from dataclasses import dataclass
from typing import Any, Dict, Optional

def load_yaml(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"YAML not found: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}
    
def is_empty_topic(t: Optional[str]) -> bool:
    return (t is None) or (not str(t).strip()) or ("TODO" in str(t))

@dataclass
class SpecBundle:
    camera: Dict[str, Any]
    state: Dict[str, Any]
    action: Dict[str, Any]
    timebase: Dict[str, Any]    
    episode: Dict[str, Any]
    frame: Dict[str, Any]
    storage: Dict[str, Any]
    qc: Dict[str, Any]

    @classmethod
    def from_dir(cls, cfg_dir:str) -> "SpecBundle":
        return cls(
            camera=load_yaml(os.path.join(cfg_dir, "camera_spec.yaml")),
            state=load_yaml(os.path.join(cfg_dir, "state_spec.yaml")),
            action=load_yaml(os.path.join(cfg_dir, "action_spec.yaml")),
            timebase=load_yaml(os.path.join(cfg_dir, "timebase_spec.yaml")),
            episode=load_yaml(os.path.join(cfg_dir, "episode_spec.yaml")),
            frame=load_yaml(os.path.join(cfg_dir, "frame_spec.yaml")),
            storage=load_yaml(os.path.join(cfg_dir, "storage_spec.yaml")),
            qc=load_yaml(os.path.join(cfg_dir, "qc_spec.yaml")),
        )