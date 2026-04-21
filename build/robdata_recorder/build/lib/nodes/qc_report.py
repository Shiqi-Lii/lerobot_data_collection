import os
import glob
import json
from robdata_recorder.utils.config import SpecBundle
from robdata_recorder.utils.io import write_json

def main() -> None:
    cfg_dir = os.getenv("RECORDER_CFG_DIR", os.path.join(os.path.dirname(__file__), "..", "configs"))  # 配置目录
    spec = SpecBundle.from_dir(os.path.abspath(cfg_dir))

    raw_root = os.path.abspath(spec.storage.get("raw_storage", {}).get("root_dir", "data_raw"))
    report_dir = os.path.abspath("logs")
    os.makedirs(report_dir, exist_ok=True)

    eps = sorted([p for p in glob.glob(os.path.join(raw_root, "ep_*")) if os.path.isdir(p)])
    report = {"episodes": [], "summary": {}} 

    for ep in eps:
        meta_path = os.path.join(ep, "meta.json")
        if not os.path.exists(meta_path): 
            continue
        meta = json.load(open(meta_path, "r", encoding="utf-8")) 
        report["episodes"].append({  
            "episode": os.path.basename(ep),  # episode名
            "success": meta.get("success", None),  # success字段
            "duration_sec": meta.get("duration_sec", None),  # 时长
        })

    report["summary"]["num_episodes"] = len(report["episodes"])  
    out_path = os.path.join(report_dir, "qc_report.json")
    write_json(out_path, report)
    print(f"[qc] wrote {out_path}") 


if __name__ == "__main__":
    main()

