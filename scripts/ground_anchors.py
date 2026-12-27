import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from s2ctrl.camera import is_eligible_task
from s2ctrl.grounding import query_vlm_grounding


def _ground_item(meta: dict, frames_dir: Path, endpoint: str, model_name: str, retries: int = 3) -> dict:
    cid = meta["cell_id"]
    img_path = frames_dir / f"{cid}.jpg"
    img = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    for attempt in range(retries):
        try:
            res = query_vlm_grounding(img, meta["task"], endpoint=endpoint, model_name=model_name)
            return {
                "cell_id": cid,
                "suite": meta["suite"],
                "mode": meta["mode"],
                "task_id": int(meta["task_id"]),
                "reset_id": int(meta["reset_id"]),
                "task": meta["task"],
                "valid": True,
                "target_uv": res["target_uv"],
                "dest_uv": res["dest_uv"],
                "target_bbox_1000": res["target_bbox_1000"],
                "dest_bbox_1000": res["dest_bbox_1000"],
                "grasp_type": res["grasp_type"],
                "target_support": res["target_support"],
                "dest_support": res["dest_support"],
                "vlm_ms": res["vlm_ms"],
            }
        except Exception as exc:
            if attempt + 1 >= retries:
                return {
                    "cell_id": cid,
                    "suite": meta["suite"],
                    "mode": meta["mode"],
                    "task_id": int(meta["task_id"]),
                    "reset_id": int(meta["reset_id"]),
                    "task": meta["task"],
                    "valid": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "target_uv": [128.0, 128.0],
                    "dest_uv": [128.0, 128.0],
                    "grasp_type": "center",
                    "target_support": "table",
                    "dest_support": "table",
                    "vlm_ms": 0.0,
                }
            time.sleep(2.0)
    return {"cell_id": cid, "valid": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--endpoint", type=str, default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", type=str, default="Qwen3.8-27B")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["cell_id"])

    items = []
    for mp in sorted(args.frames_dir.glob("*.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        cid = meta["cell_id"]
        if cid in done:
            continue
        if not is_eligible_task(meta["task"], meta.get("suite", "")):
            continue
        if (args.frames_dir / f"{cid}.jpg").exists():
            items.append(meta)

    with ThreadPoolExecutor(max_workers=args.workers) as pool, args.output.open("a", encoding="utf-8") as fout:
        futs = [pool.submit(_ground_item, m, args.frames_dir, args.endpoint, args.model) for m in items]
        for idx, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if idx % 25 == 0 or idx == len(items):
                print(f"[{idx}/{len(items)}] {rec['cell_id']} valid={rec['valid']}", flush=True)


if __name__ == "__main__":
    main()
