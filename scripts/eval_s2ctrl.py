import argparse
import json
import os
from pathlib import Path
import statistics

import torch

from s2ctrl.controller import S2CtrlConfig, S2CtrlController
from s2ctrl.env import array_observation, build_manifest, crn_noise, open_libero_env
from s2ctrl.model import load_ctsa_checkpoint
from s2ctrl.vla import LeRobotPi05Policy, RLinfPi05Policy


def _try_claim(claim_dir: Path, cid: str, worker_id: str) -> bool:
    p = claim_dir / f"{cid}.claim"
    try:
        fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{worker_id}:{os.getpid()}\n".encode("utf-8"))
        os.close(fd)
        return True
    except FileExistsError:
        return False


def _load_anchors(path: Path) -> dict:
    amap = {}
    if path and path.exists():
        for line in path.open(encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                if rec.get("valid"):
                    amap[rec["cell_id"]] = rec
    return amap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("direct", "s2ctrl"), default="s2ctrl")
    ap.add_argument("--backend", choices=("rlinf", "lerobot"), default="rlinf")
    ap.add_argument("--vla-checkpoint", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--ctsa-checkpoint", type=Path, default=Path("checkpoints/ctsa_s2ctrl.pt"))
    ap.add_argument("--cameras", type=Path, default=Path("configs/libero_cameras.json"))
    ap.add_argument("--anchors", type=Path, default=None)
    ap.add_argument("--libero-config-path", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/eval"))
    ap.add_argument("--worker-id", type=str, default="w0")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-end", type=int, default=10)
    ap.add_argument("--perturbations", type=str, default="")
    ap.add_argument("--suites", type=str, default="")
    ap.add_argument("--ready-step", type=int, default=15)
    ap.add_argument("--chunk-exec", type=int, default=5)
    ap.add_argument("--live-vlm", action="store_true")
    ap.add_argument("--vlm-endpoint", type=str, default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--vlm-model", type=str, default="Qwen3.8-27B")
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--disable-ctsa", action="store_true")
    ap.add_argument("--tuned-heuristic", action="store_true")
    ap.add_argument("--disable-target-redirection", action="store_true")
    ap.add_argument("--disable-destination-redirection", action="store_true")
    ap.add_argument("--disable-grasp-recovery", action="store_true")
    args = ap.parse_args()

    res_dir = args.output_dir / "results"
    claim_dir = args.output_dir / "claims"
    res_dir.mkdir(parents=True, exist_ok=True)
    claim_dir.mkdir(parents=True, exist_ok=True)

    modes_filter = [m.strip() for m in args.perturbations.split(",") if m.strip()] or None
    suites_filter = [s.strip() for s in args.suites.split(",") if s.strip()] or None
    cells = build_manifest(args.seed_start, args.seed_end, modes_filter=modes_filter, suites_filter=suites_filter)

    done_ids = set()
    for p in res_dir.glob("worker_*.jsonl"):
        for line in p.open(encoding="utf-8"):
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["cell_id"])
                except Exception:
                    pass

    torch.set_num_threads(1)
    if args.backend == "rlinf":
        if args.tokenizer is None:
            raise ValueError("--tokenizer is required for the rlinf backend.")
        policy = RLinfPi05Policy(args.vla_checkpoint, args.tokenizer)
    else:
        policy = LeRobotPi05Policy(args.vla_checkpoint, tokenizer_name=str(args.tokenizer) if args.tokenizer else None)

    direct_only = args.mode == "direct"
    use_ctsa = (not args.disable_ctsa) and (not args.tuned_heuristic)
    use_grasp_recovery = (not args.disable_grasp_recovery) and (not args.tuned_heuristic)
    ctsa = geo_mean = geo_std = thresholds = None
    if not direct_only and use_ctsa:
        ctsa, geo_mean, geo_std, thresholds = load_ctsa_checkpoint(args.ctsa_checkpoint, policy.device)

    cfg = S2CtrlConfig(
        ready_step=args.ready_step,
        chunk_exec=args.chunk_exec,
        use_ctsa=use_ctsa,
        use_target_redirection=not args.disable_target_redirection,
        use_grasp_recovery=use_grasp_recovery,
        use_destination_redirection=not args.disable_destination_redirection,
        tuned_heuristic=args.tuned_heuristic,
        live_vlm=args.live_vlm,
        vlm_endpoint=args.vlm_endpoint,
        vlm_model=args.vlm_model,
    )
    controller = S2CtrlController(policy, ctsa, geo_mean, geo_std, thresholds, cfg)
    cams = json.loads(args.cameras.read_text(encoding="utf-8"))
    anchors = _load_anchors(args.anchors) if (not direct_only and not args.live_vlm and args.anchors) else {}

    out_file = res_dir / f"worker_{args.worker_id}.jsonl"
    ran = 0
    records = []
    for cell in cells:
        if args.max_episodes > 0 and ran >= args.max_episodes:
            break
        cid = cell["cell_id"]
        if cid in done_ids or not _try_claim(claim_dir, cid, args.worker_id):
            continue
        cam_key = f"{cell['suite']}__t{int(cell['task_id']):02d}" if cell["suite"] == "libero_10" else f"{cell['suite']}__t00"
        env = open_libero_env(cell, libero_config_path=str(args.libero_config_path) if args.libero_config_path else None)
        try:
            rec = controller.run_episode(
                env=env,
                cell=cell,
                cam_info=cams[cam_key],
                obs_fn=array_observation,
                noise_fn=crn_noise,
                anchor_row=anchors.get(cid),
                direct_only=direct_only,
            )
            rec["arm"] = args.mode
        finally:
            try:
                env.close()
            except Exception:
                pass
        with out_file.open("a", encoding="utf-8") as fout:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
        records.append(rec)
        ran += 1
        if args.live_vlm and not direct_only:
            arr = rec.get("live_vlm_arrival_step")
            vlm_s = rec.get("live_vlm_wall_s", 0.0)
            wait_ms = rec.get("vlm_wait_ms", 0.0)
            ctsa_ms = rec.get("ctsa_kernel_ms_per_call", 0.0)
            print(
                f"[live {args.worker_id} n={ran}] {cid} success={int(rec['success'])} steps={rec['steps']} "
                f"rollout={rec['rollout_wall_s']:.2f}s | vlm={vlm_s:.2f}s (arrived@step={arr}) | "
                f"wait={wait_ms:.3f}ms | ctsa={ctsa_ms:.2f}ms | "
                f"ops=({rec['target_redirection']},{rec['destination_redirection']},{rec['grasp_recovery']})",
                flush=True,
            )
        elif ran % 10 == 0 or rec.get("intervened"):
            print(
                f"[{args.mode} {args.worker_id} n={ran}] {cid} success={int(rec['success'])} steps={rec['steps']} "
                f"ops=({rec['target_redirection']},{rec['destination_redirection']},{rec['grasp_recovery']})",
                flush=True,
            )

    if args.live_vlm and records and not direct_only:
        sr = 100.0 * sum(int(r["success"]) for r in records) / len(records)
        vlm_lat = [float(r["live_vlm_wall_s"]) for r in records if r.get("live_vlm_wall_s", 0.0) > 0.0]
        arr_steps = [int(r["live_vlm_arrival_step"]) for r in records if r.get("live_vlm_arrival_step") is not None]
        waits_ms = [float(r.get("vlm_wait_ms", 0.0)) for r in records]
        ctsa_ms = [float(r["ctsa_kernel_ms_per_call"]) for r in records if r.get("ctsa_calls", 0) > 0]
        med_vlm = statistics.median(vlm_lat) if vlm_lat else 0.0
        med_arr = statistics.median(arr_steps) if arr_steps else -1
        med_ctsa = statistics.median(ctsa_ms) if ctsa_ms else 0.0
        mean_wait_ms = statistics.mean(waits_ms) if waits_ms else 0.0
        max_wait_ms = max(waits_ms) if waits_ms else 0.0
        print(
            f"[live summary] n={len(records)} sr={sr:.2f}% | median_vlm={med_vlm:.2f}s "
            f"median_arrival_step={med_arr} | mean_vlm_wait={mean_wait_ms:.3f}ms max_vlm_wait={max_wait_ms:.3f}ms | "
            f"median_ctsa={med_ctsa:.2f}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
