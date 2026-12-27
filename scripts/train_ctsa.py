import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from s2ctrl.camera import support_to_heights, uv_to_world_z
from s2ctrl.model import CTSA, compute_gt_3d_residuals, transform_geo_invariant_torch


def load_anchors(anchor_files: List[Path]) -> Dict[str, Dict]:
    amap: Dict[str, Dict] = {}
    for p in anchor_files:
        if p.exists():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("valid"):
                        amap[rec["ep_id"]] = rec
    return amap


def load_dataset(shard_patterns: List[str], anchor_files: List[Path]) -> Tuple[Dict[str, torch.Tensor], List[Dict]]:
    shard_paths: List[str] = []
    for pat in shard_patterns:
        shard_paths.extend(sorted(glob.glob(pat)))
    if not shard_paths:
        raise FileNotFoundError("No training shard files matched.")
    keys = ("f_tgt", "f_pi", "f_dst", "f_main", "f_wrist", "f_lang", "f_act", "sem_sim", "geo")
    cat = {k: [] for k in keys}
    meta: List[Dict] = []
    for path in shard_paths:
        d = torch.load(path, map_location="cpu", weights_only=False)
        for k in keys:
            cat[k].append(d[k])
        meta.extend(d["meta"])
    data = {k: torch.cat(cat[k], dim=0).float() for k in keys}
    data["geo_inv"] = transform_geo_invariant_torch(data["geo"], data["sem_sim"])

    amap = load_anchors(anchor_files)
    dp_all = np.zeros((len(meta), 6), dtype=np.float32)
    dm_all = np.zeros((len(meta), 2), dtype=np.float32)
    cache_dp = {}
    for i, m in enumerate(meta):
        if "anti" in str(m.get("regime", "")):
            continue
        if "m_tgt" in m and (m["m_tgt"] > 0 or m["m_dst"] > 0):
            dp_all[i, :3] = m["dp_tgt"]
            dp_all[i, 3:] = m["dp_dst"]
            dm_all[i, 0] = m["m_tgt"]
            dm_all[i, 1] = m["m_dst"]
        elif m["ep_id"] in amap:
            ep_id = m["ep_id"]
            if ep_id not in cache_dp:
                a = amap[ep_id]
                tz = max(0.0, float(a["eef0"][2]) - 0.275)
                _, zt, zd = support_to_heights(
                    tz, a.get("target_support", "table"), a.get("dest_support", "table"), is_floor=(tz < 0.15)
                )
                pt = uv_to_world_z(a["target_uv"], a["cam"], zt)
                pd = uv_to_world_z(a["dest_uv"], a["cam"], zd)
                cache_dp[ep_id] = compute_gt_3d_residuals(a, pt, pd)
            dpt, mt, dpd, md = cache_dp[ep_id]
            dp_all[i, :3] = dpt
            dp_all[i, 3:] = dpd
            dm_all[i, 0] = mt
            dm_all[i, 1] = md
    data["dp_gt"] = torch.from_numpy(dp_all)
    data["dp_mask"] = torch.from_numpy(dm_all)
    return data, meta


def make_tensors(data: Dict[str, torch.Tensor], meta: List[Dict], idxs: List[int]):
    idx = torch.tensor(idxs, dtype=torch.long)
    ch = torch.tensor([meta[i]["channel"] for i in idxs], dtype=torch.long)
    dy = torch.tensor([meta[i]["delta_y"] for i in idxs], dtype=torch.float32)
    yn = torch.tensor([meta[i]["y_native"] for i in idxs], dtype=torch.float32)
    yi = torch.tensor(
        [meta[i].get("y_int", meta[i].get("y_intervene", meta[i]["y_native"] + meta[i]["delta_y"])) for i in idxs],
        dtype=torch.float32,
    )
    return (
        data["f_tgt"][idx],
        data["f_pi"][idx],
        data["f_dst"][idx],
        data["f_main"][idx],
        data["f_wrist"][idx],
        data["f_lang"][idx],
        data["f_act"][idx],
        data["geo_inv"][idx],
        ch,
        dy,
        yn,
        yi,
        data["dp_gt"][idx],
        data["dp_mask"][idx],
    )


def compute_loss(out, ch, dy, yn, yi, dp_gt, dp_mask) -> torch.Tensor:
    util = out["util"]
    r_log = out["rescue_logit"]
    h_log = out["harm_logit"]
    dp_pred = out["delta_p"]
    dev = util.device

    u_sel = util.gather(1, ch.unsqueeze(1)).squeeze(1)
    loss_u = F.smooth_l1_loss(u_sel, dy, beta=0.25)
    loss_pass = (util[:, 0] ** 2).mean() * 0.20

    mask_int = ch > 0
    if mask_int.any():
        idx_i = torch.nonzero(mask_int, as_tuple=False).squeeze(-1)
        ci = ch[idx_i] - 1
        r_sel = r_log[idx_i, ci]
        h_sel = h_log[idx_i, ci]
        y_res = ((yn[idx_i] < 0.5) & (yi[idx_i] > 0.5)).float()
        y_hrm = ((yn[idx_i] > 0.5) & (yi[idx_i] < 0.5)).float()
        loss_r = F.binary_cross_entropy_with_logits(r_sel, y_res, pos_weight=torch.tensor(1.6, device=dev))
        loss_h = F.binary_cross_entropy_with_logits(h_sel, y_hrm, pos_weight=torch.tensor(1.3, device=dev))
    else:
        loss_r = torch.tensor(0.0, device=dev)
        loss_h = torch.tensor(0.0, device=dev)

    mask_p = (ch == 0) & (yn > 0.5)
    if mask_p.any():
        idx_p = torch.nonzero(mask_p, as_tuple=False).squeeze(-1)
        loss_fp = (
            F.binary_cross_entropy_with_logits(r_log[idx_p], torch.zeros_like(r_log[idx_p])) * 0.25
            + F.relu(util[idx_p, 1:]).mean() * 0.20
        )
    else:
        loss_fp = torch.tensor(0.0, device=dev)

    m_t, m_d = dp_mask[:, 0:1], dp_mask[:, 1:2]
    l_dt = (m_t * F.smooth_l1_loss(dp_pred[:, :3] * 20.0, dp_gt[:, :3] * 20.0, reduction="none", beta=0.3)).sum() / m_t.sum().clamp(min=1.0)
    l_dd = (m_d * F.smooth_l1_loss(dp_pred[:, 3:] * 20.0, dp_gt[:, 3:] * 20.0, reduction="none", beta=0.3)).sum() / m_d.sum().clamp(min=1.0)
    loss_dp = 0.25 * (l_dt + l_dd)
    return loss_u + loss_pass + loss_r + 1.1 * loss_h + loss_fp + loss_dp


@torch.inference_mode()
def calibrate_thresholds(model: CTSA, tensors, gm: torch.Tensor, gs: torch.Tensor, device: torch.device) -> Dict[str, float]:
    model.eval()
    f_tgt, f_pi, f_dst, f_main, f_wrist, f_lang, f_act, geo_inv, ch, dy, _, _, _, _ = [t.to(device) for t in tensors]
    out = model(f_tgt, f_pi, f_dst, f_main, f_wrist, f_lang, f_act, (geo_inv - gm) / gs)
    u = out["util"].cpu().numpy()
    pr = torch.sigmoid(out["rescue_logit"]).cpu().numpy()
    ph = torch.sigmoid(out["harm_logit"]).cpu().numpy()
    ch_np, dy_np = ch.cpu().numpy(), dy.cpu().numpy()

    m1 = ch_np == 1
    best1 = (-1e9, 0.0, 0.30, 0.20)
    for tu in (0.00, 0.08, 0.15, 0.22):
        for tr in (0.30, 0.40, 0.50, 0.60):
            for th in (0.20, 0.30, 0.40, 0.50):
                app = (u[m1, 1] > tu) & (pr[m1, 0] > tr) & (ph[m1, 0] < th)
                tp = int((app & (dy_np[m1] > 0.5)).sum())
                fp = int((app & (dy_np[m1] < -0.5)).sum())
                score = tp - 1.8 * fp
                if score > best1[0]:
                    best1 = (score, tu, tr, th)

    m3 = ch_np == 3
    best3 = (-1e9, 0.40, 0.35, 0.08)
    if m3.any():
        for tu in (0.20, 0.30, 0.40, 0.50):
            for tr in (0.30, 0.35, 0.45, 0.55):
                for th in (0.05, 0.08, 0.12, 0.20):
                    app = (u[m3, 3] > tu) & (pr[m3, 2] > tr) & (ph[m3, 2] < th)
                    tp = int((app & (dy_np[m3] > 0.5)).sum())
                    fp = int((app & (dy_np[m3] < -0.5)).sum())
                    score = tp - 3.0 * fp
                    if score > best3[0]:
                        best3 = (score, tu, tr, th)

    return {
        "val_score": float(best1[0]),
        "tau_u": float(best1[1]),
        "tau_r": float(best1[2]),
        "tau_h": float(best1[3]),
        "tau_u3": float(best3[1]),
        "tau_r3": float(best3[2]),
        "tau_h3": float(best3[3]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--anchors", nargs="*", type=Path, default=[])
    ap.add_argument("--output", type=Path, default=Path("checkpoints/ctsa_s2ctrl.pt"))
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=2e-2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data, meta = load_dataset(args.shards, args.anchors)
    scenes = sorted({m["scene"] for m in meta})
    val_scenes = set(scenes[::4][:4])
    tr_idx = [i for i, m in enumerate(meta) if m["scene"] not in val_scenes]
    va_idx = [i for i, m in enumerate(meta) if m["scene"] in val_scenes]

    tr_t = make_tensors(data, meta, tr_idx)
    va_t = make_tensors(data, meta, va_idx)
    gm = tr_t[7].mean(dim=0, keepdim=True).to(device)
    gs = tr_t[7].std(dim=0, keepdim=True).clamp(min=1e-4).to(device)

    weights = []
    for i in tr_idx:
        m = meta[i]
        w = 1.0
        if m["channel"] == 1 and m["delta_y"] > 0:
            w = 2.5
        elif m["channel"] == 1 and m["delta_y"] < 0:
            w = 1.5
        elif m["channel"] in (2, 3) and m["delta_y"] != 0:
            w = 2.0
        elif m["channel"] == 0:
            w = 0.65
        weights.append(w)

    sampler = WeightedRandomSampler(weights, num_samples=len(tr_idx) * 2, replacement=True)
    loader = DataLoader(TensorDataset(*tr_t), batch_size=args.batch_size, sampler=sampler)

    model = CTSA(d_model=192, n_heads=4, n_layers=2, dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_score = -1e9
    best_state = None
    best_thr = None

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        n_batches = 0
        for batch in loader:
            f_tgt, f_pi, f_dst, f_main, f_wrist, f_lang, f_act, geo_inv, ch, dy, yn, yi, dp_gt, dp_mask = [x.to(device) for x in batch]
            geo_n = (geo_inv - gm) / gs + torch.randn_like(geo_inv) * 0.08
            out = model(f_tgt, f_pi, f_dst, f_main, f_wrist, f_lang, f_act, geo_n)
            loss = compute_loss(out, ch, dy, yn, yi, dp_gt, dp_mask)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_batches += 1
        sched.step()

        if ep % 3 == 0 or ep >= args.epochs - 10:
            cal = calibrate_thresholds(model, va_t, gm, gs, device)
            if cal["val_score"] > best_score:
                best_score = cal["val_score"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_thr = {k: cal[k] for k in ("tau_u", "tau_r", "tau_h", "tau_u3", "tau_r3", "tau_h3")}
            if ep % 9 == 0 or ep == args.epochs:
                print(f"epoch={ep:2d} loss={tot_loss / max(n_batches, 1):.4f} val_score={cal['val_score']:+.1f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": best_state,
            "geo_mean": gm.squeeze(0).cpu(),
            "geo_std": gs.squeeze(0).cpu(),
            "thresholds": best_thr,
            "arch": {"d_model": 192, "n_heads": 4, "n_layers": 2},
        },
        args.output,
    )
    print(f"Saved CTSA checkpoint to {args.output}", flush=True)


if __name__ == "__main__":
    main()
