import math
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GEO_DIM = 35
SEM_DIM = 6
GEO_SEM_DIM = GEO_DIM + SEM_DIM


def compute_geo_vector(
    eef: np.ndarray,
    p_tgt: np.ndarray,
    p_dst: np.ndarray,
    table_z: float,
    uv_tgt: np.ndarray,
    uv_pi: np.ndarray,
    uv_dst: np.ndarray,
    grip_gap: float,
    grip_gap_delta: float,
    eef_vel: np.ndarray,
    pi_acts_5: np.ndarray,
    is_carrying: float,
    has_closed: float,
    step_t: int,
    lag_dt: int,
    grasp_type_rim: float,
    min_d_tgt_so_far: float,
) -> np.ndarray:
    d_tgt = p_tgt - eef
    d_dst = p_dst - eef
    xy_d_tgt = float(np.linalg.norm(d_tgt[:2]))
    xy_d_dst = float(np.linalg.norm(d_dst[:2]))
    pi_mean = np.mean(pi_acts_5[:, :7], axis=0)
    v_xy = pi_mean[:2]
    vn = float(np.linalg.norm(v_xy))
    if vn > 1e-4 and xy_d_tgt > 1e-4:
        cos_t = float(np.clip(np.dot(v_xy / vn, d_tgt[:2] / xy_d_tgt), -1.0, 1.0))
        deg_t = math.degrees(math.acos(cos_t)) / 180.0
    else:
        cos_t, deg_t = 1.0, 0.0
    if vn > 1e-4 and xy_d_dst > 1e-4:
        cos_d = float(np.clip(np.dot(v_xy / vn, d_dst[:2] / xy_d_dst), -1.0, 1.0))
        deg_d = math.degrees(math.acos(cos_d)) / 180.0
    else:
        cos_d, deg_d = 1.0, 0.0
    uv_sep = float(np.linalg.norm(np.asarray(uv_tgt) - np.asarray(uv_pi))) / 256.0
    return np.array(
        [
            d_tgt[0],
            d_tgt[1],
            d_tgt[2],
            d_dst[0],
            d_dst[1],
            d_dst[2],
            xy_d_tgt,
            xy_d_dst,
            float(eef[2] - table_z),
            cos_t,
            deg_t,
            cos_d,
            deg_d,
            float(uv_tgt[0]) / 256.0,
            float(uv_tgt[1]) / 256.0,
            float(uv_pi[0]) / 256.0,
            float(uv_pi[1]) / 256.0,
            float(uv_dst[0]) / 256.0,
            float(uv_dst[1]) / 256.0,
            uv_sep,
            float(grip_gap),
            float(grip_gap_delta),
            float(pi_mean[6]),
            float(pi_mean[0]),
            float(pi_mean[1]),
            float(pi_mean[2]),
            float(eef_vel[0]),
            float(eef_vel[1]),
            float(eef_vel[2]),
            float(is_carrying),
            float(has_closed),
            float(step_t) / 300.0,
            float(lag_dt) / 100.0,
            float(grasp_type_rim),
            float(min_d_tgt_so_far),
        ],
        dtype=np.float32,
    )


def transform_geo_invariant_np(geo: np.ndarray, sem_sim: np.ndarray) -> np.ndarray:
    g = np.asarray(geo, dtype=np.float32).copy()
    s = np.asarray(sem_sim, dtype=np.float32)
    ut, vt, up, vp, ud, vd = g[13], g[14], g[15], g[16], g[17], g[18]
    xy_dt, xy_dd = float(g[6]), float(g[7])
    g[13] = ut - up
    g[14] = vt - vp
    g[15] = ut - ud
    g[16] = vt - vd
    g[17] = xy_dt / (xy_dt + xy_dd + 1e-4)
    g[18] = float(s[0] - s[1])
    return np.concatenate([g, s], axis=-1).astype(np.float32)


def transform_geo_invariant_torch(geo: torch.Tensor, sem_sim: torch.Tensor) -> torch.Tensor:
    ut = geo[..., 13]
    vt = geo[..., 14]
    up = geo[..., 15]
    vp = geo[..., 16]
    ud = geo[..., 17]
    vd = geo[..., 18]
    xy_dt = geo[..., 6]
    xy_dd = geo[..., 7]
    g = geo.clone()
    g[..., 13] = ut - up
    g[..., 14] = vt - vp
    g[..., 15] = ut - ud
    g[..., 16] = vt - vd
    g[..., 17] = xy_dt / (xy_dt + xy_dd + 1e-4)
    g[..., 18] = sem_sim[..., 0] - sem_sim[..., 1]
    return torch.cat([g, sem_sim], dim=-1)


def compute_gt_3d_residuals(
    anchor_row: Dict,
    p_tgt: np.ndarray,
    p_dst: np.ndarray,
) -> Tuple[np.ndarray, float, np.ndarray, float]:
    obj_gt = anchor_row.get("obj_pos_gt") or {}
    objs = [(k, np.asarray(v, dtype=np.float64)) for k, v in obj_gt.items() if "region" not in k]
    dp_tgt = np.zeros(3, dtype=np.float32)
    dp_dst = np.zeros(3, dtype=np.float32)
    m_tgt, m_dst = 0.0, 0.0
    if objs:
        nt = min(objs, key=lambda kv: float(np.linalg.norm(kv[1][:2] - p_tgt[:2])))
        if float(np.linalg.norm(nt[1][:2] - p_tgt[:2])) < 0.085:
            dp_tgt = np.clip(nt[1] - p_tgt, -0.045, 0.045).astype(np.float32)
            m_tgt = 1.0
        nd = min(objs, key=lambda kv: float(np.linalg.norm(kv[1][:2] - p_dst[:2])))
        if float(np.linalg.norm(nd[1][:2] - p_dst[:2])) < 0.12:
            dp_dst = np.clip(nd[1] - p_dst, -0.045, 0.045).astype(np.float32)
            m_dst = 1.0
    return dp_tgt, m_tgt, dp_dst, m_dst


class CTSA(nn.Module):
    def __init__(self, d_model: int = 192, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.15):
        super().__init__()
        self.d_model = d_model
        self.vis_proj = nn.Sequential(
            nn.LayerNorm(2048),
            nn.Linear(2048, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.act_proj = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.geo_proj = nn.Sequential(
            nn.Linear(GEO_SEM_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.role_emb = nn.Parameter(torch.randn(1, 9, d_model) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head_norm = nn.LayerNorm(d_model * 2 + GEO_SEM_DIM)
        hid = d_model
        self.util_head = nn.Sequential(
            nn.Linear(d_model * 2 + GEO_SEM_DIM, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, 4),
        )
        self.rescue_head = nn.Sequential(
            nn.Linear(d_model * 2 + GEO_SEM_DIM, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, 3),
        )
        self.harm_head = nn.Sequential(
            nn.Linear(d_model * 2 + GEO_SEM_DIM, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, 3),
        )
        self.delta_p_head = nn.Sequential(
            nn.Linear(d_model * 2 + GEO_SEM_DIM, hid // 2),
            nn.GELU(),
            nn.Linear(hid // 2, 6),
        )

    def forward(
        self,
        f_tgt: torch.Tensor,
        f_pi: torch.Tensor,
        f_dst: torch.Tensor,
        f_main: torch.Tensor,
        f_wrist: torch.Tensor,
        f_lang: torch.Tensor,
        f_act: torch.Tensor,
        geo_sem: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        batch_size = f_tgt.shape[0]
        vis_stack = F.normalize(
            torch.stack([f_tgt, f_pi, f_dst, f_main, f_wrist, f_lang], dim=1),
            dim=-1,
        )
        vis_tok = self.vis_proj(vis_stack)
        act_tok = self.act_proj(F.normalize(f_act, dim=-1)).unsqueeze(1)
        geo_tok = self.geo_proj(geo_sem).unsqueeze(1)
        cls_tok = self.cls_token.expand(batch_size, -1, -1)
        seq = torch.cat([cls_tok, vis_tok, act_tok, geo_tok], dim=1) + self.role_emb
        hidden = self.encoder(seq)
        diff_tgt_pi = hidden[:, 1] - hidden[:, 2]
        feat = self.head_norm(torch.cat([hidden[:, 0], diff_tgt_pi, geo_sem], dim=-1))
        return {
            "util": torch.tanh(self.util_head(feat)),
            "rescue_logit": self.rescue_head(feat),
            "harm_logit": self.harm_head(feat),
            "delta_p": torch.tanh(self.delta_p_head(feat)) * 0.045,
        }


def load_ctsa_checkpoint(
    ckpt_path: Union[str, Path],
    device: torch.device,
) -> Tuple[CTSA, torch.Tensor, torch.Tensor, Dict[str, float]]:
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
    arch = ckpt.get("arch", {})
    model = CTSA(
        d_model=int(arch.get("d_model", 192)),
        n_heads=int(arch.get("n_heads", 4)),
        n_layers=int(arch.get("n_layers", 2)),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    geo_mean = ckpt["geo_mean"].to(device)
    geo_std = ckpt["geo_std"].to(device)
    if geo_mean.ndim == 1:
        geo_mean = geo_mean.unsqueeze(0)
    if geo_std.ndim == 1:
        geo_std = geo_std.unsqueeze(0)
    thresholds = {k: float(v) for k, v in ckpt["thresholds"].items()}
    return model, geo_mean, geo_std, thresholds
