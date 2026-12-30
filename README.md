<div align="center">

# S²Ctrl: Speculative Steering for Non-Blocking VLA Control

**Chujie Wang**<sup>1*</sup>, **Yuhao Pan**<sup>2*</sup>, **Sibo He**<sup>3*</sup>, **Zien Wang**<sup>2</sup>, **Wenchao Xu**<sup>2</sup>, **Xi Chen**<sup>1†</sup>, **Chu He**<sup>1†</sup>

<sup>1</sup>Wuhan University &nbsp;&nbsp; <sup>2</sup>The Hong Kong University of Science and Technology &nbsp;&nbsp; <sup>3</sup>Xidian University  
<sup>*</sup>Equal contribution. &nbsp;&nbsp; <sup>†</sup>Corresponding authors. &nbsp;&nbsp; Contact: [`chujie@whu.edu.cn`](mailto:chujie@whu.edu.cn)

<p>
  <a href="https://chujie-wang.github.io/S2Ctrl/">
    <img src="https://img.shields.io/badge/Project_Page-Live_Demos-1F5A8C?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page">
  </a>
  <a href="#live-asynchronous-demos">
    <img src="https://img.shields.io/badge/1×_Real--Time_Videos-5_Rollouts-2A8C6A?style=for-the-badge&logo=youtube&logoColor=white" alt="Live Demos">
  </a>
  <a href="checkpoints/ctsa_s2ctrl.pt">
    <img src="https://img.shields.io/badge/CTSA_Weights-1.71M_(6.6_MB)-0D1B2A?style=for-the-badge&logo=pytorch&logoColor=white" alt="CTSA Weights">
  </a>
  <a href="https://arxiv.org/abs/2612.45130">
    <img src="https://img.shields.io/badge/arXiv-2612.45130-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv 2612.45130">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-526071?style=for-the-badge" alt="MIT License">
  </a>
</p>

> *“A robot can begin reasoning about a correction before it knows whether it will need one.”*

</div>

---

<p align="center">
  <a href="https://chujie-wang.github.io/S2Ctrl/">
    <img src="assets/fig1_teaser.png" width="100%" alt="S2Ctrl Overview and Headline Results">
  </a>
</p>

## Highlights

- **Non-blocking speculative steering:** While a frozen VLA ($\pi_{0.5}$) continuously executes five-step action chunks, an independently pretrained frozen VLM asynchronously grounds reusable semantic anchors off the critical path (**`< 0.1 ms` mean control-loop wait** under `1.57–3.44 s` live VLM inference).
- **Cross-Temporal Semantic Alignment (CTSA):** A lightweight **1.71M-parameter** (`1,713,122`) Transformer reuses $\pi_{0.5}$'s live `16×16` PaliGemma feature grid and action-expert embeddings—with **zero extra vision backbone**—to contrast stale VLM anchors with current policy intent, cutting harmful interventions by **90.4%** (`197 → 19`).
- **Large-scale paired gains & zero-retraining transfer:** Across **10,000 paired episodes** on LIBERO and LIBERO-Pro, S²Ctrl raises 4-perturbation success by **+3.31 pp** ($p = 1.94\times 10^{-24}$) and Position + Task success by **+7.15 pp** ($p = 5.14\times 10^{-43}$, winning **50/50** matched reset cohorts). The exact same frozen CTSA transfers without retraining to `Qwen3.5-9B` and `lerobot/pi05_libero_finetuned`.

---

## Live Asynchronous Demos

Explore all five **1× Real-Time Wall-Clock (1080p, 30 FPS)** rollouts recorded directly from live concurrent execution on the **[Interactive Project Page](https://chujie-wang.github.io/S2Ctrl/#demos)**:

| # | Showcase | Mechanism | Live VLM Latency | Control Wait | Outcome | Watch |
| :-: | :--- | :--- | :---: | :---: | :--- | :---: |
| **01** | **Selective Target Redirection** | CTSA Learned Gating | `1.52 s` (9B) | `0.013 ms` | Reject @ t=25 (`−0.44`) → Accept @ t=30 (`+0.79`) → **✓ 7.58 s** vs. Direct ✗ | [▶ Play MP4](https://chujie-wang.github.io/S2Ctrl/assets/videos/01_target_redirection_selective_gating.mp4) |
| **02** | **Geometric Destination Redirection** | Deterministic Heading Rule | `3.46 s` (27B) | `0.037 ms` | Heading `169.3° > 65°` @ t=110 → **✓ 10.40 s** vs. Direct ✗ | [▶ Play MP4](https://chujie-wang.github.io/S2Ctrl/assets/videos/02_destination_redirection_geometric.mp4) |
| **03** | **Zero-Harm Selectivity** | CTSA Zero-Harm Preserve | `1.55 s` (9B) | `0.014 ms` | Rejected ×4 · Zero intervention → **Both ✓ (Zero Harm)** | [▶ Play MP4](https://chujie-wang.github.io/S2Ctrl/assets/videos/03_selectivity_zero_intervention.mp4) |
| **04** | **Trade-off A: Latency (`9B > 27B`)** | 3-Way Async Comparison | `1.52 s` vs `3.38 s` | `< 0.1 ms` | `9B` arrives @ t=15 → **✓ 7.58 s**; `27B` @ t=30 times out | [▶ Play MP4](https://chujie-wang.github.io/S2Ctrl/assets/videos/04_threeway_latency_advantage_9b.mp4) |
| **05** | **Trade-off B: Grounding (`27B > 9B`)** | 3-Way Async Comparison | `3.47 s` vs `1.68 s` | `< 0.1 ms` | `27B` tighter drawer box → **✓ 7.22 s**; `9B` box spills onto rack | [▶ Play MP4](https://chujie-wang.github.io/S2Ctrl/assets/videos/05_threeway_grounding_advantage_27b.mp4) |

<p align="center">
  <a href="https://chujie-wang.github.io/S2Ctrl/#demos">
    <img src="assets/figA3_filmstrips.png" width="100%" alt="Chronological MuJoCo Rollouts: Rescue, Preserve, and Grounding Failure Diagnosis">
  </a>
  <br>
  <sub><em>Chronological MuJoCo rollouts illustrating Apply-to-Rescue, Skip-to-Preserve, and upstream RGB appearance-swap diagnosis. Click image to watch all 5 interactive 1× real-time demos.</em></sub>
</p>

---

## Method Architecture

<p align="center">
  <img src="assets/fig2_arch.png" width="100%" alt="S2Ctrl Architecture and CTSA Module">
</p>

1. **Asynchronous Semantic Grounding ($\tau = 0$):** A frozen VLM (`Qwen3.8-27B` or `Qwen3.5-9B`) runs a single non-blocking query on the initial `agentview` frame to produce reusable 2D/3D anchors $(u_{\mathrm{tgt}}, u_{\mathrm{dst}}) \to (p_{\mathrm{tgt}}, p_{\mathrm{dst}})$, grasp type, and support attributes while $\pi_{0.5}$ acts continuously.
2. **Cross-Temporal Semantic Alignment (CTSA, `1.71M` params):** At each eligible five-step chunk boundary, CTSA bilinearly samples $\pi_{0.5}$'s live `16×16` PaliGemma feature grid at stale anchors $(u_{\mathrm{tgt}}, u_{\mathrm{dst}})$ and live policy intent $u_\pi(t)$, encodes nine role-embedded tokens via a two-layer Transformer, and forms comparative readout $z_t = \mathrm{LN}([H_{\mathrm{cls}}, H_{\mathrm{tgt}} - H_\pi, g_t])$ to predict counterfactual utility $\hat u_k$, rescue/harm scores $(\hat r_k, \hat h_k)$, and 3D refinements $\Delta\hat p$.
3. **Selective Steering & Handoff:** Trained strictly on LIBERO-90 counterfactual forks ($\Delta y = Y_t^k - Y_t^0 \in \{-1, 0, +1\}$), the gate accepts bounded Cartesian steering only when $(\hat u_k > \alpha_k,\; \hat r_k > \beta_k,\; \hat h_k < \gamma_k)$ before handing control back to frozen $\pi_{0.5}$.

---

## Main Results

### 1. Full 10,000-Episode Paired Evaluation (LIBERO & LIBERO-Pro)

| Setting | Pairs | Direct ($\pi_{0.5}$) | **S²Ctrl** | $\Delta$ (pp) | Int. Rate | Int. R / H | McNemar $p$ |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **Position** | 2,000 | 42.85% | **50.65%** | **+7.80** | 15.65% | 166 / 17 | $1.68\times 10^{-24}$ |
| **Task** | 2,000 | 47.15% | **53.65%** | **+6.50** | 12.45% | 144 / 6 | $7.20\times 10^{-20}$ |
| *Position + Task Avg.* | 4,000 | 45.00% | **52.15%** | **+7.15** | 14.05% | 310 / 23 | $5.14\times 10^{-43}$ |
| **Object** | 2,000 | 73.85% | 72.60% | -1.25 | 5.15% | 19 / 53 | $4.89\times 10^{-2}$ |
| **Language** | 2,000 | 86.15% | 86.35% | +0.20 | 0.85% | 0 / 7 | 0.731 (n.s.) |
| **4-Perturb Avg. (Pro)** | 8,000 | 62.50% | **65.81%** | **+3.31** | 8.53% | 329 / 83 | $1.94\times 10^{-24}$ |
| **Standard (LIBERO)** | 2,000 | 88.55% | 88.30% | -0.25 | 0.70% | 1 / 2 | 0.597 (n.s.) |
| **All-5 Avg.** | 10,000 | 67.71% | **70.31%** | **+2.60** | 6.96% | 330 / 85 | $8.42\times 10^{-22}$ |

### 2. Selectivity & Component Ablations (2,000 Paired Episodes, Reset Indices 0–9)

| Variant | Pos. | Task | Obj. | Lang. | 4-Perturb | Std. | **All-5** | Int. (%) | Int. R / H | $R - H$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| Direct ($\pi_{0.5}$) | 41.00 | 47.25 | 73.25 | 87.00 | 62.13 | 89.25 | 67.55 | 0.00 | — | — |
| S²Ctrl w/o CTSA | 43.00 | 59.25 | 61.75 | 75.25 | 59.81 | 80.00 | 63.85 | 21.90 | 111 / 197 | -86 |
| Tuned heuristic (no CTSA) | 46.25 | 55.75 | 67.00 | 79.00 | 62.00 | 81.25 | 65.85 | 15.25 | 87 / 124 | -37 |
| S²Ctrl w/o grasp recovery | 49.50 | 55.50 | 72.00 | 86.00 | 65.75 | 90.25 | 70.65 | 7.50 | 71 / 23 | +48 |
| Geometry-only gate (34D MLP) | 50.00 | 49.00 | 73.00 | 83.00 | 63.75 | 87.00 | 68.40 | 8.10 | 54 / 46 | +8 |
| **S²Ctrl (Full)** | 49.25 | 56.00 | 73.50 | 86.00 | **66.19** | 89.75 | **70.90** | 7.85 | **75 / 19** | **+56** |
| Destination-only (no CTSA) | 50.50 | 48.50 | 75.25 | 86.75 | 65.25 | 90.25 | 70.25 | 5.10 | 50 / 9 | +41 |
| w/o target redirection | 49.25 | 50.75 | 75.25 | 87.25 | 65.63 | 89.50 | 70.40 | 4.90 | 54 / 5 | +49 |
| w/o destination redirection | 42.25 | 52.25 | 71.00 | 85.50 | 62.75 | 88.50 | 67.90 | 2.55 | 23 / 14 | +9 |
| S²Ctrl + Oracle 3D anchors | 52.00 | 50.75 | 74.25 | 86.25 | 65.81 | 90.00 | 70.65 | 6.80 | 67 / 5 | +62 |

<p align="center">
  <img src="assets/fig_ctsa_selectivity.png" width="100%" alt="Intervention Selectivity Across Five Gate Architectures on Four Unseen LIBERO-90 Scenes">
</p>

### 3. Live Concurrent Execution Cost (240 Matched Position & Task Episodes)

| Controller | Step Cap | Solved | Mean (%) | Steps/ep | Wall Time | VLM Wait | In Tokens/ep |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Direct ($\pi_{0.5}$) | 1× | 113/240 | 47.08 | 261.5 | — | 0.0 s | 0 |
| Harness VLA | 1× / 4× / 5× | 39 / 116 / 121 | 16.25 / 48.33 / 50.42 | 305–870 | — | — | — |
| Harness VLA | 10,000 | 130/240 | 54.17 | 1,000.6 | 2,204.4 s | 2,091.4 s | 2,526,367 |
| **S²Ctrl (Live, 27B)** | 1× | 120/240 | 50.00 | 257.0 | **16.6 s** | **0.0 s** | **418** |
| **S²Ctrl (Live, 9B)** | 1× | **127/240** | **52.92** | **255.3** | **15.3 s** | **0.0 s** | **418** |
| S²Ctrl (Controlled, 27B, step 15) | 1× | 133/240 | 55.42 | 256.7 | — | 0.0 s | — |

<p align="center">
  <img src="assets/fig3_systems.png" width="100%" alt="Anchor Delivery Lag Sweep and Success vs Execution Cost">
</p>

### 4. Zero-Retraining Cross-VLM & Cross-VLA Transfer (2,000 Pairs)

| Transfer Setting | VLM Backbone | $\pi_{0.5}$ Backend | $\Delta$ Pos+Task | 4-Perturb (Direct $\to$ S²Ctrl) | $\Delta$ Pro ($p$) | Int. R / H |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: |
| Default | `Qwen3.8-27B` | RLinf $\pi_{0.5}$ | +8.50 pp | 62.13% $\to$ 66.19% | +4.06 ($8.09\times 10^{-8}$) | 75 / 19 |
| **Cross-VLM** | `Qwen3.5-9B` | RLinf $\pi_{0.5}$ | +3.63 pp | 62.13% $\to$ 63.75% | **+1.63** ($0.022$) | 44 / 37 |
| **Cross-VLA** | `Qwen3.8-27B` | LeRobot $\pi_{0.5}$ | +4.88 pp | 55.94% $\to$ 57.94% | **+2.00** ($3.13\times 10^{-4}$) | **45 / 6** |

<details>
<summary><b>Click to view CTSA Score Space, Step Savings (−37.6%), and Harm Breakdown</b></summary>
<p align="center">
  <img src="assets/fig4_xray.png" width="100%" alt="CTSA Score Space, Rescue Step Savings, and Harm Breakdown across 10,000 Pairs">
</p>
</details>

---

## Repository Structure

```text
S2Ctrl/
├── assets/
│   ├── fig1_teaser.png             # Teaser & headline summary
│   ├── fig2_arch.png               # S2Ctrl & CTSA architecture
│   ├── fig_ctsa_selectivity.png    # Gate selectivity curves across 5 architectures (3 seeds)
│   ├── fig3_systems.png            # Anchor delay sweep & Pareto efficiency frontier
│   ├── fig4_xray.png               # CTSA score space, rescue step savings, harm taxonomy
│   └── figA3_filmstrips.png        # Chronological qualitative MuJoCo rollouts
├── checkpoints/
│   └── ctsa_s2ctrl.pt              # Released frozen CTSA weights (1.71M params, 6.6 MB)
├── configs/
│   └── libero_cameras.json         # Calibrated MuJoCo camera parameters for LIBERO suites
├── s2ctrl/
│   ├── camera.py                   # Camera projection, ray-plane intersection, task scope filter
│   ├── controller.py               # Non-blocking speculative steering loop & bounded Cartesian servo
│   ├── env.py                      # LIBERO / LIBERO-Pro environment wrapper & paired CRN noise
│   ├── grounding.py                # Async VLM grounding prompt, JSON parser, and HTTP client
│   ├── model.py                    # CTSA module (1.71M params) & view-invariant geometry features
│   └── vla.py                      # Frozen RLinf & LeRobot pi0.5 wrappers with zero-cost feature tap
├── scripts/
│   ├── collect_counterfactuals.py  # LIBERO-90 counterfactual state-forking collector
│   ├── train_ctsa.py               # CTSA training & scene-disjoint LIBERO-90 calibration
│   ├── ground_anchors.py           # Batch VLM semantic grounding via OpenAI-compatible vLLM API
│   ├── eval_s2ctrl.py              # Paired evaluation runner (controlled async & live-online)
│   └── summarize_results.py        # Paired metrics & exact two-sided McNemar significance test
└── run_scripts/
    ├── train_ctsa.sh
    ├── eval_main.sh
    ├── eval_live_async.sh
    └── eval_transfer.sh
```

---

## Installation

1. Install this package in editable mode:
```bash
pip install -e .
```

2. Install the upstream simulation and frozen foundation model environments according to their official repositories:
   - **LIBERO & LIBERO-Pro** benchmarks (`libero`, `robosuite`, `mujoco`).
   - **Frozen VLA backend:** `RLinf` ([`RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT`](https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT)) and/or `lerobot` ([`lerobot/pi05_libero_finetuned`](https://huggingface.co/lerobot/pi05_libero_finetuned)).
   - **Frozen VLM server (for live async or anchor grounding):** `vLLM` serving an OpenAI-compatible chat completions endpoint (e.g., `Qwen3.8-27B` or `Qwen3.5-9B`).

---

## Pretrained CTSA Checkpoint

The released CTSA checkpoint ([`checkpoints/ctsa_s2ctrl.pt`](checkpoints/ctsa_s2ctrl.pt), **6.6 MB**, `1,713,122` parameters) is included directly in this repository and contains:
- `model_state`: trained CTSA weights (`d_model=192`, `n_heads=4`, `n_layers=2`).
- `geo_mean`, `geo_std`: 41-dimensional feature standardization statistics computed on the LIBERO-90 training split.
- `thresholds`: LIBERO-90 scene-disjoint calibrated gate thresholds (`tau_u=0.0`, `tau_r=0.30`, `tau_h=0.20`, `tau_u3=0.40`, `tau_r3=0.35`, `tau_h3=0.08`).

```python
import torch
from s2ctrl.model import load_ctsa_checkpoint

ctsa, geo_mean, geo_std, thresholds = load_ctsa_checkpoint(
    "checkpoints/ctsa_s2ctrl.pt",
    device=torch.device("cuda"),
)
```

---

## Quick Start

### 1. Live Asynchronous Evaluation (Real Concurrent VLM + VLA, Zero Stall)
`run_scripts/eval_live_async.sh` runs genuine concurrent inference with zero precomputed anchors: at $t=0$, a background thread sends the live `agentview` frame to the VLM server while frozen $\pi_{0.5}$ executes uninterrupted at control rate, polling non-blockingly at five-step chunk boundaries (`< 0.1 ms` measured control-loop wait).

```bash
export VLA_CKPT=/path/to/RLinf-Pi05-LIBERO-130-fullshot-SFT
export TOKENIZER=/path/to/paligemma_tokenizer.model
export VLM_ENDPOINT=http://127.0.0.1:8000/v1/chat/completions
export VLM_MODEL=Qwen3.8-27B

# Quick 10-episode live async demo (set MAX_EPS=0 for the full split)
MAX_EPS=10 bash run_scripts/eval_live_async.sh
```

### 2. Paired Benchmark Evaluation (LIBERO & LIBERO-Pro)
```bash
export VLA_CKPT=/path/to/RLinf-Pi05-LIBERO-130-fullshot-SFT
export TOKENIZER=/path/to/paligemma_tokenizer.model
export ANCHORS=/path/to/anchors.jsonl
bash run_scripts/eval_main.sh
```
Ablations are supported directly via CLI flags on `scripts/eval_s2ctrl.py`:
- `--disable-ctsa`: Evaluate without CTSA gating.
- `--tuned-heuristic`: Tightened geometric heuristic baseline without CTSA or grasp recovery.
- `--disable-target-redirection` / `--disable-destination-redirection` / `--disable-grasp-recovery`: Channel ablations.
- `--ready-step <K>`: Controlled asynchronous anchor arrival lag sweep (default `15`).

### 3. Zero-Retraining Cross-VLA Transfer (`lerobot/pi05_libero_finetuned`)
```bash
export LEROBOT_CKPT=lerobot/pi05_libero_finetuned
export ANCHORS=/path/to/anchors.jsonl
bash run_scripts/eval_transfer.sh
```

### 4. Training CTSA from Scratch on LIBERO-90 Counterfactuals
```bash
python scripts/collect_counterfactuals.py \
  --anchors data/libero90_anchors.jsonl \
  --output-dir data/libero90_counterfactual \
  --vla-checkpoint /path/to/RLinf-Pi05-LIBERO-130-fullshot-SFT \
  --tokenizer /path/to/paligemma_tokenizer.model \
  --shard 0 --num-shards 4

bash run_scripts/train_ctsa.sh
```

---

## Citation

If you find **S²Ctrl** useful in your research, please consider citing:

```bibtex
@article{wang2026s2ctrl,
  title={{S$^2$Ctrl}: Speculative Steering for Non-Blocking {VLA} Control},
  author={Chujie Wang and Yuhao Pan and Sibo He and Zien Wang and Wenchao Xu and Xi Chen and Chu He},
  journal={arXiv preprint arXiv:2612.45130},
  year={2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
