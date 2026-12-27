<div align="center">

# S²Ctrl: Speculative Steering for Non-Blocking VLA Control

**Chujie Wang**<sup>1*</sup>, **Yuhao Pan**<sup>2*</sup>, **Sibo He**<sup>3*</sup>, **Xi Chen**<sup>1†</sup>, **Chu He**<sup>1†</sup>

<sup>1</sup>Wuhan University &nbsp;&nbsp; <sup>2</sup>The Hong Kong University of Science and Technology &nbsp;&nbsp; <sup>3</sup>Xidian University  
<sup>*</sup>Equal contribution. &nbsp;&nbsp; <sup>†</sup>Corresponding authors. &nbsp;&nbsp; Contact: `chujie@whu.edu.cn`

</div>

---

<p align="center">
  <img src="assets/fig1_teaser.png" width="100%" alt="S2Ctrl Overview and Headline Results">
</p>

## Overview

General-purpose vision-language models (VLMs) offer strong semantic understanding and reasoning, yet their high inference latency and potential for harmful interventions limit their deployment in real-time robot control. **S²Ctrl** is a speculative steering framework for non-blocking vision-language-action (VLA) control:

- **Non-blocking speculative steering:** While a frozen VLA ($\pi_{0.5}$) continuously executes five-step action chunks, an independently pretrained frozen VLM asynchronously grounds reusable semantic anchors off the critical path of control.
- **Cross-Temporal Semantic Alignment (CTSA):** A lightweight **1.71M-parameter** (`1,713,122`) Transformer module reuses the VLA's live PaliGemma feature grid and action-expert embeddings—with zero additional vision backbone—to contrast earlier VLM anchors with current policy intent and selectively decide when steering improves counterfactual task utility.
- **Zero-leakage training & zero-retraining transfer:** Trained and calibrated strictly on LIBERO-90 counterfactual forks, the same frozen CTSA checkpoint transfers directly to unseen LIBERO-Pro perturbations, alternative VLM backbones (`Qwen3.5-9B`), and alternative $\pi_{0.5}$ implementations (`lerobot/pi05_libero_finetuned`) without retraining.

<p align="center">
  <img src="assets/fig2_arch.png" width="100%" alt="S2Ctrl Architecture">
</p>

---

## Main Results

### 1. Full 10,000-Episode Paired Evaluation (LIBERO & LIBERO-Pro)

| Setting | Episodes | Direct ($\pi_{0.5}$) | **S²Ctrl** | $\Delta$ (pp) | Int. Rate | Int. Rescued / Harmed | McNemar $p$ |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **Standard** | 2,000 | 88.55% | 88.30% | -0.25 | 0.70% | 1 / 2 | 0.597 (n.s.) |
| **Position** | 2,000 | 42.85% | **50.65%** | **+7.80** | 15.65% | 166 / 17 | $1.68\times 10^{-24}$ |
| **Task** | 2,000 | 47.15% | **53.65%** | **+6.50** | 12.45% | 144 / 6 | $7.20\times 10^{-20}$ |
| *Position + Task Avg.* | 4,000 | 45.00% | **52.15%** | **+7.15** | 14.05% | 310 / 23 | $5.14\times 10^{-43}$ |
| **Object** | 2,000 | 73.85% | 72.60% | -1.25 | 5.15% | 19 / 53 | $4.89\times 10^{-2}$ |
| **Language** | 2,000 | 86.15% | 86.35% | +0.20 | 0.85% | 0 / 7 | 0.731 (n.s.) |
| **4-Perturb Avg.** | 8,000 | 62.50% | **65.81%** | **+3.31** | 8.53% | 329 / 83 | $1.94\times 10^{-24}$ |
| **All-5 Avg.** | 10,000 | 67.71% | **70.31%** | **+2.60** | 6.96% | 330 / 85 | $8.42\times 10^{-22}$ |

### 2. Selective Alignment Ablation (2,000-Episode Paired Subset)

| Method | 4-Perturb SR | Standard SR | All-5 SR ($\Delta$) | Int. Rate | Int. Rescued / Harmed | Harm Reduction |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| Direct ($\pi_{0.5}$) | 62.13% | 89.25% | 67.55% (0.00) | 0.00% | 0 / 0 | — |
| S²Ctrl w/o CTSA | 59.81% | 80.00% | 63.85% (-3.70) | 21.90% | 111 / 197 | 0.0% |
| **S²Ctrl (Full)** | **66.19%** | **89.75%** | **70.90% (+3.35)** | 7.85% | **75 / 19** | **-90.4%** |

### 3. Zero-Retraining Transfer (2,000-Episode Paired Subset)

| Transfer Setting | VLM | VLA Backend | Pos+Task $\Delta$ | 4-Perturb (Direct $\to$ S²Ctrl) | All-5 (Direct $\to$ S²Ctrl) |
| :--- | :--- | :--- | ---: | :---: | :---: |
| Default | `Qwen3.8-27B` | RLinf $\pi_{0.5}$ | +8.50 pp | 62.13% $\to$ 66.19% (+4.06) | 67.55% $\to$ 70.90% (+3.35) |
| Cross-VLM | `Qwen3.5-9B` | RLinf $\pi_{0.5}$ | +3.63 pp | 62.13% $\to$ 63.75% (+1.63) | 67.55% $\to$ 68.40% (+0.85) |
| Cross-VLA | `Qwen3.8-27B` | LeRobot $\pi_{0.5}$ | +4.88 pp | 55.94% $\to$ 57.94% (+2.00) | 64.30% $\to$ 65.65% (+1.35) |

---

## Repository Structure

```text
S2Ctrl/
├── assets/
│   ├── fig1_teaser.png
│   └── fig2_arch.png
├── checkpoints/
│   └── ctsa_s2ctrl.pt          # Released frozen CTSA weights (1.71M params, 6.6 MB)
├── configs/
│   └── libero_cameras.json     # Calibrated MuJoCo camera parameters for LIBERO suites
├── s2ctrl/
│   ├── camera.py               # Camera projection, ray-plane intersection, task scope filter
│   ├── controller.py           # Non-blocking speculative steering loop & bounded Cartesian servo
│   ├── env.py                  # LIBERO / LIBERO-Pro environment wrapper & paired CRN noise
│   ├── grounding.py            # Async VLM grounding prompt, JSON parser, and HTTP client
│   ├── model.py                # CTSA module (1.71M params) & view-invariant geometry features
│   └── vla.py                  # Frozen RLinf & LeRobot pi0.5 wrappers with zero-cost feature tap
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

1. Install this repository in editable mode:
```bash
pip install -e .
```

2. Install the upstream simulation and frozen foundation model environments according to their official repositories:
   - **LIBERO & LIBERO-Pro** benchmarks (`libero`, `robosuite`, `mujoco`).
   - **Frozen VLA backend:** `RLinf` (`RLinf-Pi05-LIBERO-130-fullshot-SFT`) and/or `lerobot` (`lerobot/pi05_libero_finetuned`).
   - **Frozen VLM server (for live async or anchor grounding):** `vLLM` serving an OpenAI-compatible chat completions endpoint (e.g., `Qwen3.8-27B` or `Qwen3.5-9B`).

---

## Pretrained CTSA Checkpoint

The released CTSA checkpoint (`checkpoints/ctsa_s2ctrl.pt`, **6.6 MB**, `1,713,122` parameters) is included directly in this repository and contains:
- `model_state`: trained CTSA weights (`d_model=192`, `n_heads=4`, `n_layers=2`).
- `geo_mean`, `geo_std`: 41-dimensional feature standardization statistics computed on the LIBERO-90 training split.
- `thresholds`: LIBERO-90 scene-disjoint calibrated gate thresholds (`tau_u=0.0`, `tau_r=0.30`, `tau_h=0.20`, `tau_u3=0.40`, `tau_r3=0.35`, `tau_h3=0.08`).

Loading in Python:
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
`run_scripts/eval_live_async.sh` runs genuine concurrent inference with zero precomputed anchors: at $t=0$, a background thread sends the live `agentview` frame to the VLM server while frozen $\pi_{0.5}$ executes uninterrupted at control rate, polling non-blockingly at five-step chunk boundaries (`vlm_stall_s = 0.0`).

Serve any OpenAI-compatible VLM via `vLLM` (e.g., `Qwen3.8-27B` on port `8000`), then run a quick 10-episode hands-on live demo or full evaluation:
```bash
export VLA_CKPT=/path/to/RLinf-Pi05-LIBERO-130-fullshot-SFT
export TOKENIZER=/path/to/paligemma_tokenizer.model
export VLM_ENDPOINT=http://127.0.0.1:8000/v1/chat/completions
export VLM_MODEL=Qwen3.8-27B

# Quick 10-episode live async demo (set MAX_EPS=0 for the full split)
MAX_EPS=10 bash run_scripts/eval_live_async.sh
```
Each episode prints live non-blocking telemetry (`rollout`, `vlm`, `arrived@step`, `stall=0.00s`, `ctsa` kernel latency, and executed steering operations), followed by an end-of-run summary.

### 2. Paired Benchmark Evaluation (LIBERO & LIBERO-Pro)
```bash
export VLA_CKPT=/path/to/RLinf-Pi05-LIBERO-130-fullshot-SFT
export TOKENIZER=/path/to/paligemma_tokenizer.model
export ANCHORS=/path/to/anchors.jsonl
bash run_scripts/eval_main.sh
```
Ablations are supported directly via CLI flags on `scripts/eval_s2ctrl.py`:
- `--disable-ctsa`: Evaluate without CTSA gating.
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
  title={S$^2$Ctrl: Speculative Steering for Non-Blocking VLA Control},
  author={Wang, Chujie and Pan, Yuhao and He, Sibo and Chen, Xi and He, Chu},
  journal={arXiv preprint},
  year={2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
