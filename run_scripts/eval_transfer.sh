set -euo pipefail

LEROBOT_CKPT="${LEROBOT_CKPT:?Set LEROBOT_CKPT to lerobot/pi05_libero_finetuned path or repo id}"
ANCHORS="${ANCHORS:-data/anchors_qwen38_27b.jsonl}"

python scripts/eval_s2ctrl.py \
  --mode direct \
  --backend lerobot \
  --vla-checkpoint "${LEROBOT_CKPT}" \
  --output-dir outputs/lerobot_direct \
  --seed-start 0 \
  --seed-end 10

python scripts/eval_s2ctrl.py \
  --mode s2ctrl \
  --backend lerobot \
  --vla-checkpoint "${LEROBOT_CKPT}" \
  --ctsa-checkpoint checkpoints/ctsa_s2ctrl.pt \
  --anchors "${ANCHORS}" \
  --ready-step 15 \
  --output-dir outputs/lerobot_s2ctrl \
  --seed-start 0 \
  --seed-end 10

python scripts/summarize_results.py \
  --direct outputs/lerobot_direct/results \
  --s2ctrl outputs/lerobot_s2ctrl/results \
  --json-out outputs/summary_lerobot_transfer.json
