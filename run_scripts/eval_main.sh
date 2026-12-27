set -euo pipefail

VLA_CKPT="${VLA_CKPT:?Set VLA_CKPT to the frozen pi0.5 checkpoint directory}"
TOKENIZER="${TOKENIZER:?Set TOKENIZER to the PaliGemma sentencepiece model path}"
ANCHORS="${ANCHORS:-data/anchors_qwen38_27b.jsonl}"
LIBERO_CFG="${LIBERO_CONFIG_PATH:-}"

python scripts/eval_s2ctrl.py \
  --mode direct \
  --backend rlinf \
  --vla-checkpoint "${VLA_CKPT}" \
  --tokenizer "${TOKENIZER}" \
  --libero-config-path "${LIBERO_CFG}" \
  --output-dir outputs/direct \
  --seed-start 0 \
  --seed-end 50

python scripts/eval_s2ctrl.py \
  --mode s2ctrl \
  --backend rlinf \
  --vla-checkpoint "${VLA_CKPT}" \
  --tokenizer "${TOKENIZER}" \
  --ctsa-checkpoint checkpoints/ctsa_s2ctrl.pt \
  --anchors "${ANCHORS}" \
  --ready-step 15 \
  --libero-config-path "${LIBERO_CFG}" \
  --output-dir outputs/s2ctrl \
  --seed-start 0 \
  --seed-end 50

python scripts/summarize_results.py \
  --direct outputs/direct/results \
  --s2ctrl outputs/s2ctrl/results \
  --json-out outputs/summary_main.json
