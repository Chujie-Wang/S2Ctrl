set -euo pipefail

VLA_CKPT="${VLA_CKPT:?Set VLA_CKPT to the frozen pi0.5 checkpoint directory}"
TOKENIZER="${TOKENIZER:?Set TOKENIZER to the PaliGemma sentencepiece model path}"
VLM_ENDPOINT="${VLM_ENDPOINT:-http://127.0.0.1:8000/v1/chat/completions}"
VLM_MODEL="${VLM_MODEL:-Qwen3.8-27B}"
LIBERO_CFG="${LIBERO_CONFIG_PATH:-}"
MAX_EPS="${MAX_EPS:-0}"

python scripts/eval_s2ctrl.py \
  --mode s2ctrl \
  --backend rlinf \
  --vla-checkpoint "${VLA_CKPT}" \
  --tokenizer "${TOKENIZER}" \
  --ctsa-checkpoint checkpoints/ctsa_s2ctrl.pt \
  --libero-config-path "${LIBERO_CFG}" \
  --live-vlm \
  --vlm-endpoint "${VLM_ENDPOINT}" \
  --vlm-model "${VLM_MODEL}" \
  --perturbations swap,task \
  --seed-start 0 \
  --seed-end 10 \
  --max-episodes "${MAX_EPS}" \
  --output-dir outputs/s2ctrl_live_async
