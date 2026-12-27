set -euo pipefail

python scripts/train_ctsa.py \
  --shards "data/libero90_counterfactual/*.pt" \
  --anchors data/libero90_anchors.jsonl \
  --output checkpoints/ctsa_s2ctrl.pt \
  --epochs 45 \
  --batch-size 64 \
  --lr 3e-4 \
  --weight-decay 2e-2 \
  --seed 42
