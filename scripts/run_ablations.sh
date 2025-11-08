#!/bin/bash

# ======================
# Run Ablation Studies
# ======================

set -e

SEED=42
DEVICE=${1:-cuda}

echo "Running ablation studies with:"
echo "SEED=$SEED DEVICE=$DEVICE"

python src/ablations.py \
    --epochs 8 \
    --batch_size 32 \
    --block_size 128 \
    --lr 3e-4 \
    --weight_decay 0.1 \
    --grad_clip 1.0 \
    --dropout 0.1 \
    --device $DEVICE \
    --seed $SEED \
    --embed_dim 128 \
    --n_heads 4 \
    --num_layers 4

echo "✅ Ablation studies completed! Results saved to results/ablations/"