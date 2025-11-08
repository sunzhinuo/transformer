#!/bin/bash

# ======================
# Train Decoder-only Transformer
# ======================

set -e

SEED=42
DEVICE=${1:-cuda}
EXP_NAME=${2:-baseline}

echo "Running training with:"
echo "SEED=$SEED DEVICE=$DEVICE EXP_NAME=$EXP_NAME"

# 创建结果目录
mkdir -p results/$EXP_NAME

python src/train.py \
    --epochs 10 \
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
    --num_layers 4 \
    --save_dir "results/$EXP_NAME" \
    --exp_name $EXP_NAME

echo "✅ Training completed! Results saved to results/$EXP_NAME"