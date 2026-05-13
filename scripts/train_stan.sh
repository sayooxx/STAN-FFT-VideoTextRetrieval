#!/bin/bash
# ============================================================
# Train STAN on MSR-VTT
# Usage: bash scripts/train_stan.sh
# ============================================================

echo "=========================================="
echo "  Training STAN on MSR-VTT"
echo "  Model: CLIP ViT-B/32 + Self-Attention"
echo "=========================================="

export CUDA_VISIBLE_DEVICES=1,2

torchrun \
    --nproc_per_node=2 \
    --master_port=20001 \
    tools/train.py \
    configs/exp/stan/stan_msrvtt_b32_hf.py \
    --launcher pytorch

echo "Training complete!"
echo "Checkpoints saved to: work_dirs/stan_msrvtt_b32_hf/"
