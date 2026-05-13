#!/bin/bash
# ============================================================
# Train FFT-STAN on MSR-VTT
# Usage: bash scripts/train_fftstan.sh
# ============================================================

echo "=========================================="
echo "  Training FFT-STAN on MSR-VTT"
echo "  Model: CLIP ViT-B/32 + FFT Module"
echo "=========================================="

export CUDA_VISIBLE_DEVICES=1,2

torchrun \
    --nproc_per_node=2 \
    --master_port=20002 \
    tools/train.py \
    configs/exp/stan/stan_msrvtt_b32_fft.py \
    --launcher pytorch

echo "Training complete!"
echo "Checkpoints saved to: work_dirs/stan_msrvtt_b32_fft/"
