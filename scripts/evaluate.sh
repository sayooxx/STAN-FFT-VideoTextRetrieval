#!/bin/bash
# ============================================================
# Evaluate a trained model on MSR-VTT test split
# Usage: bash scripts/evaluate.sh <config> <checkpoint>
# Example:
#   bash scripts/evaluate.sh \
#     configs/exp/stan/stan_msrvtt_b32_hf.py \
#     work_dirs/stan_msrvtt_b32_hf/best_retrieval_R1_epoch_5_44.6000.pth
# ============================================================

CONFIG=$1
CHECKPOINT=$2

if [ -z "$CONFIG" ] || [ -z "$CHECKPOINT" ]; then
    echo "Usage: bash scripts/evaluate.sh <config> <checkpoint>"
    exit 1
fi

export CUDA_VISIBLE_DEVICES=1,2

echo "=========================================="
echo "  Evaluating model on MSR-VTT"
echo "  Config:     $CONFIG"
echo "  Checkpoint: $CHECKPOINT"
echo "=========================================="

torchrun \
    --nproc_per_node=2 \
    --master_port=20003 \
    tools/test.py \
    $CONFIG \
    --checkpoint $CHECKPOINT \
    --launcher pytorch

