#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
# Loss combinations with the full 8-channel input (IDD-AW, seed 42).
# The full model (ms_ssim+lpips) is scripts/train_iddaw.sh.
IDDAW=${IDDAW:-data/idd_aw_paired}
for loss in ms_ssim lpips l1+ms_ssim l1+lpips l1+ms_ssim+lpips; do
    python train.py --data_root "$IDDAW" --out_dir runs/loss_${loss//+/_} --loss $loss
done
