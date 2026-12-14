#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
# One component of the full model removed at a time (IDD-AW, seed 42).
IDDAW=${IDDAW:-data/idd_aw_paired}
python train.py --data_root "$IDDAW" --out_dir runs/abl_no_ms_ssim      --loss lpips
python train.py --data_root "$IDDAW" --out_dir runs/abl_no_lpips        --loss ms_ssim
python train.py --data_root "$IDDAW" --out_dir runs/abl_no_ema          --no_ema
python train.py --data_root "$IDDAW" --out_dir runs/abl_no_lime_clahe   --no_enhancement
python train.py --data_root "$IDDAW" --out_dir runs/abl_no_haar         --input none
