#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
# Input representations (IDD-AW, seed 42). The full model (--input haar) is scripts/train_iddaw.sh.
IDDAW=${IDDAW:-data/idd_aw_paired}
for mode in nir none sobel laplacian haar_ll haar2; do
    python train.py --data_root "$IDDAW" --out_dir runs/input_$mode --input $mode
done
