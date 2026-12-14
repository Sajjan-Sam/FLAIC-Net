#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
# Full model on IDD-AW with the paper settings (the defaults of train.py).
IDDAW=${IDDAW:-data/idd_aw_paired}
python train.py --data_root "$IDDAW" --out_dir runs/iddaw --seed 42
