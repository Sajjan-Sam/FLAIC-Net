#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
# With and without the Haar bands, five seeds each (IDD-AW).
IDDAW=${IDDAW:-data/idd_aw_paired}
for seed in 42 123 777 2024 3407; do
    python train.py --data_root "$IDDAW" --out_dir runs/haar_seed$seed    --seed $seed
    python train.py --data_root "$IDDAW" --out_dir runs/no_haar_seed$seed --seed $seed --input none
done
