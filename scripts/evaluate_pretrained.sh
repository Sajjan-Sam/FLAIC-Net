#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
# Scores the released weights on the official IDD-AW and RANUS test sets.
IDDAW=${IDDAW:-data/idd_aw_paired}
RANUS=${RANUS:-data/RANUS}
python evaluate.py --data_root "$IDDAW" --split test --expected_pairs 1095 --ckpt weights/flaicnet_iddaw.pth --out_dir eval_results/iddaw
python evaluate.py --data_root "$RANUS" --manifest splits/ranus_manifest.csv \
    --split test --expected_pairs 664 --ckpt weights/flaicnet_ranus.pth --out_dir eval_results/ranus
