#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
# Full model on RANUS. The paper run had cuDNN switched off.
RANUS=${RANUS:-data/RANUS}
python train.py --data_root "$RANUS" --manifest splits/ranus_manifest.csv \
    --out_dir runs/ranus --seed 42 --disable_cudnn
