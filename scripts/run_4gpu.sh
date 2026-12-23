#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export RUN_DIR=${RUN_DIR:-results/baseline}
export MODE=${MODE:-constant}
mkdir -p "$RUN_DIR"
torchrun --standalone --nproc_per_node=4 scripts/train.py --train data/train.bin --val data/val.bin --out "$RUN_DIR" --mode "$MODE" "$@"
