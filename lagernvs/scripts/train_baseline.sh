#!/usr/bin/env bash
# Train official LagerNVS baseline on DL3DV (or RE10K)
set -euo pipefail

NPROC="${1:-8}"
CFG="${2:-config/train_dl3dv.yaml}"

torchrun --nproc_per_node="$NPROC" train.py "$CFG" exp_name=lagernvs_baseline
