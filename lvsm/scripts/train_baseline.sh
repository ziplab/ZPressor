#!/usr/bin/env bash
# Train official LVSM Decoder-Only baseline (full 170.8M params) on RE10K
set -euo pipefail

NPROC="${1:-8}"
torchrun --nproc_per_node="$NPROC" train.py --config configs/LVSM_scene_decoder_only.yaml
