#!/usr/bin/env bash
# Train unified ZPressor++ on frozen pretrained LagerNVS (DL3DV, elastic budgets A in {4,6,8,10,12})
set -euo pipefail

NPROC="${1:-8}"
BACKBONE_CKPT="${2:-pretrained/lagernvs_dl3dv_2-6_v_256.pt}"

torchrun --nproc_per_node="$NPROC" train_zpressor_pp.py config/train_dl3dv_zpressor_pp.yaml \
  zpressor_pp.pretrained_backbone="$BACKBONE_CKPT" \
  exp_name=lagernvs_dl3dv_zpressor_pp
