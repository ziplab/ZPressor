#!/usr/bin/env bash
# Train unified ZPressor++ on frozen pretrained LVSM Decoder-Only (RE10K, elastic budgets A in {4,6,8,10,12})
set -euo pipefail

NPROC="${1:-8}"
BACKBONE_CKPT="${2:-./pretrained/lvsm_scene_decoder_only_re10k.pt}"

torchrun --nproc_per_node="$NPROC" train.py \
  --config configs/LVSM_scene_decoder_only_zpressor_pp.yaml \
  model.zpressor_pp.pretrained_backbone="$BACKBONE_CKPT"
