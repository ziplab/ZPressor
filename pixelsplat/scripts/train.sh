#!/usr/bin/env bash
# Train pixelSplat Baseline vs. pixelSplat + ZPressor vs. pixelSplat + ZPressor++ on RealEstate10K
set -euo pipefail

MODE="${1:-zpressor_pp}"  # baseline | zpressor | zpressor_pp

if [ "$MODE" = "baseline" ]; then
  python -m src.main +experiment=re10k_4_view \
    model.encoder.use_cluster=false \
    wandb.name=pixelsplat-re10k-baseline-n200-256x256
elif [ "$MODE" = "zpressor" ]; then
  python -m src.main +experiment=re10k_12_4_view \
    model.encoder.use_cluster=true \
    model.encoder.compressor_type=zpressor \
    wandb.name=pixelsplat-re10k-zpressor-n200-256x256
elif [ "$MODE" = "zpressor_pp" ]; then
  python -m src.main +experiment=re10k_12_4_view \
    model.encoder.use_cluster=true \
    model.encoder.compressor_type=zpressor_pp \
    model.encoder.zpressor_pp_adaptive=true \
    model.encoder.zpressor_pp_gamma=1.0 \
    model.encoder.zpressor_pp_n_min=2 \
    model.encoder.zpressor_pp_beta_kl=1e-5 \
    wandb.name=pixelsplat-re10k-zpressor_pp-n200-256x256
else
  echo "Usage: bash scripts/train.sh [baseline|zpressor|zpressor_pp]"
  exit 1
fi
