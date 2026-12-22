#!/usr/bin/env bash
# Train MVSplat Baseline vs. MVSplat + ZPressor vs. MVSplat + ZPressor++ on RealEstate10K
set -euo pipefail

MODE="${1:-zpressor_pp}"  # baseline | zpressor | zpressor_pp

if [ "$MODE" = "baseline" ]; then
  python -m src.main +experiment=re10k \
    data_loader.train.batch_size=1 \
    dataset.view_sampler.num_context_views=12 \
    dataset.view_sampler.num_target_views=8 \
    model.encoder.use_cluster=false \
    output_dir=checkpoints/mvsplat-re10k-baseline-n200-256x256
elif [ "$MODE" = "zpressor" ]; then
  python -m src.main +experiment=re10k \
    data_loader.train.batch_size=1 \
    dataset.view_sampler.num_context_views=12 \
    dataset.view_sampler.num_target_views=8 \
    model.encoder.use_cluster=true \
    model.encoder.compressor_type=zpressor \
    model.encoder.cluster_num=6 \
    output_dir=checkpoints/mvsplat-re10k-zpressor-n200-256x256
elif [ "$MODE" = "zpressor_pp" ]; then
  python -m src.main +experiment=re10k \
    data_loader.train.batch_size=1 \
    dataset.view_sampler.num_context_views=12 \
    dataset.view_sampler.num_target_views=8 \
    model.encoder.use_cluster=true \
    model.encoder.compressor_type=zpressor_pp \
    model.encoder.zpressor_pp_adaptive=true \
    model.encoder.zpressor_pp_gamma=1.0 \
    model.encoder.zpressor_pp_n_min=2 \
    model.encoder.zpressor_pp_beta_kl=1e-5 \
    output_dir=checkpoints/mvsplat-re10k-zpressor_pp-n200-256x256
else
  echo "Usage: bash scripts/train.sh [baseline|zpressor|zpressor_pp]"
  exit 1
fi
