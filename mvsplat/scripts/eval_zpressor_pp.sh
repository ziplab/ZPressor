#!/usr/bin/env bash
# Evaluate MVSplat + ZPressor++ on RE10K or zero-shot ACID across 8/16/24/36 views
set -euo pipefail

DATASET="${1:-re10k}"  # re10k | acid
CKPT="${2:-pretrained/mvsplat-re10k-zpressor-pp-256x256.ckpt}"
GAMMA="${3:-4.0}"

for CTX in 8 16 24 36; do
  if [ "$DATASET" = "re10k" ]; then
    IDX="assets/re10k_evaluation/re10k_ctx_${CTX}v_tgt_8v_n200.json"
  else
    IDX="assets/acid_evaluation/acid_ctx_${CTX}v_tgt_8v_n50.json"
  fi
  python -m src.main +experiment="$DATASET" \
    mode=test \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views="$CTX" \
    dataset.view_sampler.index_path="$IDX" \
    model.encoder.use_cluster=true \
    model.encoder.compressor_type=zpressor_pp \
    model.encoder.zpressor_pp_adaptive=true \
    model.encoder.zpressor_pp_gamma="$GAMMA" \
    model.encoder.zpressor_pp_n_min=4 \
    model.encoder.zpressor_pp_n_max=10 \
    model.encoder.num_layers=8 \
    checkpointing.load="$CKPT" \
    test.compute_scores=true \
    test.save_image=false \
    test.output_path="outputs/test-${DATASET}-mvsplat-zpressor_pp-${CTX}v-g${GAMMA}"
done
