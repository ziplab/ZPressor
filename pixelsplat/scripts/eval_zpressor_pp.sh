#!/usr/bin/env bash
# Evaluate pixelSplat + ZPressor++ on RE10K or zero-shot ACID across 8/16/24/36 views
set -euo pipefail

DATASET="${1:-re10k}"  # re10k | acid
CKPT="${2:-pretrained/pixelsplat-re10k-zpressor-pp-256x256.ckpt}"
GAMMA="${3:-4.0}"

for CTX in 8 16 24 36; do
  if [ "$DATASET" = "re10k" ]; then
    EXP="re10k_12_4_view"
    IDX="assets/re10k_evaluation/re10k_ctx_${CTX}v_tgt_8v_n200.json"
  else
    EXP="acid_12_4_view"
    IDX="assets/acid_evaluation/acid_ctx_${CTX}v_tgt_8v_n50.json"
  fi
  python -m src.main +experiment="$EXP" \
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
    model.encoder.num_zpressor_pp_layers=8 \
    checkpointing.pretrained_model="$CKPT" \
    test.compute_scores=true \
    test.save_image=false \
    test.output_path="outputs/test-${DATASET}-pixelsplat-zpressor_pp-${CTX}v-g${GAMMA}"
done
