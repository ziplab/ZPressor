#!/usr/bin/env bash
# Evaluate DepthSplat + ZPressor++ across 12/16/24/36 views on DL3DV with automatic spectral-entropy N*
set -euo pipefail

CKPT="${1:-pretrained/depthsplat-dl3dv-zpressor-pp-256x448.ckpt}"
GAP="${2:-50}"   # 50 for CG50 (standard), 100 for CG100 (wide coverage)
GAMMA="${3:-4.0}"

for CTX in 12 16 24 36; do
  python -m src.main +experiment=dl3dv \
    data_loader.train.batch_size=1 \
    dataset.test_chunk_interval=1 \
    mode=test \
    'dataset.roots=["datasets/dl3dv"]' \
    'dataset.image_shape=[256,448]' \
    dataset.near=1. dataset.far=200. \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views="$CTX" \
    dataset.view_sampler.index_path="assets/dl3dv_evaluation/dl3dv_ctx_${CTX}v_tgt_8v_n${GAP}.json" \
    model.encoder.upsample_factor=8 \
    model.encoder.lowest_feature_resolution=8 \
    model.encoder.monodepth_vit_type=vitb \
    model.encoder.gaussian_regressor_channels=32 \
    model.encoder.color_large_unet=true \
    model.encoder.feature_upsampler_channels=128 \
    model.encoder.multiview_trans_nearest_n_views=3 \
    model.encoder.costvolume_nearest_n_views=3 \
    model.encoder.use_cluster=true \
    model.encoder.compressor_type=zpressor_pp \
    model.encoder.zpressor_pp_adaptive=true \
    model.encoder.zpressor_pp_gamma="$GAMMA" \
    model.encoder.zpressor_pp_n_min=4 \
    model.encoder.zpressor_pp_n_max=10 \
    model.encoder.num_zpressor_layers=8 \
    model.encoder.return_depth=true \
    wandb.mode=disabled \
    checkpointing.pretrained_model="$CKPT" \
    test.compute_scores=true \
    test.save_image=false \
    test.save_video=false \
    output_dir="outputs/test-dl3dv-zpressor_pp-${CTX}v-n${GAP}-g${GAMMA}"
done
