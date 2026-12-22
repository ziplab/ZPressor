#!/usr/bin/env bash
# Train unified ZPressor++ as drop-in replacement on frozen pretrained CLiFT (DL3DV, A in {2,4,6,8})
set -euo pipefail

PRETRAINED_CLIFT="${1:-pretrained/clift_dl3dv.ckpt}"
python train_zpressor_pp.py \
  experiment_name=clift_dl3dv_zpressor_pp \
  data=dl3dv \
  model=encoder_decoder \
  view_sampler=bounded_v2 \
  model.ckpt_path="$PRETRAINED_CLIFT" \
  +zpressor_pp.budget_cap=6 \
  +zpressor_pp.mode=global \
  +zpressor_pp.train_budgets='[2,4,6,8]' \
  +zpressor_pp.beta_kl=1.0e-5 \
  +zpressor_pp.lr=2.0e-4
