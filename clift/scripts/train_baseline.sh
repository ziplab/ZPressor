#!/usr/bin/env bash
# Train official CLiFT baseline on DL3DV (two-stage training)
set -euo pipefail

bash script/train/dl3dv/first_stage.sh
