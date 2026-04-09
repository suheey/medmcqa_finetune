#!/bin/bash
# run_top10_local.sh — 로컬 서버에서 drop rates 40, 80, 90 실행
#
# Usage:
#   bash scripts/reg_prune/run_top10_local.sh

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "${PROJECT_ROOT}"

# ── drop rates: 40, 80, 90 ────────────────────────────────────────────────────
export DROP_RATIOS="40 80 90"
export DATASET="${DATASET:-piqa}"
export LEARNING_RATE="${LEARNING_RATE:-2e-5}"

bash scripts/reg_prune/run_top10_drop_sweep.sh
