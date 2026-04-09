#!/bin/bash
# run_top10_drop_sweep.sh — top10 config × DROP_RATIOS 순차 실행
#
# Usage (직접 실행):
#   DROP_RATIOS="40 80 90" bash scripts/reg_prune/run_top10_drop_sweep.sh
#
# 환경변수:
#   DROP_RATIOS   : 실행할 drop rate 목록 (기본: "5 20 30 40 50 60 70 80 90")
#   DATASET       : 데이터셋 (기본: piqa)
#   LEARNING_RATE : (기본: 2e-5)
#   DATE_TAG      : (기본: 오늘 날짜)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SWEEP="${SCRIPT_DIR}/run_reg_prune_sweep.sh"

export DATASET="${DATASET:-piqa}"
export LEARNING_RATE="${LEARNING_RATE:-2e-5}"
export RECOVERY_EPOCHS="${RECOVERY_EPOCHS:-5}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
export PRUNE_START_EPOCH="${PRUNE_START_EPOCH:-4}"
export PRUNE_INTERVAL="${PRUNE_INTERVAL:-100}"
export DROP_RATIOS="${DROP_RATIOS:-5 20 30 40 50 60 70 80 90}"
export DATE_TAG="${DATE_TAG:-$(date +%m%d)}"

# ── Top 10 configs (rec_best 기준) ─────────────────────────────────────────────
# "METHOD LAM SCORING SCAN"
CONFIGS=(
  "A 5e-1 act        scan2"
  "B 5e-2 layer_norm none"
  "A 5e-1 layer_norm none"
  "A 5e-3 layer_norm none"
  "B 5e-3 layer_norm scan2"
  "B 5e-4 layer_norm none"
  "B 5e-1 layer_norm none"
  "A 5e-4 layer_norm none"
  "B 5e-1 layer_norm scan1"
  "B 5e-1 layer_norm scan2"
)

TOTAL=${#CONFIGS[@]}
IDX=0

echo "========================================================================"
echo "  Top-10 Drop Sweep"
echo "  dataset       : ${DATASET}"
echo "  drop_ratios   : ${DROP_RATIOS}"
echo "  learning_rate : ${LEARNING_RATE}"
echo "  recovery_ep   : ${RECOVERY_EPOCHS}"
echo "  date_tag      : ${DATE_TAG}"
echo "  total configs : ${TOTAL}"
echo "========================================================================"

for cfg in "${CONFIGS[@]}"; do
    IDX=$((IDX + 1))
    read -r METHOD LAM SCORING SCAN <<< "$cfg"

    echo ""
    echo "████████████████████████████████████████████████████████████████"
    echo "  [${IDX}/${TOTAL}]  method=${METHOD}  lam=${LAM}"
    echo "  scoring=${SCORING}  scan=${SCAN}"
    echo "  drops=${DROP_RATIOS}"
    echo "████████████████████████████████████████████████████████████████"

    LAMBDA="${LAM}" \
    SCORING_METHOD="${SCORING}" \
    SCAN_METHOD="${SCAN}" \
        bash "${SWEEP}" "${DATASET}" "${METHOD}"
done

echo ""
echo "========================================================================"
echo "  완료: ${TOTAL}개 config × [${DROP_RATIOS}]"
echo "========================================================================"
