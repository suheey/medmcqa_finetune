#!/bin/bash
# run_all_combinations.sh — method × scoring_method × scan_method 전체 조합 순차 실행
#
# Usage:
#   bash scripts/reg_prune/run_all_combinations.sh
#
# 환경변수로 override 가능:
#   DROP_RATIOS="10 20" bash scripts/reg_prune/run_all_combinations.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SWEEP="$SCRIPT_DIR/run_reg_prune_sweep.sh"

# ── 공통 파라미터 ──────────────────────────────────────────────────────────────
export DROP_RATIOS="${DROP_RATIOS:-10}"
export LAMBDA="${LAMBDA:-5e-4}"
export PRUNE_INTERVAL="${PRUNE_INTERVAL:-50}"
export RECOVERY_EPOCHS="${RECOVERY_EPOCHS:-5}"
export DATASET="${DATASET:-piqa}"

TOTAL=32
IDX=0

run() {
    local METHOD="$1"
    local SCORING="$2"
    local SCAN="$3"
    IDX=$((IDX + 1))
    echo ""
    echo "████████████████████████████████████████████████████████████████"
    echo "  [$IDX/$TOTAL] method=$METHOD  scoring=$SCORING  scan=$SCAN"
    echo "  dataset=$DATASET  drop=$DROP_RATIOS%  lambda=$LAMBDA"
    echo "  recovery_epochs=$RECOVERY_EPOCHS  prune_interval=$PRUNE_INTERVAL"
    echo "████████████████████████████████████████████████████████████████"
    SCORING_METHOD="$SCORING" SCAN_METHOD="$SCAN" bash "$SWEEP" "$DATASET" "$METHOD"
}

# ── scoring=act ───────────────────────────────────────────────────────────────
run A act none
run B act none
run A act scan1
run B act scan1
run A act scan2
run B act scan2
run A act scan3
run B act scan3

# ── scoring=layer_norm ────────────────────────────────────────────────────────
run A layer_norm none
run B layer_norm none
run A layer_norm scan1
run B layer_norm scan1
run A layer_norm scan2
run B layer_norm scan2
run A layer_norm scan3
run B layer_norm scan3

# ── scoring=grad_act ──────────────────────────────────────────────────────────
run A grad_act none
run B grad_act none
run A grad_act scan1
run B grad_act scan1
run A grad_act scan2
run B grad_act scan2
run A grad_act scan3
run B grad_act scan3

# ── scoring=grad_act_layer_norm ───────────────────────────────────────────────
run A grad_act_layer_norm none
run B grad_act_layer_norm none
run A grad_act_layer_norm scan1
run B grad_act_layer_norm scan1
run A grad_act_layer_norm scan2
run B grad_act_layer_norm scan2
run A grad_act_layer_norm scan3
run B grad_act_layer_norm scan3

echo ""
echo "================================================================"
echo "  전체 $TOTAL개 실험 완료"
echo "================================================================"
