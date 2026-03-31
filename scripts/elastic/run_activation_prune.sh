#!/bin/bash
# run_activation_prune.sh — Activation-based MLP Width Pruning (Phase 2 대체)
#
# gradient mask 학습 없이, forward pass 측정으로 각 dim 중요도를 직접 계산해서 pruning.
# Adam과의 호환성 문제 없음. 확실하게 동작함.
#
# Usage:
#   bash scripts/run_activation_prune.sh <dataset> <keep_ratio> [model_path] [date_tag]
#
#   dataset    : piqa | lex_glue | medmcqa
#   keep_ratio : 유지할 dim 비율 (0.3=70% 제거, 0.5=50% 제거, 0.7=30% 제거)
#   model_path : 모델 경로 (기본값: pretrained 1B)
#                파인튜닝된 모델 경로를 주면 그 모델 기준으로 pruning
#   date_tag   : 폴더 suffix
#
# Examples:
#   # pretrained 모델 기준, piqa에서 측정, 50% 유지
#   bash scripts/run_activation_prune.sh piqa 0.5
#
#   # 파인튜닝 모델 기준
#   bash scripts/run_activation_prune.sh piqa 0.5 \
#     /path/to/finetuned_model 0327
#
#   # keep_ratio 비교 실험 (30%, 50%, 70%)
#   for kr in 0.3 0.5 0.7; do
#     bash scripts/run_activation_prune.sh piqa $kr
#   done

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results}"

if [ -z "${PYTHON:-}" ]; then
    if   [ -x "/opt/venv/bin/python" ];                then PYTHON="/opt/venv/bin/python"
    elif [ -x "${HOME}/venvs/medtrain/bin/python" ];   then PYTHON="${HOME}/venvs/medtrain/bin/python"
    else                                                    PYTHON="python3"
    fi
fi

DATASET="${1:-piqa}"
KEEP_RATIO="${2:-0.5}"
MODEL_PATH="${3:-${PROJECT_DIR}/models/Llama-3.2-1B}"
DATE_TAG="${4:-$(date +%m%d)}"
N_SAMPLES="${N_SAMPLES:-500}"
EVAL_SAMPLES="${EVAL_SAMPLES:-0}"   # 0 = 전체 eval set

# keep_ratio를 퍼센트로 변환 (0.5 → 50)
KEEP_PCT=$(python3 -c "print(int(float('${KEEP_RATIO}')*100))")

OUTPUT_DIR="${RESULTS_DIR}/output/elastic/act_prune/${DATASET}/act_pruned_${DATASET}_keep${KEEP_PCT}pct_${DATE_TAG}"
LOG_DIR="${RESULTS_DIR}/logs/elastic/act_prune/${DATASET}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

echo "=============================================="
echo "  Activation-based MLP Pruning"
echo "  dataset    : ${DATASET}"
echo "  keep_ratio : ${KEEP_RATIO} (${KEEP_PCT}% kept, $((100-KEEP_PCT))% pruned)"
echo "  model      : ${MODEL_PATH}"
echo "  n_samples  : ${N_SAMPLES}"
echo "  output     : ${OUTPUT_DIR}"
echo "=============================================="

export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DISABLED=true

"${PYTHON}" "${PROJECT_DIR}/elastic/activation_prune.py" \
    --model_path   "${MODEL_PATH}" \
    --dataset      "${DATASET}" \
    --keep_ratio   "${KEEP_RATIO}" \
    --n_samples    "${N_SAMPLES}" \
    --output_dir   "${OUTPUT_DIR}" \
    --eval_samples "${EVAL_SAMPLES}" \
    2>&1 | tee "${LOG_DIR}/act_prune_${DATASET}_keep${KEEP_PCT}pct_${DATE_TAG}.log"

echo ""
echo "Done! Results: ${OUTPUT_DIR}"
echo "  pruned_model/       : HF 호환 모델"
echo "  pruning_report.json : 압축률 상세"
echo "  eval_result.json    : accuracy"

# 시각화
echo ""
echo "Generating plots..."
"${PYTHON}" "${PROJECT_DIR}/viz/visualize_elastic.py" \
    --phase1_dir  "${OUTPUT_DIR}" \
    --output_dir  "${OUTPUT_DIR}/plots" \
    2>/dev/null || true

echo ""
echo "All done: ${OUTPUT_DIR}"
