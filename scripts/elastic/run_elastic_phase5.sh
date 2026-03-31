#!/bin/bash
# run_elastic_phase5.sh — Phase 5: Physical Pruning → Compact Model
#
# Phase 2-4 학습 결과의 mask_final.json 을 읽어,
# mask < threshold 인 MLP 차원을 물리적으로 제거한 작은 모델을 만듭니다.
#
# Usage:
#   bash scripts/run_elastic_phase5.sh <trained_dir> [threshold] [date_tag]
#
#   trained_dir : Phase 2-4 학습 결과 디렉토리 (elastic_metrics/mask_final.json 포함)
#   threshold   : mask 제거 임계값 (기본값 0.05)
#   date_tag    : 폴더 suffix
#
# Examples:
#   bash scripts/run_elastic_phase5.sh \
#     /path/to/output/elastic/phase2/1b/medmcqa/output_elastic_medmcqa_1b_l0.01_ht0.0_0326 \
#     0.05 0326
#
#   # threshold 비교
#   for thr in 0.01 0.05 0.1; do
#     bash scripts/run_elastic_phase5.sh <trained_dir> $thr 0326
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

# ── 인자 ──────────────────────────────────────────────────────────────────────
TRAINED_DIR="${1:-}"
if [ -z "${TRAINED_DIR}" ]; then
    echo "ERROR: trained_dir 을 지정하세요."
    echo "Usage: bash run_elastic_phase5.sh <trained_dir> [threshold] [date_tag]"
    exit 1
fi

THRESHOLD="${2:-0.05}"
DATE_TAG="${3:-$(date +%m%d)}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-${PROJECT_DIR}/models/Llama-3.2-1B}"
MIN_KEEP_RATIO="${MIN_KEEP_RATIO:-0.1}"

# 출력 디렉토리: trained_dir 옆에 pruned 폴더
TRAINED_BASENAME="$(basename "${TRAINED_DIR}")"
OUTPUT_DIR="${RESULTS_DIR}/output/elastic/phase5/pruned_thr${THRESHOLD}_${DATE_TAG}_${TRAINED_BASENAME}"

echo "=========================================="
echo "  Phase 5: Physical Pruning"
echo "  trained  : ${TRAINED_DIR}"
echo "  base     : ${BASE_MODEL_PATH}"
echo "  threshold: ${THRESHOLD}"
echo "  min_keep : ${MIN_KEEP_RATIO}"
echo "  output   : ${OUTPUT_DIR}"
echo "=========================================="

mkdir -p "${OUTPUT_DIR}"

"${PYTHON}" "${PROJECT_DIR}/elastic/phase5_prune.py" \
    --trained_dir     "${TRAINED_DIR}" \
    --base_model_path "${BASE_MODEL_PATH}" \
    --output_dir      "${OUTPUT_DIR}" \
    --threshold       "${THRESHOLD}" \
    --min_keep_ratio  "${MIN_KEEP_RATIO}" \
    --device          cpu \
    2>&1 | tee "${OUTPUT_DIR}/phase5.log"

echo ""
echo "Phase 5 완료! Pruned model: ${OUTPUT_DIR}/pruned_model"
echo "Report: ${OUTPUT_DIR}/pruning_report.json"

# 시각화 (pruning report)
echo ""
echo "Phase 5 시각화 생성 중..."
"${PYTHON}" "${PROJECT_DIR}/viz/visualize_elastic.py" \
    --phase5_dir "${OUTPUT_DIR}" \
    --output_dir "${OUTPUT_DIR}/plots" \
    2>&1 | tee -a "${OUTPUT_DIR}/phase5.log" \
    || echo "[warn] 시각화 실패"

# pruned 모델 평가
echo ""
echo "Pruned 모델 평가 중..."
PRUNED_MODEL="${OUTPUT_DIR}/pruned_model"
DATASET="${EVAL_DATASET:-medmcqa}"

if [ "${DATASET}" = "medmcqa" ]; then
    "${PYTHON}" "${PROJECT_DIR}/eval/eval_base.py" \
        --model     "${PRUNED_MODEL}" \
        --tokenizer "${PRUNED_MODEL}" \
        --split     validation \
        2>&1 | tee "${OUTPUT_DIR}/eval_pruned.log" || true
else
    "${PYTHON}" "${PROJECT_DIR}/eval/eval_mc.py" \
        --dataset   "${DATASET}" \
        --model     "${PRUNED_MODEL}" \
        --tokenizer "${PRUNED_MODEL}" \
        2>&1 | tee "${OUTPUT_DIR}/eval_pruned.log" || true
fi

echo ""
echo "전체 Phase 5 완료!"
