#!/bin/bash
# run_trimllm_3b_drop25_local.sh — TrimLLM 3b: 25 layer drop (로컬 실행)
# 3b 기준 25/28 = ~89% layer drop
#
# Usage:
#   bash scripts/trimllm/run_trimllm_3b_drop25_local.sh [dataset] [date_tag]
#
#   dataset : piqa | medmcqa | lex_glue  (기본: 셋 다 순차 실행)

set -euo pipefail
umask 000

PROJECT_ROOT="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune"
SCRIPT_DIR="${PROJECT_ROOT}/scripts/trimllm"

export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

MODEL_SIZE="3b"
NUM_DROPS=25
RECOVERY_EPOCHS="${RECOVERY_EPOCHS:-5}"
DROP_METHOD="${DROP_METHOD:-zerofreeze}"
DATE_TAG="${2:-$(date +%m%d)}"
DATASETS="${1:-piqa,medmcqa,lex_glue}"

IFS=',' read -ra DATASET_LIST <<< "${DATASETS}"

echo "=================================================="
echo "  TrimLLM 3b — 25 layer drop (local)"
echo "  datasets        : ${DATASETS}"
echo "  num_drops       : ${NUM_DROPS}  (~89% of 28 layers)"
echo "  recovery_epochs : ${RECOVERY_EPOCHS}"
echo "  drop_method     : ${DROP_METHOD}"
echo "  date_tag        : ${DATE_TAG}"
echo "=================================================="

FAILED=()

for DATASET in "${DATASET_LIST[@]}"; do
    OUTPUT_DIR="${PROJECT_ROOT}/output/layerdrop_trimllm/${MODEL_SIZE}/${DATASET}/output_trimllm_${DATASET}_${MODEL_SIZE}_${DROP_METHOD}_drop${NUM_DROPS}_rec${RECOVERY_EPOCHS}_${DATE_TAG}"
    LOG_DIR="${PROJECT_ROOT}/logs/layerdrop_trimllm/${MODEL_SIZE}/${DATASET}/logs_trimllm_${DATASET}_${MODEL_SIZE}_${DROP_METHOD}_drop${NUM_DROPS}_rec${RECOVERY_EPOCHS}_${DATE_TAG}"
    TRAIN_LOG="${LOG_DIR}/train.log"

    if [ -f "${TRAIN_LOG}" ] && grep -q "학습 완료" "${TRAIN_LOG}" 2>/dev/null; then
        echo "  [SKIP] ${DATASET} / drop${NUM_DROPS} already done"
        continue
    fi

    echo ""
    echo "  ── [${DATASET}] num_drops=${NUM_DROPS} ──"

    if MASTER_PORT="${MASTER_PORT:-29501}" \
       bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" \
           "${DATASET}" \
           "${MODEL_SIZE}" \
           "${NUM_DROPS}" \
           "${RECOVERY_EPOCHS}" \
           "${DATE_TAG}" \
           "${DROP_METHOD}"; then
        echo "  [DONE] ${DATASET} / drop${NUM_DROPS}"
    else
        echo "  [FAILED] ${DATASET} / drop${NUM_DROPS}"
        FAILED+=("${DATASET}/drop${NUM_DROPS}")
    fi
done

echo ""
echo "=================================================="
echo "  Done  |  model: ${MODEL_SIZE}  |  drops: ${NUM_DROPS}  |  datasets: ${DATASETS}"
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "  FAILED (${#FAILED[@]}):"
    for f in "${FAILED[@]}"; do echo "    - ${f}"; done
else
    echo "  모든 실험 성공"
fi
echo "=================================================="
