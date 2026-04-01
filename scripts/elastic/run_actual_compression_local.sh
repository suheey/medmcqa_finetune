#!/bin/bash
# run_actual_compression_local.sh
# 로컬(GPU 직접) 실행용: 실제 뉴런 drop 60/70/80/90% 달성 실험
#
# Usage:
#   bash scripts/elastic/run_actual_compression_local.sh
#
# 환경변수로 커스터마이즈:
#   MODEL_SIZE=1b  DATASETS=piqa,medmcqa,lex_glue  ACTUAL_DROPS=60,70,80,90
#   METHODS=gaussian_3q,step_late  DATE_TAG=0401  RECOVER_EPOCHS=3

set -euo pipefail
umask 000

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RESULTS_DIR="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results"

if [ -x "/opt/venv/bin/python" ]; then
    export PYTHON="/opt/venv/bin/python"
else
    export PYTHON="python3"
fi

export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DISABLED=true

# ── 파라미터 ─────────────────────────────────────────────────────────────────
DATE_TAG="${DATE_TAG:-$(date +%m%d)}"
MODEL_SIZE="${MODEL_SIZE:-1b}"
DATASETS="${DATASETS:-piqa,medmcqa,lex_glue}"
ACTUAL_DROPS="${ACTUAL_DROPS:-60,70,80,90}"
METHODS="${METHODS:-gaussian_3q,gaussian_mid,gaussian_end,step_late}"
RECOVER_EPOCHS="${RECOVER_EPOCHS:-3}"
N_SAMPLES="${N_SAMPLES:-500}"

case "${MODEL_SIZE}" in
    8b) BATCH_SIZE="${BATCH_SIZE:-2}"; ACCUM_STEPS="${ACCUM_STEPS:-8}" ;;
    3b) BATCH_SIZE="${BATCH_SIZE:-4}"; ACCUM_STEPS="${ACCUM_STEPS:-4}" ;;
    *)  BATCH_SIZE="${BATCH_SIZE:-8}"; ACCUM_STEPS="${ACCUM_STEPS:-2}" ;;
esac

declare -A FT_MODEL
FT_MODEL["1b:piqa"]="${RESULTS_DIR}/output/full/1b/piqa/output_full_piqa_1b_0314"
FT_MODEL["1b:medmcqa"]="${RESULTS_DIR}/output/full/1b/medmcqa/output_full_medmcqa_1b_0315"
FT_MODEL["1b:lex_glue"]="${RESULTS_DIR}/output/full/1b/lex_glue/output_full_lex_glue_1b"
FT_MODEL["3b:piqa"]="${RESULTS_DIR}/output/full/3b/piqa/output_full_piqa_3b_0318"
FT_MODEL["3b:medmcqa"]="${RESULTS_DIR}/output/full/3b/medmcqa/output_full_medmcqa_3b_0318"
FT_MODEL["3b:lex_glue"]="${RESULTS_DIR}/output/full/3b/lex_glue/output_full_lex_glue_3b_0318"

declare -A PRETRAINED
PRETRAINED["1b"]="${PROJECT_ROOT}/models/Llama-3.2-1B"
PRETRAINED["3b"]="${PROJECT_ROOT}/models/Llama-3.2-3B"
PRETRAINED["8b"]="${PROJECT_ROOT}/models/Llama-3.1-8B"

IFS=',' read -ra DATASET_LIST     <<< "${DATASETS}"
IFS=',' read -ra ACTUAL_DROP_LIST <<< "${ACTUAL_DROPS}"
IFS=',' read -ra METHOD_LIST      <<< "${METHODS}"

TOTAL=$(( ${#METHOD_LIST[@]} * ${#DATASET_LIST[@]} * ${#ACTUAL_DROP_LIST[@]} ))

echo "=================================================="
echo "  Actual Compression Experiment (local)"
echo "  methods      : ${METHODS}"
echo "  model_size   : ${MODEL_SIZE}"
echo "  datasets     : ${DATASETS}"
echo "  actual_drops : ${ACTUAL_DROPS}%"
echo "  total runs   : ${TOTAL}"
echo "=================================================="

for DATASET in "${DATASET_LIST[@]}"; do
    FT_KEY="${MODEL_SIZE}:${DATASET}"
    if [ -n "${FT_MODEL[$FT_KEY]+x}" ] && [ -e "${FT_MODEL[$FT_KEY]}" ]; then
        BASE_MODEL="${FT_MODEL[$FT_KEY]}"
    else
        BASE_MODEL="${PRETRAINED[$MODEL_SIZE]}"
    fi
    [ -e "${BASE_MODEL}" ] || { echo "  [SKIP] Model not found: ${BASE_MODEL}"; continue; }

    for METHOD in "${METHOD_LIST[@]}"; do
        for ACTUAL_DROP in "${ACTUAL_DROP_LIST[@]}"; do
            RECOVER_DIR="${RESULTS_DIR}/output/elastic/method/${METHOD}/${DATASET}/actual${ACTUAL_DROP}pct_${DATE_TAG}/recover_ep${RECOVER_EPOCHS}"
            EVAL_LOG="${RECOVER_DIR}/eval_final.log"

            if [ -f "${EVAL_LOG}" ] && grep -q "Accuracy" "${EVAL_LOG}" 2>/dev/null; then
                echo "  [SKIP] ${DATASET}/${METHOD}/actual${ACTUAL_DROP}%"
                continue
            fi

            echo ""
            echo "  ── [${DATASET}] [${METHOD}] actual ${ACTUAL_DROP}% ──"

            PROJECT_DIR="${PROJECT_ROOT}" \
            ADAPTIVE_METHOD="${METHOD}" \
            RESULTS_DIR="${RESULTS_DIR}" \
            BATCH_SIZE="${BATCH_SIZE}" \
            ACCUM_STEPS="${ACCUM_STEPS}" \
            N_SAMPLES="${N_SAMPLES}" \
            TARGET_ACTUAL_COMPRESSION="${ACTUAL_DROP}" \
            bash "${SCRIPT_DIR}/run_adaptive_prune_recover.sh" \
                "${DATASET}" \
                "${ACTUAL_DROP}" \
                "${RECOVER_EPOCHS}" \
                "${DATE_TAG}" \
                "${BASE_MODEL}"
        done
    done
done

echo ""
echo "=================================================="
echo "  Done  |  ${METHODS}  |  actual: ${ACTUAL_DROPS}%"
echo "=================================================="
