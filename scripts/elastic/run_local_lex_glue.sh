#!/bin/bash
# lex_glue adaptive methods 로컬 직접 실행 (SLURM 없이)
# 사용법:
#   bash scripts/elastic/run_local_lex_glue.sh                           # 6종 전체
#   bash scripts/elastic/run_local_lex_glue.sh median top10              # method 지정
#   bash scripts/elastic/run_local_lex_glue.sh median_rev top10_rev alive_rev

set -euo pipefail
umask 000

PROJECT_DIR="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune"
RESULTS_DIR="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results"
RUNNER="${PROJECT_DIR}/scripts/elastic/run_adaptive_prune_recover.sh"

export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

DATASET="lex_glue"
DATE_TAG="0331"
RECOVER_EPOCHS="3"
N_SAMPLES="500"
BATCH_SIZE="8"
ACCUM_STEPS="2"
BASE_MODEL="${RESULTS_DIR}/output/full/1b/lex_glue/output_full_lex_glue_1b"
DROP_LIST=(5 10 15 20 30 50 90)

# method 결정: 인자 없으면 alive_rev, "all"이면 3종, 그 외엔 인자 전체를 method로
if [ $# -eq 0 ] || [ "${1}" = "all" ]; then
    METHODS=("median" "top10" "alive" "median_rev" "top10_rev" "alive_rev")
else
    METHODS=("$@")
fi

cd "${PROJECT_DIR}"

echo "=================================================="
echo "  Local medmcqa reverse sweep"
echo "  methods : ${METHODS[*]}"
echo "  drops   : ${DROP_LIST[*]}"
echo "  base    : ${BASE_MODEL}"
echo "=================================================="

for METHOD in "${METHODS[@]}"; do
    echo ""
    echo "╔══════════════════════════════════════════════════╗"
    echo "  Method: ${METHOD}"
    echo "╚══════════════════════════════════════════════════╝"

    for DROP_PCT in "${DROP_LIST[@]}"; do
        RECOVER_DIR="${RESULTS_DIR}/output/elastic/method/${METHOD}/${DATASET}/drop${DROP_PCT}pct_${DATE_TAG}/recover_ep${RECOVER_EPOCHS}"
        EVAL_LOG="${RECOVER_DIR}/eval_final.log"

        if [ -f "${EVAL_LOG}" ] && grep -q "Accuracy" "${EVAL_LOG}" 2>/dev/null; then
            echo "  [SKIP] ${METHOD} drop${DROP_PCT}% already done"
            continue
        fi

        echo ""
        echo "  ── [${DATASET}] [${METHOD}] drop ${DROP_PCT}% ──"

        ADAPTIVE_METHOD="${METHOD}" \
        PROJECT_DIR="${PROJECT_DIR}" \
        RESULTS_DIR="${RESULTS_DIR}" \
        BATCH_SIZE="${BATCH_SIZE}" \
        ACCUM_STEPS="${ACCUM_STEPS}" \
        N_SAMPLES="${N_SAMPLES}" \
        bash "${RUNNER}" \
            "${DATASET}" \
            "${DROP_PCT}" \
            "${RECOVER_EPOCHS}" \
            "${DATE_TAG}" \
            "${BASE_MODEL}"
    done
done

echo ""
echo "=================================================="
echo "  Done  |  ${METHODS[*]}  |  ${DATASET}"
echo "=================================================="
