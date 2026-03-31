#!/usr/bin/env bash
# reeval_adaptive_prune_recover.sh
# adaptive_prune_recover 실험들 eval만 재실행 (eval_mc.py에 _load_adaptive_model 추가됨)

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
RESULTS_DIR="${PROJECT_DIR}/../medmcqa-finetune-results/output/elastic/adaptive_prune_recover"
PYTHON="${PYTHON:-python}"

echo "[reeval_adaptive_prune_recover] PROJECT_DIR=${PROJECT_DIR}"
echo "[reeval_adaptive_prune_recover] RESULTS_DIR=${RESULTS_DIR}"

for DATASET_DIR in "${RESULTS_DIR}"/*/; do
    DATASET=$(basename "${DATASET_DIR}")
    for RECOVER_DIR in "${DATASET_DIR}"*/; do
        [ -f "${RECOVER_DIR}/model.safetensors" ] || continue

        DROP_DIR=$(basename "${RECOVER_DIR}")
        EVAL_LOG="${RECOVER_DIR}/eval_final.log"

        echo ""
        echo "── [${DATASET}] ${DROP_DIR} ──"

        "${PYTHON}" "${PROJECT_DIR}/eval/eval_mc.py" \
            --dataset "${DATASET}" \
            --model   "${RECOVER_DIR}" \
            2>&1 | tee "${EVAL_LOG}"

        ACC=$(grep "Accuracy" "${EVAL_LOG}" | tail -1 | awk '{print $NF}' || echo "N/A")
        echo "  => Accuracy: ${ACC}"
    done
done

echo ""
echo "Done."
