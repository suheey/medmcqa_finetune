#!/bin/bash
# run_elastic_phase1.sh — Phase 1: MLP/Attention 활성화 분석
#
# 학습 없이 기존 체크포인트(또는 base 모델)로 어떤 차원/헤드가
# 도메인 데이터에서 쓸모없는지 분석합니다.
#
# Usage:
#   bash scripts/run_elastic_phase1.sh <model_path> <dataset> [date_tag]
#
# Examples:
#   # base 모델 분석
#   bash scripts/run_elastic_phase1.sh models/Llama-3.2-1B medmcqa
#
#   # full FT 체크포인트 분석
#   bash scripts/run_elastic_phase1.sh \
#     /path/to/output/full/1b/medmcqa/checkpoint-1000 medmcqa 0326
#
#   # 여러 데이터셋 비교 분석
#   for ds in piqa lex_glue medmcqa; do
#     bash scripts/run_elastic_phase1.sh models/Llama-3.2-1B $ds 0326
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
MODEL_PATH="${1:-${PROJECT_DIR}/models/Llama-3.2-1B}"
DATASET="${2:-medmcqa}"
DATE_TAG="${3:-$(date +%m%d)}"
N_SAMPLES="${N_SAMPLES:-500}"
BATCH_SIZE="${BATCH_SIZE:-4}"

OUTPUT_DIR="${RESULTS_DIR}/output/elastic/phase1/${DATASET}_${DATE_TAG}"

echo "=========================================="
echo "  Phase 1: MLP/Attention 활성화 분석"
echo "  model   : ${MODEL_PATH}"
echo "  dataset : ${DATASET}"
echo "  samples : ${N_SAMPLES}"
echo "  output  : ${OUTPUT_DIR}"
echo "=========================================="

export HF_HOME="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "${OUTPUT_DIR}"

"${PYTHON}" "${PROJECT_DIR}/elastic/phase1_analyze.py" \
    --model_path  "${MODEL_PATH}" \
    --dataset     "${DATASET}" \
    --output_dir  "${OUTPUT_DIR}" \
    --n_samples   "${N_SAMPLES}" \
    --batch_size  "${BATCH_SIZE}" \
    2>&1 | tee "${OUTPUT_DIR}/phase1.log"

# 바로 시각화
echo ""
echo "Phase 1 시각화 생성 중..."
"${PYTHON}" "${PROJECT_DIR}/viz/visualize_elastic.py" \
    --phase1_dir "${OUTPUT_DIR}" \
    --output_dir "${OUTPUT_DIR}/plots" \
    2>&1 | tee -a "${OUTPUT_DIR}/phase1.log" \
    || echo "[warn] 시각화 실패 (matplotlib 없을 수 있음)"

echo ""
echo "Phase 1 완료! 결과: ${OUTPUT_DIR}"
echo "다음: bash scripts/run_elastic_phase23.sh ${DATASET} [lambda] [date_tag]"
