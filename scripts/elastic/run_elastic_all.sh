#!/bin/bash
# run_elastic_all.sh — Phase 1 → Phase 2 → Phase 5 순차 실행
#
# 처음부터 끝까지 한 번에 돌릴 때 사용합니다.
# 각 Phase 가 성공해야 다음으로 넘어갑니다 (&&).
#
# Usage:
#   bash scripts/run_elastic_all.sh [dataset] [lambda] [hard_threshold] [date_tag]
#
# Examples:
#   bash scripts/run_elastic_all.sh medmcqa 0.01 0.0 0326
#   bash scripts/run_elastic_all.sh piqa    0.01 0.05 0326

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

DATASET="${1:-medmcqa}"
LAMBDA="${2:-0.01}"
HARD_THRESHOLD="${3:-0.0}"
DATE_TAG="${4:-$(date +%m%d)}"
PRUNE_THRESHOLD="${PRUNE_THRESHOLD:-0.05}"
MODEL_PATH="${PROJECT_DIR}/models/Llama-3.2-1B"

echo "=========================================="
echo "  Elastic Block-Pruning — 전체 실행"
echo "  dataset  : ${DATASET}"
echo "  lambda   : ${LAMBDA}"
echo "  hard_thr : ${HARD_THRESHOLD}"
echo "  date_tag : ${DATE_TAG}"
echo "=========================================="

# ── Phase 1: 분석 ─────────────────────────────────────────────────────────────
echo ""
echo "▶ Phase 1: 활성화 분석 시작..."
bash "${SCRIPT_DIR}/run_elastic_phase1.sh" \
    "${MODEL_PATH}" "${DATASET}" "${DATE_TAG}"

PHASE1_DIR="${RESULTS_DIR}/output/elastic/phase1/${DATASET}_${DATE_TAG}"
echo "Phase 1 완료: ${PHASE1_DIR}"

# ── Phase 2/3: Soft (+ Hard) Masking 학습 ─────────────────────────────────────
echo ""
echo "▶ Phase 2/3: Masking 학습 시작..."
bash "${SCRIPT_DIR}/run_elastic_phase23.sh" \
    "${DATASET}" "${LAMBDA}" "${HARD_THRESHOLD}" "${DATE_TAG}"

# Phase 2/3 출력 디렉토리 재구성
if (( $(echo "${HARD_THRESHOLD} > 0" | bc -l) )); then
    PHASE_TAG="phase3"
else
    PHASE_TAG="phase2"
fi
PHASE24_DIR="${RESULTS_DIR}/output/elastic/${PHASE_TAG}/1b/${DATASET}/output_elastic_${DATASET}_1b_l${LAMBDA}_ht${HARD_THRESHOLD}_${DATE_TAG}"
echo "Phase 2/3 완료: ${PHASE24_DIR}"

# ── Phase 5: Physical Pruning ─────────────────────────────────────────────────
echo ""
echo "▶ Phase 5: Physical Pruning 시작..."
PRUNE_THRESHOLD="${PRUNE_THRESHOLD}" \
BASE_MODEL_PATH="${MODEL_PATH}" \
EVAL_DATASET="${DATASET}" \
bash "${SCRIPT_DIR}/run_elastic_phase5.sh" \
    "${PHASE24_DIR}" "${PRUNE_THRESHOLD}" "${DATE_TAG}"

# ── 최종 통합 시각화 ──────────────────────────────────────────────────────────
echo ""
echo "▶ 최종 통합 시각화..."
PHASE5_DIR="${RESULTS_DIR}/output/elastic/phase5/pruned_thr${PRUNE_THRESHOLD}_${DATE_TAG}_$(basename "${PHASE24_DIR}")"

"${PYTHON}" "${PROJECT_DIR}/viz/visualize_elastic.py" \
    --phase1_dir   "${PHASE1_DIR}" \
    --phase24_dir  "${PHASE24_DIR}" \
    --phase5_dir   "${PHASE5_DIR}" \
    --output_dir   "${RESULTS_DIR}/output/elastic/viz_all_${DATASET}_l${LAMBDA}_${DATE_TAG}" \
    2>&1 || echo "[warn] 최종 시각화 실패"

echo ""
echo "=========================================="
echo "  전체 Elastic Block-Pruning 완료!"
echo "  Phase 1 : ${PHASE1_DIR}"
echo "  Phase 2/3: ${PHASE24_DIR}"
echo "  Phase 5  : ${PHASE5_DIR}"
echo "=========================================="
