#!/bin/bash
# run_trimllm_3b_fill_missing.sh — 3B TrimLLM 누락 실험 보충
#
# show_trimllm_results.py 테이블 기준 빈 칸 채우기 (3b, rec5)
#
# PIQA    : drop10
# MEDMCQA : drop2, drop3, drop5, drop8, drop10, drop20, drop25
# LEX_GLUE: drop8, drop25
#
# Usage:
#   # 전체 (piqa + medmcqa + lex_glue 순서로)
#   bash scripts/trimllm/run_trimllm_3b_fill_missing.sh
#
#   # 특정 데이터셋만
#   DATASETS="medmcqa" bash scripts/trimllm/run_trimllm_3b_fill_missing.sh
#   DATASETS="piqa lex_glue" bash scripts/trimllm/run_trimllm_3b_fill_missing.sh
#
#   # date_tag / recovery 변경
#   DATE_TAG=0404 RECOVERY_EPOCHS=5 bash scripts/trimllm/run_trimllm_3b_fill_missing.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RESULTS_DIR="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results"
RUN_SCRIPT="${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh"

MODEL_SIZE="3b"
DROP_METHOD="zerofreeze"
RECOVERY_EPOCHS="${RECOVERY_EPOCHS:-5}"
DATE_TAG="${DATE_TAG:-$(date +%m%d)}"
DATASETS="${DATASETS:-piqa medmcqa lex_glue}"

# ── 데이터셋별 누락 drop 수 목록 ───────────────────────────────────────────────
# format: "drop1 drop2 ..." (num_drops 값, not %)
declare -A MISSING_DROPS
MISSING_DROPS["piqa"]="10"
MISSING_DROPS["medmcqa"]="2 3 5 8 10 20 25"
MISSING_DROPS["lex_glue"]="8 25"

# ── Python 선택 ────────────────────────────────────────────────────────────────
if   [ -x "/opt/venv/bin/python" ];              then PYTHON="/opt/venv/bin/python"
elif [ -x "${HOME}/venvs/medtrain/bin/python" ]; then PYTHON="${HOME}/venvs/medtrain/bin/python"
else                                                  PYTHON="python3"
fi

export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_DISABLED=true

# ── 체크포인트 유무로 완료 여부 판단 ─────────────────────────────────────────────
is_done() {
    local dataset="$1" num_drops="$2"
    # results 디렉토리 내 임의 date_tag의 폴더가 있고 checkpoint가 있으면 skip
    local pattern="${RESULTS_DIR}/output/layerdrop_trimllm/${MODEL_SIZE}/${dataset}/output_trimllm_${dataset}_${MODEL_SIZE}_${DROP_METHOD}_drop${num_drops}_rec*"
    for d in $pattern; do
        [ -d "$d" ] || continue
        if ls "$d"/checkpoint-* &>/dev/null 2>&1; then
            echo "$d"
            return 0
        fi
    done
    return 1
}

echo "=========================================="
echo "  3B TrimLLM — 누락 실험 보충"
echo "  model     : ${MODEL_SIZE} (28 layers)"
echo "  rec_epochs: ${RECOVERY_EPOCHS}"
echo "  date_tag  : ${DATE_TAG}"
echo "  datasets  : ${DATASETS}"
echo "=========================================="

TOTAL_SKIP=0
TOTAL_DONE=0
TOTAL_FAIL=0

for DATASET in ${DATASETS}; do
    drops="${MISSING_DROPS[${DATASET}]:-}"
    if [ -z "$drops" ]; then
        echo ""
        echo "[${DATASET}] 누락 목록 없음 — 스킵"
        continue
    fi

    echo ""
    echo "=========================================="
    echo "  Dataset: ${DATASET}"
    echo "  Missing drops: ${drops}"
    echo "=========================================="

    for NUM_DROPS in ${drops}; do
        echo ""
        echo "  -- drop${NUM_DROPS} (${DATASET}) --"

        # 이미 완료된 경우 스킵
        if existing=$(is_done "${DATASET}" "${NUM_DROPS}"); then
            echo "  [SKIP] 이미 완료: $(basename "${existing}")"
            TOTAL_SKIP=$(( TOTAL_SKIP + 1 ))
            continue
        fi

        echo "  [RUN] 학습 시작..."
        if MASTER_PORT="${MASTER_PORT:-29501}" bash "${RUN_SCRIPT}" \
            "${DATASET}" \
            "${MODEL_SIZE}" \
            "${NUM_DROPS}" \
            "${RECOVERY_EPOCHS}" \
            "${DATE_TAG}" \
            "${DROP_METHOD}"; then
            echo "  [DONE] drop${NUM_DROPS} 완료"
            TOTAL_DONE=$(( TOTAL_DONE + 1 ))
        else
            echo "  [FAIL] drop${NUM_DROPS} 실패"
            TOTAL_FAIL=$(( TOTAL_FAIL + 1 ))
        fi
    done
done

echo ""
echo "=========================================="
echo "  완료 요약"
echo "  실행 완료 : ${TOTAL_DONE}"
echo "  스킵      : ${TOTAL_SKIP}"
echo "  실패      : ${TOTAL_FAIL}"
echo "=========================================="
