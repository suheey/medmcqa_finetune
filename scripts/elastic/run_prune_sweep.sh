#!/bin/bash
# run_prune_sweep.sh — Uniform Activation Pruning Sweep
#
# 1B / 3B / 8B 모델에 대해 drop 10~90% (10% 단위) 순차 실행.
# Recovery: ep3 uniform (--no-recovery 플래그로 끌 수 있음)
#
# Usage:
#   bash scripts/run_prune_sweep.sh [date_tag] [model_sizes] [drop_steps] [datasets]
#
#   date_tag    : 결과 폴더 suffix (기본값: mmdd)
#   model_sizes : 쉼표 구분 (기본값: 1b,3b,8b)
#   drop_steps  : 쉼표 구분 (기본값: 10,20,30,40,50,60,70,80,90)
#   datasets    : 쉼표 구분 (기본값: piqa,medmcqa,lex_glue)
#
# 환경변수:
#   RECOVER_EPOCHS   : 3 (기본값)
#   NO_RECOVERY      : 1 이면 recovery skip, prune-only
#   N_SAMPLES        : MAV 측정 샘플 수 (기본값: 500)
#
# 예시:
#   # 전체 실행 (3 datasets × 3 models × 9 drop = 81 runs)
#   bash scripts/run_prune_sweep.sh 0328
#
#   # 1b만, piqa+medmcqa만, drop 10~50%
#   bash scripts/run_prune_sweep.sh 0328 1b 10,20,30,40,50 piqa,medmcqa
#
#   # recovery 없이 prune-only
#   NO_RECOVERY=1 bash scripts/run_prune_sweep.sh 0328 3b

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results}"

DATE_TAG="${1:-$(date +%m%d)}"
MODEL_SIZES="${2:-1b,3b,8b}"
DROP_STEPS="${3:-10,20,30,40,50,60,70,80,90}"
DATASETS="${4:-${DATASETS:-piqa,medmcqa,lex_glue}}"

RECOVER_EPOCHS="${RECOVER_EPOCHS:-3}"
NO_RECOVERY="${NO_RECOVERY:-0}"
N_SAMPLES="${N_SAMPLES:-500}"

# ── 모델 경로 정의 ─────────────────────────────────────────────────────────────
# 데이터셋별 FT 모델. 없으면 pretrained fallback.
declare -A FT_MODEL
FT_MODEL["1b:piqa"]="${RESULTS_DIR}/output/full/1b/piqa/output_full_piqa_1b_0314"
FT_MODEL["1b:medmcqa"]="${RESULTS_DIR}/output/full/1b/medmcqa/output_full_medmcqa_1b_0315"
FT_MODEL["1b:lex_glue"]="${RESULTS_DIR}/output/full/1b/lex_glue/output_full_lex_glue_1b"
FT_MODEL["1b:pubmedqa"]="${RESULTS_DIR}/output/full/1b/pubmedqa/output_full_pubmedqa_1b_0329"
FT_MODEL["3b:piqa"]="${RESULTS_DIR}/output/full/3b/piqa/output_full_piqa_3b_0318"
FT_MODEL["3b:medmcqa"]="${RESULTS_DIR}/output/full/3b/medmcqa/output_full_medmcqa_3b_0318"
FT_MODEL["3b:lex_glue"]="${RESULTS_DIR}/output/full/3b/lex_glue/output_full_lex_glue_3b_0318"
FT_MODEL["3b:pubmedqa"]="${RESULTS_DIR}/output/full/3b/pubmedqa/output_full_pubmedqa_3b_0329"
FT_MODEL["8b:piqa"]="${RESULTS_DIR}/output/full/8b/piqa/output_full_piqa_8b_0326"
FT_MODEL["8b:medmcqa"]="${RESULTS_DIR}/output/full/8b/medmcqa/output_full_medmcqa_8b_0324"
FT_MODEL["8b:lex_glue"]="${RESULTS_DIR}/output/full/8b/lex_glue/output_full_lex_glue_8b_0324"
FT_MODEL["8b:pubmedqa"]="${RESULTS_DIR}/output/full/8b/pubmedqa/output_full_pubmedqa_8b_0329"

declare -A PRETRAINED
PRETRAINED["1b"]="${PROJECT_DIR}/models/Llama-3.2-1B"
PRETRAINED["3b"]="${PROJECT_DIR}/models/Llama-3.2-3B"
PRETRAINED["8b"]="${PROJECT_DIR}/models/Llama-3.1-8B"

# ── 요약 출력 ─────────────────────────────────────────────────────────────────
IFS=',' read -ra SIZE_LIST    <<< "${MODEL_SIZES}"
IFS=',' read -ra DROP_LIST    <<< "${DROP_STEPS}"
IFS=',' read -ra DATASET_LIST <<< "${DATASETS}"

TOTAL=$(( ${#DATASET_LIST[@]} * ${#SIZE_LIST[@]} * ${#DROP_LIST[@]} ))

echo "============================================================"
echo "  Uniform Activation Pruning Sweep"
echo "  datasets       : ${DATASETS}"
echo "  model sizes    : ${MODEL_SIZES}"
echo "  drop steps     : ${DROP_STEPS}%"
echo "  recover epochs : ${RECOVER_EPOCHS}  (NO_RECOVERY=${NO_RECOVERY})"
echo "  date_tag       : ${DATE_TAG}"
echo "  total runs     : ${TOTAL}  (${#DATASET_LIST[@]} datasets × ${#SIZE_LIST[@]} models × ${#DROP_LIST[@]} drops)"
echo "============================================================"

for DATASET in "${DATASET_LIST[@]}"; do
    echo ""
    echo "████████████████████████████████████████████████████████████"
    echo "  Dataset: ${DATASET}"
    echo "████████████████████████████████████████████████████████████"

    for MODEL_SIZE in "${SIZE_LIST[@]}"; do
        if [ -z "${PRETRAINED[$MODEL_SIZE]+x}" ]; then
            echo "[SKIP] Unknown model size: ${MODEL_SIZE}"
            continue
        fi

        # FT 모델 우선, 없으면 pretrained fallback
        FT_KEY="${MODEL_SIZE}:${DATASET}"
        if [ -n "${FT_MODEL[$FT_KEY]+x}" ] && [ -e "${FT_MODEL[$FT_KEY]}" ]; then
            BASE_MODEL="${FT_MODEL[$FT_KEY]}"
            MODEL_SRC="FT"
        else
            BASE_MODEL="${PRETRAINED[$MODEL_SIZE]}"
            MODEL_SRC="pretrained"
        fi

        if [ ! -e "${BASE_MODEL}" ]; then
            echo "[SKIP] Model path not found: ${BASE_MODEL}"
            continue
        fi

        echo ""
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "  [${DATASET}] Model: ${MODEL_SIZE} (${MODEL_SRC})  →  ${BASE_MODEL}"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

        # ── run drop sweep ────────────────────────────────────────────────────
        for DROP_PCT in "${DROP_LIST[@]}"; do
            echo ""
            echo "  [${DATASET}/${MODEL_SIZE}] drop ${DROP_PCT}%  ..."

            if [ "${NO_RECOVERY}" = "1" ]; then
                KEEP_RATIO=$(python3 -c "print(f'{(100-int(${DROP_PCT}))/100:.2f}')")
                PRUNE_DIR="${RESULTS_DIR}/output/elastic/act_prune/${DATASET}/drop${DROP_PCT}pct_${MODEL_SIZE}_${DATE_TAG}"
                LOG_DIR="${RESULTS_DIR}/logs/elastic/act_prune/${DATASET}"
                mkdir -p "${PRUNE_DIR}" "${LOG_DIR}"

                if [ -x "/opt/venv/bin/python" ]; then PYTHON="/opt/venv/bin/python"
                else PYTHON="python3"; fi

                export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
                export HF_DATASETS_OFFLINE=1
                export TRANSFORMERS_OFFLINE=1

                "${PYTHON}" "${PROJECT_DIR}/elastic/activation_prune.py" \
                    --model_path   "${BASE_MODEL}" \
                    --dataset      "${DATASET}" \
                    --keep_ratio   "${KEEP_RATIO}" \
                    --n_samples    "${N_SAMPLES}" \
                    --output_dir   "${PRUNE_DIR}" \
                    --eval_samples 300 \
                    2>&1 | tee "${LOG_DIR}/prune_drop${DROP_PCT}pct_${MODEL_SIZE}_${DATE_TAG}.log"
            else
                MODEL_TAG="${MODEL_SIZE}" \
                N_SAMPLES="${N_SAMPLES}" \
                bash "${SCRIPT_DIR}/run_act_prune_recover.sh" \
                    "${DATASET}" \
                    "${DROP_PCT}" \
                    "${RECOVER_EPOCHS}" \
                    "${DATE_TAG}" \
                    "${BASE_MODEL}"
            fi
        done

        # ── Visualization 04-05: 전체 drop% 비교 그래프 ──────────────────────
        # (01-03은 run_act_prune_recover.sh 안에서 각 drop 직후 바로 저장됨)
        PRUNE_SIZE_DIR="${RESULTS_DIR}/output/elastic/act_prune/${DATASET}/${MODEL_SIZE}"
        COMP_PLOT_DIR="${PRUNE_SIZE_DIR}/plots"

        DROP_DIRS_WITH_MASK=()
        for DROP_PCT in "${DROP_LIST[@]}"; do
            D="drop${DROP_PCT}pct_${DATE_TAG}"
            if [ -f "${PRUNE_SIZE_DIR}/${D}/mask_final.json" ]; then
                DROP_DIRS_WITH_MASK+=("${D}")
            fi
        done

        if [ ${#DROP_DIRS_WITH_MASK[@]} -ge 2 ]; then
            echo ""
            echo "  [${DATASET}/${MODEL_SIZE}] Generating comparison plots (04-05)..."
            if [ -x "/opt/venv/bin/python" ]; then VIZ_PYTHON="/opt/venv/bin/python"
            else VIZ_PYTHON="python3"; fi
            mkdir -p "${COMP_PLOT_DIR}" || true
            chmod -R 777 "${COMP_PLOT_DIR}" 2>/dev/null || true
            "${VIZ_PYTHON}" "${PROJECT_DIR}/viz/visualize_act_prune.py" \
                --base_dir   "${PRUNE_SIZE_DIR}" \
                --drop_dirs  "${DROP_DIRS_WITH_MASK[@]}" \
                --output_dir "${COMP_PLOT_DIR}" \
                2>&1 | tee "${RESULTS_DIR}/logs/elastic/act_prune_recover/${DATASET}/${MODEL_SIZE}/viz_comparison_${DATE_TAG}.log" || true
            echo "  Comparison plots saved: ${COMP_PLOT_DIR}"
        fi
    done
done

# ── 결과 요약 ─────────────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  Sweep Done — Result Summary  |  Date: ${DATE_TAG}"
echo "============================================================"
printf "%-10s %-6s %-8s %-16s %-16s\n" "Dataset" "Model" "Drop%" "Prune-only" "After Recovery"
printf "%-10s %-6s %-8s %-16s %-16s\n" "-------" "-----" "-----" "----------" "--------------"

for DATASET in "${DATASET_LIST[@]}"; do
    for MODEL_SIZE in "${SIZE_LIST[@]}"; do
        for DROP_PCT in "${DROP_LIST[@]}"; do
            PRUNE_DIR="${RESULTS_DIR}/output/elastic/act_prune/${DATASET}/${MODEL_SIZE}/drop${DROP_PCT}pct_${DATE_TAG}"
            RECOVER_DIR="${RESULTS_DIR}/output/elastic/act_prune_recover/${DATASET}/${MODEL_SIZE}/drop${DROP_PCT}pct_ep${RECOVER_EPOCHS}_${DATE_TAG}"

            prune_acc="N/A"
            if [ -f "${PRUNE_DIR}/eval_result.json" ]; then
                prune_acc=$(python3 -c "import json; d=json.load(open('${PRUNE_DIR}/eval_result.json')); print(f\"{d.get('accuracy','N/A')}%\")" 2>/dev/null || echo "N/A")
            fi

            recover_acc="N/A"
            if [ -f "${RECOVER_DIR}/eval_final.log" ]; then
                recover_acc=$(grep "Accuracy" "${RECOVER_DIR}/eval_final.log" | tail -1 | awk '{print $NF}' || echo "N/A")
            fi

            printf "%-10s %-6s %-8s %-16s %-16s\n" "${DATASET}" "${MODEL_SIZE}" "${DROP_PCT}%" "${prune_acc}" "${recover_acc}"
        done
    done
done
echo "============================================================"
