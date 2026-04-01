#!/bin/bash
# sbatch_actual_compression.sh
# 목적: 실제 뉴런 drop 60/70/80/90% 달성 실험
#       (binary search로 nominal drop% 자동 결정)
#
# Methods: gaussian_3q, gaussian_mid, gaussian_end, step_late
# Datasets: piqa, medmcqa, lex_glue
# Actual drop targets: 60, 70, 80, 90%
#
#SBATCH --job-name=actual_compression
#SBATCH --gres=gpu:4
#SBATCH --qos=qos-di-mid-low
#SBATCH --cpus-per-task=64
#SBATCH --mem=960G
#SBATCH --time=96:00:00
#SBATCH --output=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/slurm_%j_%x.log
#SBATCH --error=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/slurm_%j_%x.log
#SBATCH --container-image=/lab-di/docker_img/suhee.yoon/medmcqa-env+latest.sqsh
#SBATCH --container-mounts=/lab-di:/lab-di,/nfsdata:/nfsdata
#SBATCH --container-workdir=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune

umask 000

PROJECT_ROOT="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune"
ELASTIC_SCRIPT_DIR="${PROJECT_ROOT}/scripts/elastic"
RESULTS_DIR="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results"
export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "${PROJECT_ROOT}"

/opt/venv/bin/python -c "import torch; n=torch.cuda.device_count(); print(f'[GPU CHECK] cuda={torch.cuda.is_available()}, devices={n}'); [print(f'  GPU{i}: {torch.cuda.get_device_name(i)}') for i in range(n)]"

chmod -R 777 "${HF_HOME}/" 2>/dev/null || true
chmod -R 777 "${RESULTS_DIR}/" 2>/dev/null || true

RUNNER_LOCAL="/tmp/run_actual_comp_$$.sh"
cp "${ELASTIC_SCRIPT_DIR}/run_adaptive_prune_recover.sh" "${RUNNER_LOCAL}"
chmod 777 "${RUNNER_LOCAL}"

# ── 파라미터 ────────────────────────────────────────────────────────────────
DATE_TAG="${DATE_TAG:-$(date +%m%d)}"
MODEL_SIZE="${MODEL_SIZE:-1b}"
DATASETS="${DATASETS:-piqa,medmcqa,lex_glue}"
# 실제 compression 목표 (%)
ACTUAL_DROPS="${ACTUAL_DROPS:-60,70,80,90}"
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
FT_MODEL["8b:piqa"]="${RESULTS_DIR}/output/full/8b/piqa/output_full_piqa_8b_0326"
FT_MODEL["8b:medmcqa"]="${RESULTS_DIR}/output/full/8b/medmcqa/output_full_medmcqa_8b_0324"
FT_MODEL["8b:lex_glue"]="${RESULTS_DIR}/output/full/8b/lex_glue/output_full_lex_glue_8b_0324"

declare -A PRETRAINED
PRETRAINED["1b"]="${PROJECT_ROOT}/models/Llama-3.2-1B"
PRETRAINED["3b"]="${PROJECT_ROOT}/models/Llama-3.2-3B"
PRETRAINED["8b"]="${PROJECT_ROOT}/models/Llama-3.1-8B"

# ── Methods (position 기반 4개) ───────────────────────────────────────────────
ALL_METHODS=("gaussian_3q" "gaussian_mid" "gaussian_end" "step_late")

IFS=',' read -ra DATASET_LIST     <<< "${DATASETS}"
IFS=',' read -ra ACTUAL_DROP_LIST <<< "${ACTUAL_DROPS}"

TOTAL=$(( ${#ALL_METHODS[@]} * ${#DATASET_LIST[@]} * ${#ACTUAL_DROP_LIST[@]} ))

echo "=================================================="
echo "  Actual Compression Experiment"
echo "  methods        : ${ALL_METHODS[*]}"
echo "  model_size     : ${MODEL_SIZE}"
echo "  datasets       : ${DATASETS}"
echo "  actual_drops   : ${ACTUAL_DROPS}%  (binary search로 nominal 자동 결정)"
echo "  recover_epochs : ${RECOVER_EPOCHS}"
echo "  date_tag       : ${DATE_TAG}"
echo "  total runs     : ${TOTAL}"
echo "  순서: dataset → method → actual_drop"
echo "=================================================="

for DATASET in "${DATASET_LIST[@]}"; do
    echo ""
    echo "████████████████████████████████████████████████████████████"
    echo "  Dataset: ${DATASET}"
    echo "████████████████████████████████████████████████████████████"

    FT_KEY="${MODEL_SIZE}:${DATASET}"
    if [ -n "${FT_MODEL[$FT_KEY]+x}" ] && [ -e "${FT_MODEL[$FT_KEY]}" ]; then
        BASE_MODEL="${FT_MODEL[$FT_KEY]}"
        MODEL_SRC="FT"
    else
        BASE_MODEL="${PRETRAINED[$MODEL_SIZE]}"
        MODEL_SRC="pretrained"
    fi

    if [ ! -e "${BASE_MODEL}" ]; then
        echo "  [SKIP] Model not found: ${BASE_MODEL}"
        continue
    fi
    echo "  base_model: ${BASE_MODEL}  (${MODEL_SRC})"

    for METHOD in "${ALL_METHODS[@]}"; do
        echo ""
        echo "  ╔══════════════════════════════════════════════════════╗"
        echo "    [${DATASET}] Method: ${METHOD}"
        echo "  ╚══════════════════════════════════════════════════════╝"

        for ACTUAL_DROP in "${ACTUAL_DROP_LIST[@]}"; do
            # 결과 경로: drop 값은 "actual{ACTUAL_DROP}pct" 로 명시
            RECOVER_DIR="${RESULTS_DIR}/output/elastic/method/${METHOD}/${DATASET}/actual${ACTUAL_DROP}pct_${DATE_TAG}/recover_ep${RECOVER_EPOCHS}"
            EVAL_LOG="${RECOVER_DIR}/eval_final.log"

            if [ -f "${EVAL_LOG}" ] && grep -q "Accuracy" "${EVAL_LOG}" 2>/dev/null; then
                echo "  [SKIP] ${DATASET}/${METHOD}/actual${ACTUAL_DROP}% already done"
                continue
            fi

            echo ""
            echo "  ── [${DATASET}] [${METHOD}] actual ${ACTUAL_DROP}% ──"

            # DROP_PCT 는 nominal (스크립트 내부 경로용 숫자)
            # TARGET_ACTUAL_COMPRESSION 이 실제 목표, binary search 로 nominal 자동 결정
            PROJECT_DIR="${PROJECT_ROOT}" \
            ADAPTIVE_METHOD="${METHOD}" \
            RESULTS_DIR="${RESULTS_DIR}" \
            BATCH_SIZE="${BATCH_SIZE}" \
            ACCUM_STEPS="${ACCUM_STEPS}" \
            N_SAMPLES="${N_SAMPLES}" \
            TARGET_ACTUAL_COMPRESSION="${ACTUAL_DROP}" \
            bash "${RUNNER_LOCAL}" \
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
echo "  Done  |  methods: ${ALL_METHODS[*]}  |  actual_drops: ${ACTUAL_DROPS}%"
echo "=================================================="
