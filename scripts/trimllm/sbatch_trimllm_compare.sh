#!/bin/bash
# sbatch_trimllm_compare.sh — TrimLLM 비교 실험 (14 / 25 layer drop)
# 목적: gaussian_3q, step_late 비교 대상용
#
# num_drops:
#   14 layers  (3b 기준 50% / 1b 기준 88%)
#   25 layers  (3b 기준 89%)
#
#SBATCH --job-name=trimllm_compare
#SBATCH --gres=gpu:4
#SBATCH --qos=qos-di-mid-high
#SBATCH --cpus-per-task=64
#SBATCH --mem=960G
#SBATCH --time=120:00:00
#SBATCH --output=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/slurm_%j_%x.log
#SBATCH --error=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/slurm_%j_%x.log
#SBATCH --container-image=/lab-di/docker_img/suhee.yoon/medmcqa-env+latest.sqsh
#SBATCH --container-mounts=/lab-di:/lab-di,/nfsdata:/nfsdata
#SBATCH --container-workdir=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune

umask 000

PROJECT_ROOT="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune"
SCRIPT_DIR="${PROJECT_ROOT}/scripts/trimllm"
RESULTS_DIR="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results"
export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "${PROJECT_ROOT}"

/opt/venv/bin/python -c "import torch; n=torch.cuda.device_count(); print(f'[GPU CHECK] cuda={torch.cuda.is_available()}, devices={n}'); [print(f'  GPU{i}: {torch.cuda.get_device_name(i)}') for i in range(n)]"

chmod -R 777 "${HF_HOME}/" 2>/dev/null || true
chmod -R 777 "${RESULTS_DIR}/" 2>/dev/null || true

# ── 파라미터 ────────────────────────────────────────────────────────────────
DATE_TAG="${DATE_TAG:-$(date +%m%d)}"
MODEL_SIZE="${MODEL_SIZE:-1b}"
DATASETS="${DATASETS:-piqa,medmcqa,lex_glue}"
RECOVERY_EPOCHS="${RECOVERY_EPOCHS:-5}"
DROP_METHOD="${DROP_METHOD:-zerofreeze}"

# ── num_drops 목록 (14: ~50% for 3b / 25: ~89% for 3b) ─────────────────────
DROP_COUNTS=(14 25)

IFS=',' read -ra DATASET_LIST <<< "${DATASETS}"

TOTAL=$(( ${#DATASET_LIST[@]} * ${#DROP_COUNTS[@]} ))

echo "=================================================="
echo "  TrimLLM Comparison (position prune 비교용)"
echo "  model_size      : ${MODEL_SIZE}"
echo "  datasets        : ${DATASETS}"
echo "  drop_counts     : ${DROP_COUNTS[*]}  (14: ~50%@3b  /  25: ~89%@3b)"
echo "  recovery_epochs : ${RECOVERY_EPOCHS}"
echo "  drop_method     : ${DROP_METHOD}"
echo "  date_tag        : ${DATE_TAG}"
echo "  total runs      : ${TOTAL}"
echo "  순서: dataset → drop_count (skip if done)"
echo "=================================================="

FAILED=()

for DATASET in "${DATASET_LIST[@]}"; do
    echo ""
    echo "████████████████████████████████████████████████████████████"
    echo "  Dataset: ${DATASET}"
    echo "████████████████████████████████████████████████████████████"

    for NUM_DROPS in "${DROP_COUNTS[@]}"; do
        OUTPUT_DIR="${PROJECT_ROOT}/output/layerdrop_trimllm/${MODEL_SIZE}/${DATASET}/output_trimllm_${DATASET}_${MODEL_SIZE}_${DROP_METHOD}_drop${NUM_DROPS}_rec${RECOVERY_EPOCHS}_${DATE_TAG}"
        LOG_DIR="${PROJECT_ROOT}/logs/layerdrop_trimllm/${MODEL_SIZE}/${DATASET}/logs_trimllm_${DATASET}_${MODEL_SIZE}_${DROP_METHOD}_drop${NUM_DROPS}_rec${RECOVERY_EPOCHS}_${DATE_TAG}"
        TRAIN_LOG="${LOG_DIR}/train.log"

        if [ -f "${TRAIN_LOG}" ] && grep -q "학습 완료" "${TRAIN_LOG}" 2>/dev/null; then
            echo "  [SKIP] ${DATASET} / drop${NUM_DROPS} already done"
            continue
        fi

        echo ""
        echo "  ── [${DATASET}] num_drops=${NUM_DROPS} (${DROP_METHOD}) ──"

        if MASTER_PORT="${MASTER_PORT:-29500}" \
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
done

echo ""
echo "=================================================="
echo "  TrimLLM Compare Done"
echo "  model: ${MODEL_SIZE}  |  drops: ${DROP_COUNTS[*]}  |  datasets: ${DATASETS}"
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "  FAILED (${#FAILED[@]}):"
    for f in "${FAILED[@]}"; do echo "    - ${f}"; done
else
    echo "  모든 실험 성공"
fi
echo "=================================================="
