#!/bin/bash
# medmcqa — adaptive 6종 전체 순차 실행
#   normal  : median → top10 → alive       (MAV 낮은 neuron cut)
#   reverse : median_rev → top10_rev → alive_rev  (layer weight 반전)
#   drop    : 5 → 10 → 15 → 20 → 30 → 50 → 90
#
# 사용법:
#   sbatch scripts/elastic/slurm/sbatch_adaptive_prune_medmcqa_all.sh
#
#SBATCH --job-name=adaptive_medmcqa_all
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

RUNNER_LOCAL="/tmp/run_adaptive_prune_recover_$$.sh"
cp "${ELASTIC_SCRIPT_DIR}/run_adaptive_prune_recover.sh" "${RUNNER_LOCAL}"
chmod 777 "${RUNNER_LOCAL}"

DATE_TAG="0331"
MODEL_SIZE="1b"
RECOVER_EPOCHS="3"
N_SAMPLES="500"
BATCH_SIZE="8"
ACCUM_STEPS="2"
DATASET="medmcqa"
BASE_MODEL="${RESULTS_DIR}/output/full/1b/medmcqa/output_full_medmcqa_1b_0315"
DROP_LIST=(5 10 15 20 30 50 90)
METHODS=("median" "top10" "alive" "median_rev" "top10_rev" "alive_rev")

TOTAL=$(( ${#METHODS[@]} * ${#DROP_LIST[@]} ))

echo "=================================================="
echo "  medmcqa — adaptive 6-method sweep"
echo "  methods : ${METHODS[*]}"
echo "  drops   : ${DROP_LIST[*]}"
echo "  total   : ${TOTAL} runs"
echo "  base    : ${BASE_MODEL}"
echo "=================================================="

for METHOD in "${METHODS[@]}"; do
    echo ""
    echo "  ╔══════════════════════════════════════════════════════╗"
    echo "    [${DATASET}] Method: ${METHOD}"
    echo "  ╚══════════════════════════════════════════════════════╝"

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
        PROJECT_DIR="${PROJECT_ROOT}" \
        RESULTS_DIR="${RESULTS_DIR}" \
        BATCH_SIZE="${BATCH_SIZE}" \
        ACCUM_STEPS="${ACCUM_STEPS}" \
        N_SAMPLES="${N_SAMPLES}" \
        bash "${RUNNER_LOCAL}" \
            "${DATASET}" \
            "${DROP_PCT}" \
            "${RECOVER_EPOCHS}" \
            "${DATE_TAG}" \
            "${BASE_MODEL}"
    done
done

echo ""
echo "=================================================="
echo "  medmcqa all-method sweep Done  |  Date: ${DATE_TAG}"
echo "=================================================="
