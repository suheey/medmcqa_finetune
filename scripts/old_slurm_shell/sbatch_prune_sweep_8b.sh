#!/bin/bash
#SBATCH --job-name=prune_sweep_8b
#SBATCH --gres=gpu:4
#SBATCH --qos=qos-di-mid-low
#SBATCH --cpus-per-task=64
#SBATCH --mem=960G
#SBATCH --time=96:00:00
#SBATCH --output=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/slurm_%j.log
#SBATCH --error=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/slurm_%j.log
#SBATCH --container-image=/lab-di/docker_img/suhee.yoon/medmcqa-env+latest.sqsh
#SBATCH --container-mounts=/lab-di:/lab-di,/nfsdata:/nfsdata
#SBATCH --container-workdir=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune

PROJECT_ROOT="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune"
SCRIPT_DIR="${PROJECT_ROOT}/scripts"
export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "${PROJECT_ROOT}"

/opt/venv/bin/python -c "import torch; n=torch.cuda.device_count(); print(f'[GPU CHECK] cuda={torch.cuda.is_available()}, devices={n}'); [print(f'  GPU{i}: {torch.cuda.get_device_name(i)}') for i in range(n)]"

DATE_TAG="${DATE_TAG:-$(date +%m%d)}"
DROP_STEPS="${DROP_STEPS:-10,20,30,40,50,60,70,80,90}"

# 8B: pretrained (FT 모델 없음)
# FT 모델 생기면 아래 경로로 교체
# export MODEL_PATH_8B="/nfsdata/.../phase2/8b/piqa/..."

echo "=================================================="
echo "  Uniform Prune Sweep — Llama-3.1-8B"
echo "  base_model   : FT models (output/full/8b/{dataset}/...)"
echo "  drop_steps   : ${DROP_STEPS}%"
echo "  recover_ep   : ${RECOVER_EPOCHS:-3}"
echo "  date_tag     : ${DATE_TAG}"
echo "=================================================="

DATASETS="${DATASETS:-piqa,medmcqa,lex_glue}"

RECOVER_EPOCHS="${RECOVER_EPOCHS:-3}" \
BATCH_SIZE="${BATCH_SIZE:-2}" \
ACCUM_STEPS="${ACCUM_STEPS:-8}" \
bash "${SCRIPT_DIR}/run_prune_sweep.sh" \
    "${DATE_TAG}" \
    "8b" \
    "${DROP_STEPS}" \
    "${DATASETS}"
