#!/bin/bash
#SBATCH --job-name=prune_sweep_3b
#SBATCH --gres=gpu:4
#SBATCH --qos=qos-di-mid-low
#SBATCH --cpus-per-task=64
#SBATCH --mem=480G
#SBATCH --time=72:00:00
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
DATASETS="${DATASETS:-piqa,medmcqa,lex_glue}"

echo "=================================================="
echo "  Uniform Prune Sweep — Llama-3.2-3B"
echo "  base_model   : FT models (output/full/3b/{dataset}/...)"
echo "  drop_steps   : ${DROP_STEPS}%"
echo "  recover_ep   : ${RECOVER_EPOCHS:-3}"
echo "  datasets     : ${DATASETS}"
echo "  date_tag     : ${DATE_TAG}"
echo "=================================================="

RECOVER_EPOCHS="${RECOVER_EPOCHS:-3}" \
BATCH_SIZE="${BATCH_SIZE:-4}" \
ACCUM_STEPS="${ACCUM_STEPS:-4}" \
bash "${SCRIPT_DIR}/run_prune_sweep.sh" \
    "${DATE_TAG}" \
    "3b" \
    "${DROP_STEPS}" \
    "${DATASETS}"
