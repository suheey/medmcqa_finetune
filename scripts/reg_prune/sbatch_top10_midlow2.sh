#!/bin/bash
#SBATCH --job-name=top10_drop_ml2
#SBATCH --gres=gpu:4
#SBATCH --qos=qos-di-mid-low
#SBATCH --cpus-per-task=64
#SBATCH --mem=960G
#SBATCH --time=120:00:00
#SBATCH --output=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/logs/slurm/slurm_%j_%x.log
#SBATCH --error=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/logs/slurm/slurm_%j_%x.log
#SBATCH --container-image=/lab-di/docker_img/suhee.yoon/medmcqa-env+latest.sqsh
#SBATCH --container-mounts=/lab-di:/lab-di,/nfsdata:/nfsdata
#SBATCH --container-workdir=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune

umask 000

PROJECT_ROOT="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune"

export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "${PROJECT_ROOT}/logs/slurm"

/opt/venv/bin/python -c "
import torch
n = torch.cuda.device_count()
print(f'[GPU CHECK] cuda={torch.cuda.is_available()}, devices={n}')
[print(f'  GPU{i}: {torch.cuda.get_device_name(i)}') for i in range(n)]
"

cd "${PROJECT_ROOT}"

# ── drop rates: 20, 60 ────────────────────────────────────────────────────────
export DROP_RATIOS="20 60"
export DATASET="${DATASET:-piqa}"
export LEARNING_RATE="${LEARNING_RATE:-2e-5}"

bash scripts/reg_prune/run_top10_drop_sweep.sh
