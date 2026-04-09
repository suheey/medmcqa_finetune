#!/bin/bash
#SBATCH --job-name=v2_strat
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

# ── 사용법 ────────────────────────────────────────────────────────────────────
# sbatch --export=STRATEGY=s1_plateau scripts/reg_prune_v2/sbatch_strategy_test.sh
# sbatch --export=STRATEGY=s2_rec_lr  scripts/reg_prune_v2/sbatch_strategy_test.sh
# sbatch --export=STRATEGY=s7_soft_steps,DROP_RATIOS="30 50 70" scripts/reg_prune_v2/sbatch_strategy_test.sh
#
# STRATEGY 목록:
#   baseline s1_plateau s2_rec_lr s3_rescale s4_taper
#   s5_concave s6_lam_warmup s7_soft_steps s8_score_temp s9_ema_gate s10_natural

umask 000

PROJECT_ROOT="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune"
mkdir -p "${PROJECT_ROOT}/logs/slurm"

/opt/venv/bin/python -c "
import torch
n = torch.cuda.device_count()
print(f'[GPU] cuda={torch.cuda.is_available()}, n={n}')
[print(f'  GPU{i}: {torch.cuda.get_device_name(i)}') for i in range(n)]
"

cd "${PROJECT_ROOT}"

export STRATEGY="${STRATEGY:-baseline}"
export DROP_RATIOS="${DROP_RATIOS:-50 70}"
export DATASET="${DATASET:-piqa}"
export LEARNING_RATE="${LEARNING_RATE:-2e-5}"

echo "[START] STRATEGY=${STRATEGY}  DROP_RATIOS=${DROP_RATIOS}"
bash scripts/reg_prune_v2/run_strategy_test.sh
