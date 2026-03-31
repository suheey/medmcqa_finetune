#!/bin/bash
#SBATCH --job-name=act_prune_piqa_1b
#SBATCH --gres=gpu:4
#SBATCH --qos=qos-di-mid-high
#SBATCH --cpus-per-task=64
#SBATCH --mem=480G
#SBATCH --time=24:00:00
#SBATCH --output=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/slurm_%j.log
#SBATCH --error=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/slurm_%j.log
#SBATCH --container-image=/lab-di/docker_img/suhee.yoon/medmcqa-env+latest.sqsh
#SBATCH --container-mounts=/lab-di:/lab-di,/nfsdata:/nfsdata
#SBATCH --container-workdir=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune

PROJECT_ROOT="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune"
SCRIPT_DIR="${PROJECT_ROOT}/scripts"
export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"

cd "${PROJECT_ROOT}"

# GPU 확인
/opt/venv/bin/python -c "import torch; n=torch.cuda.device_count(); print(f'[GPU CHECK] cuda={torch.cuda.is_available()}, devices={n}'); [print(f'  GPU{i}: {torch.cuda.get_device_name(i)}') for i in range(n)]"

DATE_TAG="${DATE_TAG:-$(date +%m%d)}"
RECOVER_EPOCHS=5

# 파인튜닝된 모델 (piqa 1b, elastic phase2)
FT_MODEL="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/output/elastic/phase2/1b/piqa/output_elastic_piqa_1b_l0.01_ht0.0_0326"

echo "=================================================="
echo "  Activation Prune + Recovery FT"
echo "  dataset       : piqa"
echo "  base_model    : ${FT_MODEL}"
echo "  recover_epochs: ${RECOVER_EPOCHS}"
echo "  drop ratios   : 1% 5% 10% 15%"
echo "=================================================="

bash "${SCRIPT_DIR}/run_act_prune_recover.sh" piqa 1  ${RECOVER_EPOCHS} ${DATE_TAG} "${FT_MODEL}" || true
bash "${SCRIPT_DIR}/run_act_prune_recover.sh" piqa 5  ${RECOVER_EPOCHS} ${DATE_TAG} "${FT_MODEL}" || true
bash "${SCRIPT_DIR}/run_act_prune_recover.sh" piqa 10 ${RECOVER_EPOCHS} ${DATE_TAG} "${FT_MODEL}" || true
bash "${SCRIPT_DIR}/run_act_prune_recover.sh" piqa 15 ${RECOVER_EPOCHS} ${DATE_TAG} "${FT_MODEL}" || true
