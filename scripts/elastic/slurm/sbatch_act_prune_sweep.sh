#!/bin/bash
# Pipeline B: Activation Pruning Sweep (uniform + recovery FT)
#
# 사용법:
#   sbatch scripts/elastic/slurm/sbatch_act_prune_sweep.sh
#
# 환경변수로 실행 옵션 오버라이드:
#   sbatch --export=ALL,MODEL_SIZES=1b         scripts/elastic/slurm/sbatch_act_prune_sweep.sh
#   sbatch --export=ALL,MODEL_SIZES=1b,3b      scripts/elastic/slurm/sbatch_act_prune_sweep.sh
#   sbatch --export=ALL,DATASETS=piqa,medmcqa  scripts/elastic/slurm/sbatch_act_prune_sweep.sh
#   sbatch --export=ALL,DROP_STEPS=5,10,20     scripts/elastic/slurm/sbatch_act_prune_sweep.sh
#   sbatch --export=ALL,RECOVER_EPOCHS=5       scripts/elastic/slurm/sbatch_act_prune_sweep.sh
#   sbatch --export=ALL,NO_RECOVERY=1          scripts/elastic/slurm/sbatch_act_prune_sweep.sh
#
#SBATCH --job-name=act_prune_sweep
#SBATCH --gres=gpu:8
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
ELASTIC_SCRIPT_DIR="${PROJECT_ROOT}/scripts/elastic"
export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "${PROJECT_ROOT}"

# GPU 접근 확인
/opt/venv/bin/python -c "import torch; n=torch.cuda.device_count(); print(f'[GPU CHECK] cuda={torch.cuda.is_available()}, devices={n}'); [print(f'  GPU{i}: {torch.cuda.get_device_name(i)}') for i in range(n)]"

chmod -R 777 "${HF_HOME}/" 2>/dev/null || true

DATE_TAG="${DATE_TAG:-$(date +%m%d)}"
MODEL_SIZES="${MODEL_SIZES:-1b,3b,8b}"
DATASETS="${DATASETS:-piqa,medmcqa,lex_glue}"
DROP_STEPS="${DROP_STEPS:-5,10,15,20,30,50,90}"
RECOVER_EPOCHS="${RECOVER_EPOCHS:-3}"
NO_RECOVERY="${NO_RECOVERY:-0}"
N_SAMPLES="${N_SAMPLES:-500}"

# 모델 크기별 배치 설정
# (run_act_prune_recover.sh 안에서도 medmcqa는 추가로 절반 적용됨)
if echo "${MODEL_SIZES}" | grep -q "8b"; then
    BATCH_SIZE="${BATCH_SIZE:-2}"
    ACCUM_STEPS="${ACCUM_STEPS:-8}"
elif echo "${MODEL_SIZES}" | grep -q "3b"; then
    BATCH_SIZE="${BATCH_SIZE:-4}"
    ACCUM_STEPS="${ACCUM_STEPS:-4}"
else
    BATCH_SIZE="${BATCH_SIZE:-8}"
    ACCUM_STEPS="${ACCUM_STEPS:-2}"
fi

echo "=================================================="
echo "  Pipeline B: Activation Pruning Sweep"
echo "  model_sizes    : ${MODEL_SIZES}"
echo "  datasets       : ${DATASETS}"
echo "  drop_steps     : ${DROP_STEPS}%"
echo "  recover_epochs : ${RECOVER_EPOCHS}  (NO_RECOVERY=${NO_RECOVERY})"
echo "  n_samples      : ${N_SAMPLES}"
echo "  date_tag       : ${DATE_TAG}"
echo "  batch_size     : ${BATCH_SIZE}  (accum=${ACCUM_STEPS})"
echo "=================================================="

RECOVER_EPOCHS="${RECOVER_EPOCHS}" \
NO_RECOVERY="${NO_RECOVERY}" \
N_SAMPLES="${N_SAMPLES}" \
BATCH_SIZE="${BATCH_SIZE}" \
ACCUM_STEPS="${ACCUM_STEPS}" \
bash "${ELASTIC_SCRIPT_DIR}/run_prune_sweep.sh" \
    "${DATE_TAG}" \
    "${MODEL_SIZES}" \
    "${DROP_STEPS}" \
    "${DATASETS}"
