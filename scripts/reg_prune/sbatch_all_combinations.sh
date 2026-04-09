#!/bin/bash
# sbatch_all_combinations.sh
# 목적: method × scoring_method × scan_method 전체 조합 (32개) 순차 실행
#       learning rate는 --export로 주입
#
# 사용법:
#   sbatch --export=ALL,LEARNING_RATE=2e-5 scripts/reg_prune/sbatch_all_combinations.sh
#   sbatch --export=ALL,LEARNING_RATE=1e-5 scripts/reg_prune/sbatch_all_combinations.sh
#   sbatch --export=ALL,LEARNING_RATE=5e-5 scripts/reg_prune/sbatch_all_combinations.sh
#
# 추가 override 예시:
#   sbatch --export=ALL,LEARNING_RATE=2e-5,DROP_RATIOS="10 20",DATASET=medmcqa \
#          scripts/reg_prune/sbatch_all_combinations.sh
#
#SBATCH --job-name=reg_prune_all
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
SWEEP="${PROJECT_ROOT}/scripts/reg_prune/run_reg_prune_sweep.sh"

export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "${PROJECT_ROOT}"

# ── GPU 확인 ──────────────────────────────────────────────────────────────────
/opt/venv/bin/python -c "
import torch
n = torch.cuda.device_count()
print(f'[GPU CHECK] cuda={torch.cuda.is_available()}, devices={n}')
[print(f'  GPU{i}: {torch.cuda.get_device_name(i)}') for i in range(n)]
"

mkdir -p "${PROJECT_ROOT}/logs/slurm"
chmod -R 777 "${HF_HOME}/" 2>/dev/null || true

# ── 공통 파라미터 ──────────────────────────────────────────────────────────────
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
DROP_RATIOS="${DROP_RATIOS:-10}"
LAMBDA="${LAMBDA:-1e-4}"
PRUNE_INTERVAL="${PRUNE_INTERVAL:-50}"
RECOVERY_EPOCHS="${RECOVERY_EPOCHS:-5}"
DATASET="${DATASET:-piqa}"
DATE_TAG="${DATE_TAG:-$(date +%m%d)}"

export DROP_RATIOS LAMBDA PRUNE_INTERVAL RECOVERY_EPOCHS DATE_TAG LEARNING_RATE

TOTAL=32
IDX=0

echo "========================================================================"
echo "  Reg-Prune All Combinations (SLURM)"
echo "  learning_rate  : ${LEARNING_RATE}"
echo "  dataset        : ${DATASET}"
echo "  drop_ratios    : ${DROP_RATIOS}%"
echo "  lambda         : ${LAMBDA}"
echo "  prune_interval : ${PRUNE_INTERVAL}"
echo "  recovery_epochs: ${RECOVERY_EPOCHS}"
echo "  date_tag       : ${DATE_TAG}"
echo "  total runs     : ${TOTAL}"
echo "========================================================================"

run() {
    local METHOD="$1"
    local SCORING="$2"
    local SCAN="$3"
    IDX=$((IDX + 1))
    echo ""
    echo "████████████████████████████████████████████████████████████████████"
    echo "  [$IDX/$TOTAL]  method=$METHOD  scoring=$SCORING  scan=$SCAN"
    echo "  lr=$LEARNING_RATE  drop=$DROP_RATIOS%  lambda=$LAMBDA  recovery=${RECOVERY_EPOCHS}ep"
    echo "████████████████████████████████████████████████████████████████████"
    SCORING_METHOD="$SCORING" SCAN_METHOD="$SCAN" bash "$SWEEP" "$DATASET" "$METHOD"
}

# ── scoring=act ───────────────────────────────────────────────────────────────
run A act none
run B act none
run A act scan1
run B act scan1
run A act scan2
run B act scan2
run A act scan3
run B act scan3

# ── scoring=layer_norm ────────────────────────────────────────────────────────
run A layer_norm none
run B layer_norm none
run A layer_norm scan1
run B layer_norm scan1
run A layer_norm scan2
run B layer_norm scan2
run A layer_norm scan3
run B layer_norm scan3

# ── scoring=grad_act ──────────────────────────────────────────────────────────
run A grad_act none
run B grad_act none
run A grad_act scan1
run B grad_act scan1
run A grad_act scan2
run B grad_act scan2
run A grad_act scan3
run B grad_act scan3

# ── scoring=grad_act_layer_norm ───────────────────────────────────────────────
run A grad_act_layer_norm none
run B grad_act_layer_norm none
run A grad_act_layer_norm scan1
run B grad_act_layer_norm scan1
run A grad_act_layer_norm scan2
run B grad_act_layer_norm scan2
run A grad_act_layer_norm scan3
run B grad_act_layer_norm scan3

echo ""
echo "========================================================================"
echo "  전체 ${TOTAL}개 실험 완료  |  lr=${LEARNING_RATE}"
echo "========================================================================"
