#!/bin/bash
#SBATCH --job-name=reg_prune
#SBATCH --partition=research
#SBATCH --account=dilab
#SBATCH --qos=qos-di-mid-high
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/reg_prune_%j.log
#SBATCH --error=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/reg_prune_%j.log
#SBATCH --container-image=/lab-di/docker_img/suhee.yoon/medmcqa-env+latest.sqsh
#SBATCH --container-mounts=/nfsdata:/nfsdata

# ── 사용법 ────────────────────────────────────────────────────────────────────
# sbatch --export=ALL,DATASET=medmcqa,METHOD=A,PRUNE_TARGET=0.5 scripts/reg_prune/sbatch_reg_prune.sh
# sbatch --export=ALL,DATASET=piqa,METHOD=B,PRUNE_TARGET=0.3   scripts/reg_prune/sbatch_reg_prune.sh
#
# 추가 옵션 override:
# sbatch --export=ALL,DATASET=medmcqa,METHOD=A,PRUNE_TARGET=0.5,LAMBDA=1e-3,PRUNE_INTERVAL=50 \
#   scripts/reg_prune/sbatch_reg_prune.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RESULTS_ROOT="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results"

# ── 인자 ──────────────────────────────────────────────────────────────────────
DATASET="${DATASET:-medmcqa}"
METHOD="${METHOD:-A}"
PRUNE_TARGET="${PRUNE_TARGET:-0.5}"

# ── 하이퍼파라미터 ────────────────────────────────────────────────────────────
TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
RECOVERY_EPOCHS="${RECOVERY_EPOCHS:-3}"
PRUNE_START_EPOCH="${PRUNE_START_EPOCH:-4}"
LAMBDA="${LAMBDA:-1e-4}"
PRUNE_INTERVAL="${PRUNE_INTERVAL:-100}"
EMA_ALPHA="${EMA_ALPHA:-0.9}"
DATE_TAG="${DATE_TAG:-$(date +%m%d)}"

# ── 모델 / 배치 설정 ──────────────────────────────────────────────────────────
MODEL_PATH="${MODEL_PATH:-${PROJECT_DIR}/models/Llama-3.2-1B}"
PER_DEVICE_BATCH=8
GRAD_ACCUM=2

if [ "${DATASET}" = "medmcqa" ]; then
    PER_DEVICE_BATCH=4
    GRAD_ACCUM=4
fi

# ── 경로 설정 ─────────────────────────────────────────────────────────────────
RUN_NAME="reg_prune_${DATASET}_method${METHOD}_p${PRUNE_TARGET}_lam${LAMBDA}_${DATE_TAG}"
OUTPUT_DIR="${RESULTS_ROOT}/output/reg_prune/${RUN_NAME}"
LOG_DIR="${RESULTS_ROOT}/logs/reg_prune/${RUN_NAME}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}" "${RESULTS_ROOT}/logs/slurm"

# ── Python ────────────────────────────────────────────────────────────────────
if   [ -x "/opt/venv/bin/python" ];              then PYTHON="/opt/venv/bin/python"
elif [ -x "${HOME}/venvs/medtrain/bin/python" ]; then PYTHON="${HOME}/venvs/medtrain/bin/python"
else                                                  PYTHON="python3"
fi

# ── GPU / precision ───────────────────────────────────────────────────────────
NGPU="${SLURM_GPUS_ON_NODE:-4}"
MASTER_PORT="${MASTER_PORT:-29510}"

if "${PYTHON}" -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()" 2>/dev/null; then
    PRECISION_ARG="--bf16 true"
else
    PRECISION_ARG="--fp16 true"
fi

export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ── GPU 정보 출력 ─────────────────────────────────────────────────────────────
echo "[GPU CHECK] cuda=$(${PYTHON} -c "import torch; print(torch.cuda.is_available())")"
for i in $(seq 0 $((NGPU - 1))); do
    echo "  GPU${i}: $(${PYTHON} -c "import torch; print(torch.cuda.get_device_name(${i}))" 2>/dev/null || echo 'N/A')"
done

echo "=========================================="
echo "  Reg-Prune Experiment (SLURM)"
echo "  job_id          : ${SLURM_JOB_ID:-local}"
echo "  node            : ${SLURM_NODELIST:-$(hostname)}"
echo "  dataset         : ${DATASET}"
echo "  method          : ${METHOD}"
echo "  prune_target    : ${PRUNE_TARGET}"
echo "  total_epochs    : ${TOTAL_EPOCHS}"
echo "  recovery_epochs : ${RECOVERY_EPOCHS}"
echo "  prune_start     : epoch ${PRUNE_START_EPOCH} (Method A)"
echo "  lambda_l1       : ${LAMBDA}"
echo "  prune_interval  : ${PRUNE_INTERVAL} steps"
echo "  GPUs            : ${NGPU}"
echo "  output          : ${OUTPUT_DIR}"
echo "  logs            : ${LOG_DIR}"
echo "=========================================="

${PYTHON} -m torch.distributed.run \
    --nproc_per_node="${NGPU}" \
    --master_port="${MASTER_PORT}" \
    "${PROJECT_DIR}/train/train_reg_prune.py" \
    --dataset "${DATASET}" \
    --model_name_or_path "${MODEL_PATH}" \
    --log_dir "${LOG_DIR}" \
    --method "${METHOD}" \
    --recovery_epochs "${RECOVERY_EPOCHS}" \
    --prune_start_epoch "${PRUNE_START_EPOCH}" \
    --lambda_l1 "${LAMBDA}" \
    --prune_target_ratio "${PRUNE_TARGET}" \
    --prune_interval_steps "${PRUNE_INTERVAL}" \
    --ema_alpha "${EMA_ALPHA}" \
    --output_dir "${OUTPUT_DIR}" \
    --num_train_epochs "${TOTAL_EPOCHS}" \
    --per_device_train_batch_size "${PER_DEVICE_BATCH}" \
    --per_device_eval_batch_size "${PER_DEVICE_BATCH}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --learning_rate 2e-5 \
    --lr_scheduler_type cosine \
    --warmup_steps 100 \
    ${PRECISION_ARG} \
    --optim adamw_torch \
    --logging_steps 1 \
    --eval_strategy epoch \
    --save_strategy epoch \
    --save_total_limit 3 \
    --max_length 512 \
    --ddp_find_unused_parameters false \
    --report_to none \
    2>&1 | tee "${LOG_DIR}/train.log"

echo ""
echo "=========================================="
echo "  완료: ${RUN_NAME}"
echo "  output : ${OUTPUT_DIR}"
echo "  logs   : ${LOG_DIR}"
echo "  plots  : ${LOG_DIR}/plots/"
echo "=========================================="
