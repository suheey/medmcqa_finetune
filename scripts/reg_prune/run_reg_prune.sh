#!/bin/bash
# run_reg_prune.sh — SLURM 컨테이너 안에서 단일 Reg+Prune 실험 실행
#
# sbatch_reg_prune_sweep.sh에서 호출 (env vars + positional arg):
#   PROJECT_ROOT, RESULTS_ROOT, DATASET, METHOD, TOTAL_EPOCHS, RECOVERY_EPOCHS,
#   PRUNE_START_EPOCH, LAMBDA, PRUNE_INTERVAL, EMA_ALPHA,
#   PER_DEVICE_BATCH, GRAD_ACCUM, DATE_TAG 를 env로 받음
#
# Usage (from sweep script):
#   bash "${RUNNER_LOCAL}" "${DROP_PCT}"

set -euo pipefail

# ── 경로 (env var 기반 — $0 경로 사용 안 함) ──────────────────────────────────
PROJECT_ROOT="${PROJECT_ROOT:-/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune}"
RESULTS_ROOT="${RESULTS_ROOT:-/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results}"

# ── 인자 ──────────────────────────────────────────────────────────────────────
DROP_PCT="${1:?DROP_PCT is required as \$1}"
PRUNE_TARGET=$(python3 -c "print(f'{int(\"${DROP_PCT}\")/100:.2f}')")

# ── 하이퍼파라미터 (sbatch_reg_prune_sweep.sh에서 env로 전달됨) ───────────────
DATASET="${DATASET:-medmcqa}"
METHOD="${METHOD:-A}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
RECOVERY_EPOCHS="${RECOVERY_EPOCHS:-3}"
PRUNE_START_EPOCH="${PRUNE_START_EPOCH:-4}"
LAMBDA="${LAMBDA:-1e-4}"
PRUNE_INTERVAL="${PRUNE_INTERVAL:-100}"
EMA_ALPHA="${EMA_ALPHA:-0.9}"
DATE_TAG="${DATE_TAG:-$(date +%m%d)}"
PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"

# ── Python ────────────────────────────────────────────────────────────────────
PYTHON="/opt/venv/bin/python"
NGPU="${SLURM_GPUS_ON_NODE:-4}"
MASTER_PORT="${MASTER_PORT:-29510}"

# ── precision 자동 감지 ───────────────────────────────────────────────────────
if "${PYTHON}" -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()" 2>/dev/null; then
    PRECISION_ARG="--bf16 true"
else
    PRECISION_ARG="--fp16 true"
fi

export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ── 경로 설정 ─────────────────────────────────────────────────────────────────
RUN_NAME="reg_prune_${DATASET}_method${METHOD}_p${DROP_PCT}pct_lam${LAMBDA}_${DATE_TAG}"
OUTPUT_DIR="${RESULTS_ROOT}/output/reg_prune/${RUN_NAME}"
LOG_DIR="${RESULTS_ROOT}/logs/reg_prune/${RUN_NAME}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

echo "=========================================="
echo "  Reg-Prune Experiment"
echo "  dataset         : ${DATASET}"
echo "  method          : ${METHOD}"
echo "  drop_pct        : ${DROP_PCT}%  (prune_target=${PRUNE_TARGET})"
echo "  total_epochs    : ${TOTAL_EPOCHS}"
echo "  recovery_epochs : ${RECOVERY_EPOCHS}"
echo "  prune_start     : epoch ${PRUNE_START_EPOCH} (Method A only)"
echo "  lambda_l1       : ${LAMBDA}"
echo "  prune_interval  : ${PRUNE_INTERVAL} steps"
echo "  GPUs            : ${NGPU}"
echo "  output          : ${OUTPUT_DIR}"
echo "  logs            : ${LOG_DIR}"
echo "=========================================="

"${PYTHON}" -m torch.distributed.run \
    --nproc_per_node="${NGPU}" \
    --master_port="${MASTER_PORT}" \
    "${PROJECT_ROOT}/train/train_reg_prune.py" \
    --dataset "${DATASET}" \
    --model_name_or_path "${PROJECT_ROOT}/models/Llama-3.2-1B" \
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
    --save_total_limit 1 \
    --load_best_model_at_end true \
    --metric_for_best_model eval_loss \
    --greater_is_better false \
    --max_length 512 \
    --ddp_find_unused_parameters false \
    --report_to none \
    2>&1 | tee "${LOG_DIR}/train.log"

echo ""
echo "=========================================="
echo "  완료: ${RUN_NAME}"
echo "=========================================="
