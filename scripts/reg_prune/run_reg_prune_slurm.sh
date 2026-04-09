#!/bin/bash
# run_reg_prune_slurm.sh — sbatch_reg_prune_sweep.sh 에서 호출되는 runner
# 위치 인자: $1 = DROP_PCT (정수, 예: 50)
# 환경변수: PROJECT_ROOT, RESULTS_ROOT, DATASET, METHOD,
#           TOTAL_EPOCHS, RECOVERY_EPOCHS, PRUNE_START_EPOCH,
#           LAMBDA, PRUNE_INTERVAL, EMA_ALPHA,
#           PER_DEVICE_BATCH, GRAD_ACCUM, DATE_TAG

set -e

DROP_PCT="$1"
PYTHON="/opt/venv/bin/python"
NGPU="${SLURM_GPUS_ON_NODE:-4}"
MASTER_PORT="${MASTER_PORT:-29510}"

if "${PYTHON}" -c "import torch; assert torch.cuda.is_bf16_supported()" 2>/dev/null; then
    PRECISION_ARG="--bf16 true"
else
    PRECISION_ARG="--fp16 true"
fi

PRUNE_TARGET=$(${PYTHON} -c "print(f'{${DROP_PCT}/100:.2f}')")

MODEL_PATH="${PROJECT_ROOT}/models/Llama-3.2-1B"
RUN_NAME="reg_prune_${DATASET}_method${METHOD}_p${DROP_PCT}pct_lam${LAMBDA}_${DATE_TAG}"
OUTPUT_DIR="${RESULTS_ROOT}/output/reg_prune/${RUN_NAME}"
LOG_DIR="${RESULTS_ROOT}/logs/reg_prune/${RUN_NAME}"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
chmod -R 777 "${OUTPUT_DIR}" "${LOG_DIR}" 2>/dev/null || true

echo "  [RUN] Drop=${DROP_PCT}%  prune_target=${PRUNE_TARGET}  method=${METHOD}"
echo "  output : ${OUTPUT_DIR}"
echo "  log    : ${LOG_DIR}"

TRAIN_LOCAL="/tmp/train_reg_prune_$$.py"
cp "${PROJECT_ROOT}/train/train_reg_prune.py" "${TRAIN_LOCAL}"

${PYTHON} -m torch.distributed.run \
    --nproc_per_node="${NGPU}" \
    --master_port="${MASTER_PORT}" \
    "${TRAIN_LOCAL}" \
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
    --save_total_limit 2 \
    --max_length 512 \
    --ddp_find_unused_parameters false \
    --report_to none \
    2>&1 | tee "${LOG_DIR}/train.log"

rm -f "${TRAIN_LOCAL}"
echo "  [DONE] Drop ${DROP_PCT}% 완료"
