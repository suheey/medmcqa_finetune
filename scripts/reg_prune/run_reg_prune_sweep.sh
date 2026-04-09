#!/bin/bash
# run_reg_prune_sweep.sh — 로컬 서버에서 Reg-Prune sweep 실행
#
# Usage:
#   # Method A, medmcqa 전체 sweep
#   bash scripts/reg_prune/run_reg_prune_sweep.sh medmcqa A
#
#   # Method B, piqa, 일부 ratio만
#   DROP_RATIOS="50 60 70" bash scripts/reg_prune/run_reg_prune_sweep.sh piqa B
#
#   # λ 바꾸기
#   LAMBDA=1e-3 bash scripts/reg_prune/run_reg_prune_sweep.sh medmcqa A

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

DATASET="${1:-medmcqa}"
METHOD="${2:-A}"
DROP_RATIOS="${DROP_RATIOS:-5 10 20 30 40 50 60 70 80 90}"

TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
RECOVERY_EPOCHS="${RECOVERY_EPOCHS:-3}"
PRUNE_START_EPOCH="${PRUNE_START_EPOCH:-4}"
LAMBDA="${LAMBDA:-1e-4}"
PRUNE_INTERVAL="${PRUNE_INTERVAL:-100}"
EMA_ALPHA="${EMA_ALPHA:-0.9}"
SCORING_METHOD="${SCORING_METHOD:-act}"
SCAN_METHOD="${SCAN_METHOD:-none}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
SCAN_N_BATCHES="${SCAN_N_BATCHES:-8}"
SCAN3_FRACTION="${SCAN3_FRACTION:-0.15}"
DATE_TAG="${DATE_TAG:-$(date +%m%d)}"
MODEL_PATH="${PROJECT_DIR}/models/Llama-3.2-1B"

if   [ -x "/opt/venv/bin/python" ];              then PYTHON="/opt/venv/bin/python"
elif [ -x "${HOME}/venvs/medtrain/bin/python" ]; then PYTHON="${HOME}/venvs/medtrain/bin/python"
else                                                  PYTHON="python3"
fi

NGPU="${NGPU:-$(${PYTHON} -c "import torch; print(torch.cuda.device_count())")}"
MASTER_PORT="${MASTER_PORT:-29510}"

if "${PYTHON}" -c "import torch; assert torch.cuda.is_bf16_supported()" 2>/dev/null; then
    PRECISION_ARG="--bf16 true"
else
    PRECISION_ARG="--fp16 true"
fi

if [ "${DATASET}" = "medmcqa" ]; then
    PER_DEVICE_BATCH=4; GRAD_ACCUM=4
else
    PER_DEVICE_BATCH=8; GRAD_ACCUM=2
fi

export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ── sweep 전체 로그 (terminal 출력 그대로 파일에도 저장) ──────────────────────
SWEEP_LOG_DIR="${PROJECT_DIR}/logs/reg_prune/${DATASET}/method${METHOD}"
mkdir -p "${SWEEP_LOG_DIR}"
SWEEP_LOG="${SWEEP_LOG_DIR}/sweep_lam${LAMBDA}_sc${SCORING_METHOD}_sm${SCAN_METHOD}_lr${LEARNING_RATE}_${DATE_TAG}.log"
exec > >(tee "${SWEEP_LOG}") 2>&1
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Sweep log: ${SWEEP_LOG}"

echo "=========================================="
echo "  Reg-Prune SWEEP (Local)"
echo "  dataset       : ${DATASET}"
echo "  method        : ${METHOD}"
echo "  scoring       : ${SCORING_METHOD}"
echo "  scan          : ${SCAN_METHOD}"
echo "  drop_ratios   : ${DROP_RATIOS}"
echo "  GPUs          : ${NGPU}"
echo "=========================================="

SKIPPED=(); DONE=(); FAILED=()

for DROP_PCT in ${DROP_RATIOS}; do
    PRUNE_TARGET=$(${PYTHON} -c "print(f'{${DROP_PCT}/100:.2f}')")
    RUN_SUBDIR="p${DROP_PCT}pct_lr${LEARNING_RATE}_${DATE_TAG}"
    OUTPUT_DIR="${PROJECT_DIR}/output/reg_prune/${DATASET}/method${METHOD}/lam${LAMBDA}/sc${SCORING_METHOD}/sm${SCAN_METHOD}/${RUN_SUBDIR}"
    LOG_DIR="${PROJECT_DIR}/logs/reg_prune/${DATASET}/method${METHOD}/lam${LAMBDA}/sc${SCORING_METHOD}/sm${SCAN_METHOD}/${RUN_SUBDIR}"

    echo ""
    echo "------------------------------------------"
    echo "  Drop ${DROP_PCT}%  →  ${OUTPUT_DIR}"
    echo "------------------------------------------"

    # 날짜 무관하게 같은 config+drop의 완료된 실험 탐색
    SCAN_DIR="${PROJECT_DIR}/output/reg_prune/${DATASET}/method${METHOD}/lam${LAMBDA}/sc${SCORING_METHOD}/sm${SCAN_METHOD}"
    EXISTING_CSV=$(find "${SCAN_DIR}" -maxdepth 3 -name "eval_metrics.csv" \
        -path "*/p${DROP_PCT}pct_lr${LEARNING_RATE}_*" 2>/dev/null | head -1)
    if [ -n "${EXISTING_CSV}" ] && [ "$(wc -l < "${EXISTING_CSV}")" -gt 1 ]; then
        echo "  [SKIP] 이미 완료됨: ${EXISTING_CSV}"
        SKIPPED+=("${DROP_PCT}%")
        continue
    fi

    mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

    if ${PYTHON} -m torch.distributed.run \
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
        --scoring_method "${SCORING_METHOD}" \
        --scan_method "${SCAN_METHOD}" \
        --scan_n_batches "${SCAN_N_BATCHES}" \
        --scan3_fraction "${SCAN3_FRACTION}" \
        --output_dir "${OUTPUT_DIR}" \
        --num_train_epochs "${TOTAL_EPOCHS}" \
        --per_device_train_batch_size "${PER_DEVICE_BATCH}" \
        --per_device_eval_batch_size "${PER_DEVICE_BATCH}" \
        --gradient_accumulation_steps "${GRAD_ACCUM}" \
        --learning_rate "${LEARNING_RATE}" \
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
        2>&1 | tee "${LOG_DIR}/train.log"; then
        echo "  [DONE] ${DROP_PCT}%"
        DONE+=("${DROP_PCT}%")
    else
        echo "  [FAIL] ${DROP_PCT}%"
        FAILED+=("${DROP_PCT}%")
    fi
done

echo ""
echo "=========================================="
echo "  SWEEP 완료: ${DATASET} Method ${METHOD}"
echo "  완료 : ${DONE[*]:-없음}"
echo "  스킵 : ${SKIPPED[*]:-없음}"
echo "  실패 : ${FAILED[*]:-없음}"
echo "=========================================="
