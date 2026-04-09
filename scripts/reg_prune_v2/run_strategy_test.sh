#!/bin/bash
# run_strategy_test.sh — MB/5e-3/layer_norm/scan2 기준 전략별 테스트
#
# Usage:
#   # 전략 1 테스트 (plateau_epochs=1)
#   STRATEGY=s1_plateau bash scripts/reg_prune_v2/run_strategy_test.sh
#
#   # 전략 2 테스트 (recovery LR reset)
#   STRATEGY=s2_rec_lr bash scripts/reg_prune_v2/run_strategy_test.sh
#
#   # drop rate 지정 (기본: 50 70)
#   DROP_RATIOS="30 50 70" STRATEGY=s1_plateau bash scripts/reg_prune_v2/run_strategy_test.sh
#
# 전략 목록:
#   baseline        — 기존 방식 그대로 (비교용)
#   s1_plateau      — --plateau_epochs 1
#   s2_rec_lr       — --recovery_lr_ratio 0.3
#   s3_rescale      — --rescale_at_recovery
#   s4_taper        — --reg_taper_epochs 1
#   s5_concave      — --prune_schedule concave
#   s6_lam_warmup   — --lambda_warmup
#   s7_soft_steps   — --soft_mode soft_steps --soft_prune_steps 50
#   s8_score_temp   — --soft_mode score_temp --score_temp 0.05
#   s9_ema_gate     — --soft_mode ema_gate
#   s10_natural     — --soft_mode natural --natural_patience 20

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# ── 고정 config: MB/5e-3/layer_norm/scan2 ────────────────────────────────────
DATASET="${DATASET:-piqa}"
METHOD="B"
LAMBDA="5e-3"
SCORING_METHOD="layer_norm"
SCAN_METHOD="scan2"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
DROP_RATIOS="${DROP_RATIOS:-50 70}"

TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
RECOVERY_EPOCHS="${RECOVERY_EPOCHS:-3}"
PRUNE_START_EPOCH="${PRUNE_START_EPOCH:-4}"
PRUNE_INTERVAL="${PRUNE_INTERVAL:-100}"
EMA_ALPHA="${EMA_ALPHA:-0.9}"
SCAN_N_BATCHES="${SCAN_N_BATCHES:-8}"

STRATEGY="${STRATEGY:-baseline}"
DATE_TAG="${DATE_TAG:-$(date +%m%d)}"
MODEL_PATH="${PROJECT_DIR}/models/Llama-3.2-1B"

# ── 전략별 추가 args ──────────────────────────────────────────────────────────
case "${STRATEGY}" in
    baseline)       EXTRA_ARGS="" ;;
    s1_plateau)     EXTRA_ARGS="--plateau_epochs 1" ;;
    s2_rec_lr)      EXTRA_ARGS="--recovery_lr_ratio 0.3" ;;
    s3_rescale)     EXTRA_ARGS="--rescale_at_recovery true" ;;
    s4_taper)       EXTRA_ARGS="--reg_taper_epochs 1" ;;
    s5_concave)     EXTRA_ARGS="--prune_schedule concave" ;;
    s6_lam_warmup)  EXTRA_ARGS="--lambda_warmup true" ;;
    s7_soft_steps)  EXTRA_ARGS="--soft_mode soft_steps --soft_prune_steps 50" ;;
    s8_score_temp)  EXTRA_ARGS="--soft_mode score_temp --score_temp 0.05 --check_interval 20" ;;
    s9_ema_gate)    EXTRA_ARGS="--soft_mode ema_gate --ema_gate_thresh 0.05 --check_interval 20" ;;
    s10_natural)    EXTRA_ARGS="--soft_mode natural --natural_patience 20 --natural_low_pct 20.0 --check_interval 20" ;;
    *)
        echo "[ERROR] 알 수 없는 STRATEGY: ${STRATEGY}"
        echo "사용 가능: baseline s1_plateau s2_rec_lr s3_rescale s4_taper s5_concave s6_lam_warmup s7_soft_steps s8_score_temp s9_ema_gate s10_natural"
        exit 1
        ;;
esac

if   [ -x "/opt/venv/bin/python" ];              then PYTHON="/opt/venv/bin/python"
elif [ -x "${HOME}/venvs/medtrain/bin/python" ]; then PYTHON="${HOME}/venvs/medtrain/bin/python"
else                                                  PYTHON="python3"
fi

NGPU="${NGPU:-$(${PYTHON} -c "import torch; print(torch.cuda.device_count())")}"
MASTER_PORT="${MASTER_PORT:-29530}"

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

# sweep 로그
SWEEP_LOG_DIR="${PROJECT_DIR}/logs/reg_prune_v2/${DATASET}/method${METHOD}/lam${LAMBDA}/sc${SCORING_METHOD}/sm${SCAN_METHOD}"
mkdir -p "${SWEEP_LOG_DIR}"
SWEEP_LOG="${SWEEP_LOG_DIR}/${STRATEGY}_lr${LEARNING_RATE}_${DATE_TAG}.log"
exec > >(tee "${SWEEP_LOG}") 2>&1
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Strategy=${STRATEGY}  drops=${DROP_RATIOS}"

echo "=========================================="
echo "  RegPrune v2 — 전략 테스트"
echo "  strategy   : ${STRATEGY}"
echo "  extra_args : ${EXTRA_ARGS:-없음}"
echo "  drop_ratios: ${DROP_RATIOS}"
echo "  GPUs       : ${NGPU}"
echo "=========================================="

SKIPPED=(); DONE=(); FAILED=()

for DROP_PCT in ${DROP_RATIOS}; do
    PRUNE_TARGET=$(${PYTHON} -c "print(f'{${DROP_PCT}/100:.2f}')")
    RUN_SUBDIR="p${DROP_PCT}pct_lr${LEARNING_RATE}_${DATE_TAG}"
    OUTPUT_DIR="${PROJECT_DIR}/output/reg_prune_v2/${DATASET}/method${METHOD}/lam${LAMBDA}/sc${SCORING_METHOD}/sm${SCAN_METHOD}/${STRATEGY}/${RUN_SUBDIR}"
    LOG_DIR="${PROJECT_DIR}/logs/reg_prune_v2/${DATASET}/method${METHOD}/lam${LAMBDA}/sc${SCORING_METHOD}/sm${SCAN_METHOD}/${STRATEGY}/${RUN_SUBDIR}"

    echo ""
    echo "  Drop ${DROP_PCT}%  →  ${OUTPUT_DIR}"

    SCAN_DIR="${PROJECT_DIR}/output/reg_prune_v2/${DATASET}/method${METHOD}/lam${LAMBDA}/sc${SCORING_METHOD}/sm${SCAN_METHOD}/${STRATEGY}"
    EXISTING=$(find "${SCAN_DIR}" -maxdepth 3 -name "eval_metrics.csv" \
        -path "*/p${DROP_PCT}pct_lr${LEARNING_RATE}_*" 2>/dev/null | head -1 || true)
    if [ -n "${EXISTING}" ] && [ "$(wc -l < "${EXISTING}")" -gt 1 ]; then
        echo "  [SKIP] 이미 완료됨: ${EXISTING}"
        SKIPPED+=("${DROP_PCT}%"); continue
    fi

    mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

    # shellcheck disable=SC2086
    if ${PYTHON} -m torch.distributed.run \
        --nproc_per_node="${NGPU}" \
        --master_port="${MASTER_PORT}" \
        "${PROJECT_DIR}/train/train_reg_prune_v2.py" \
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
        ${EXTRA_ARGS} \
        2>&1 | tee "${LOG_DIR}/train.log"; then
        echo "  [DONE] ${DROP_PCT}%"
        DONE+=("${DROP_PCT}%")
    else
        echo "  [FAIL] ${DROP_PCT}%"
        FAILED+=("${DROP_PCT}%")
    fi
done

echo ""
echo "  완료: ${DONE[*]:-없음}  스킵: ${SKIPPED[*]:-없음}  실패: ${FAILED[*]:-없음}"
