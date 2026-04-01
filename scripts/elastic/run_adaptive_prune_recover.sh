#!/bin/bash
# run_adaptive_prune_recover.sh — Adaptive Activation Pruning + Recovery Fine-Tuning
#
# Early layers (L0-L3)  : 3x more aggressive drop  (MLP barely used)
# Mid   layers (L4-L9)  : 1.5x moderate drop
# Late  layers (L10-L15): 0.35x conservative drop  (domain knowledge stored here)
#
# Usage:
#   bash scripts/run_adaptive_prune_recover.sh <dataset> <drop_pct> <recover_epochs> [date_tag] [base_model]
#
#   dataset        : piqa | lex_glue | medmcqa
#   drop_pct       : 전체 평균 drop 비율 (1 / 5 / 10 / 15 / 20)
#   recover_epochs : pruning 후 recovery 학습 에폭 수
#   date_tag       : 폴더 suffix (기본값: mmdd)
#   base_model     : pruning 기준 모델 경로 (기본값: Llama-3.2-1B pretrained)

set -euo pipefail
umask 000  # 이후 생성되는 모든 파일/디렉토리 권한을 777로

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# PROJECT_DIR: 환경변수로 받으면 우선 사용 (/tmp 복사 실행 시 경로 깨짐 방지)
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
RESULTS_DIR="${RESULTS_DIR:-/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results}"

if [ -z "${PYTHON:-}" ]; then
    if   [ -x "/opt/venv/bin/python" ]; then PYTHON="/opt/venv/bin/python"
    elif [ -x "${HOME}/venvs/medtrain/bin/python" ]; then PYTHON="${HOME}/venvs/medtrain/bin/python"
    else PYTHON="python3"; fi
fi

DATASET="${1:-piqa}"
DROP_PCT="${2:-10}"
RECOVER_EPOCHS="${3:-3}"
DATE_TAG="${4:-$(date +%m%d)}"
BASE_MODEL="${5:-${PROJECT_DIR}/models/Llama-3.2-1B}"
# ADAPTIVE_METHOD: heuristic(기본) | median | top10 | alive
ADAPTIVE_METHOD="${ADAPTIVE_METHOD:-heuristic}"
# TARGET_ACTUAL_COMPRESSION: 실제 뉴런 drop % 목표 (예: 60,70,80,90)
# 지정 시 --target_actual_compression 으로 activation_prune.py 에 전달
TARGET_ACTUAL_COMPRESSION="${TARGET_ACTUAL_COMPRESSION:-}"
# MODEL_SIZE: 경로 구분용 (1b/3b/8b). 기본 1b (레거시 호환)
MODEL_SIZE="${MODEL_SIZE:-1b}"

KEEP_RATIO=$(python3 -c "print(f'{(100-int(${DROP_PCT}))/100:.2f}')")
N_SAMPLES="${N_SAMPLES:-500}"

NGPU="${NGPU:-${SLURM_GPUS_ON_NODE:-$(${PYTHON} -c "import torch; print(torch.cuda.device_count())")}}"
PER_DEVICE_BATCH="${BATCH_SIZE:-8}"
GRAD_ACCUM="${ACCUM_STEPS:-2}"
if [ "${DATASET}" = "medmcqa" ]; then
    PER_DEVICE_BATCH=$(( PER_DEVICE_BATCH / 2 < 1 ? 1 : PER_DEVICE_BATCH / 2 ))
    GRAD_ACCUM=$(( GRAD_ACCUM * 2 ))
fi

# 경로: model 크기를 포함해 1b/3b/8b 결과 구분
# 레거시(1b): method/{method}/{dataset}/drop...  (기존 1b 결과 호환)
# 신규(3b+): method/{method}/{model}/{dataset}/drop...
if [ "${MODEL_SIZE}" = "1b" ]; then
    PRUNE_DIR="${RESULTS_DIR}/output/elastic/method/${ADAPTIVE_METHOD}/${DATASET}/drop${DROP_PCT}pct_${DATE_TAG}"
    RECOVER_DIR="${RESULTS_DIR}/output/elastic/method/${ADAPTIVE_METHOD}/${DATASET}/drop${DROP_PCT}pct_${DATE_TAG}/recover_ep${RECOVER_EPOCHS}"
    LOG_DIR="${RESULTS_DIR}/logs/elastic/method/${ADAPTIVE_METHOD}/${DATASET}"
else
    PRUNE_DIR="${RESULTS_DIR}/output/elastic/method/${ADAPTIVE_METHOD}/${MODEL_SIZE}/${DATASET}/drop${DROP_PCT}pct_${DATE_TAG}"
    RECOVER_DIR="${RESULTS_DIR}/output/elastic/method/${ADAPTIVE_METHOD}/${MODEL_SIZE}/${DATASET}/drop${DROP_PCT}pct_${DATE_TAG}/recover_ep${RECOVER_EPOCHS}"
    LOG_DIR="${RESULTS_DIR}/logs/elastic/method/${ADAPTIVE_METHOD}/${MODEL_SIZE}/${DATASET}"
fi
mkdir -p "${PRUNE_DIR}" "${RECOVER_DIR}" "${LOG_DIR}"

echo "=================================================="
echo "  Adaptive Activation Prune + Recovery Fine-Tuning"
echo "  dataset        : ${DATASET}"
echo "  global_drop    : ${DROP_PCT}%  (keep avg ~${KEEP_RATIO})"
echo "  base_model     : ${BASE_MODEL}"
echo "  recover_epochs : ${RECOVER_EPOCHS}"
echo "  prune_dir      : ${PRUNE_DIR}"
echo "  recover_dir    : ${RECOVER_DIR}"
echo "  GPUs           : ${NGPU}"
echo "  adaptive_method: ${ADAPTIVE_METHOD}"
echo "=================================================="

export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DISABLED=true
MASTER_PORT="${MASTER_PORT:-29521}"

# ── Step 1: Adaptive Activation Pruning ───────────────────────────────────────
echo ""
echo "[Step 1/3] Adaptive activation-based pruning (global drop ${DROP_PCT}%, method=${ADAPTIVE_METHOD})..."
# suffix 처리: _rev = layer weight 반전 (late layer 더 많이 drop)
REVERSE_FLAG=""
STRIPPED="${ADAPTIVE_METHOD}"

if [[ "${STRIPPED}" == *_rev ]]; then
    STRIPPED="${STRIPPED%_rev}"
    REVERSE_FLAG="--reverse_weights"
fi
BASE_METHOD="${STRIPPED}"

POSITION_METHODS="sigmoid_mono gaussian_end gaussian_3q gaussian_mid step_late pos_grad"
if [ "${BASE_METHOD}" = "heuristic" ]; then
    ADAPTIVE_FLAG="--adaptive ${REVERSE_FLAG}"
elif echo "${POSITION_METHODS}" | grep -qw "${BASE_METHOD}"; then
    ADAPTIVE_FLAG="--position_method ${BASE_METHOD} ${REVERSE_FLAG}"
else
    ADAPTIVE_FLAG="--adaptive_method ${BASE_METHOD} ${REVERSE_FLAG}"
fi

# --target_actual_compression 플래그 구성
TARGET_FLAG=""
MIN_KEEP_FLAG=""
if [ -n "${TARGET_ACTUAL_COMPRESSION}" ]; then
    TARGET_FLAG="--target_actual_compression ${TARGET_ACTUAL_COMPRESSION}"
    MIN_KEEP_FLAG="--min_keep_ratio 0.01"
fi

"${PYTHON}" "${PROJECT_DIR}/elastic/activation_prune.py" \
    --model_path   "${BASE_MODEL}" \
    --dataset      "${DATASET}" \
    --keep_ratio   "${KEEP_RATIO}" \
    --n_samples    "${N_SAMPLES}" \
    --output_dir   "${PRUNE_DIR}" \
    --eval_samples 300 \
    ${ADAPTIVE_FLAG} \
    ${TARGET_FLAG} \
    ${MIN_KEEP_FLAG} \
    2>&1 | tee "${LOG_DIR}/prune_drop${DROP_PCT}pct_${DATE_TAG}.log"

PRUNED_MODEL="${PRUNE_DIR}/pruned_model"
echo ""
echo "  Pruned model: ${PRUNED_MODEL}"

# ── Step 1b: Pruning 결과 시각화 ─────────────────────────────────────────────
echo ""
echo "[Step 1b/3] Generating pruning plots..."
"${PYTHON}" "${PROJECT_DIR}/viz/visualize_adaptive_prune.py" \
    --prune_dir   "${PRUNE_DIR}" \
    --global_drop "${DROP_PCT}" \
    --method      "${ADAPTIVE_METHOD}" \
    --dataset     "${DATASET}" \
    2>&1 | tee -a "${LOG_DIR}/prune_drop${DROP_PCT}pct_${DATE_TAG}.log" || true

# ── Step 2: Recovery Fine-Tuning ──────────────────────────────────────────────
echo ""
echo "[Step 2/3] Recovery fine-tuning (${RECOVER_EPOCHS} epochs, lr=1e-5)..."

CC_MAJOR=$("${PYTHON}" -c "import torch; print(torch.cuda.get_device_properties(0).major)" 2>/dev/null || echo 0)
if [ "${CC_MAJOR}" -ge 8 ]; then PRECISION_ARG="--bf16 true"
else                              PRECISION_ARG="--fp16 true"
fi

"${PYTHON}" -m torch.distributed.run \
    --nproc_per_node="${NGPU}" \
    --master_port="${MASTER_PORT}" \
    "${PROJECT_DIR}/train/train_full_mc.py" \
    --dataset                    "${DATASET}" \
    --model_name_or_path         "${PRUNED_MODEL}" \
    --output_dir                 "${RECOVER_DIR}" \
    --num_train_epochs           "${RECOVER_EPOCHS}" \
    --per_device_train_batch_size "${PER_DEVICE_BATCH}" \
    --per_device_eval_batch_size  "${PER_DEVICE_BATCH}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --learning_rate              1e-5 \
    --lr_scheduler_type          cosine \
    --warmup_ratio               0.05 \
    ${PRECISION_ARG} \
    --optim                      adamw_torch \
    --logging_steps              10 \
    --eval_strategy              epoch \
    --save_strategy              epoch \
    --save_total_limit           2 \
    --max_length                 512 \
    --ddp_find_unused_parameters false \
    --report_to                  none \
    --logging_dir                "${LOG_DIR}" \
    2>&1 | tee "${LOG_DIR}/recover_drop${DROP_PCT}pct_ep${RECOVER_EPOCHS}_${DATE_TAG}.log"

# ── Step 3: Final Evaluation ──────────────────────────────────────────────────
echo ""
echo "[Step 3/3] Final evaluation..."
EVAL_LOG="${RECOVER_DIR}/eval_final.log"

"${PYTHON}" "${PROJECT_DIR}/eval/eval_mc.py" \
    --dataset  "${DATASET}" \
    --model    "${RECOVER_DIR}" \
    2>&1 | tee "${EVAL_LOG}"

ACC=$(grep "Accuracy" "${EVAL_LOG}" | tail -1 | awk '{print $NF}')
PRUNE_ACC=$(grep "Accuracy" "${PRUNE_DIR}/eval_result.json" 2>/dev/null | head -1 | grep -oP '[0-9.]+' | head -1 || echo "N/A")

echo ""
echo "=================================================="
echo "  Summary: ${DATASET} adaptive_drop=${DROP_PCT}%"
echo "  Before pruning (base)  : ~79%"
echo "  After pruning (no FT)  : ${PRUNE_ACC}%"
echo "  After recovery (${RECOVER_EPOCHS} ep): ${ACC}"
echo "  Recover dir: ${RECOVER_DIR}"
echo "=================================================="