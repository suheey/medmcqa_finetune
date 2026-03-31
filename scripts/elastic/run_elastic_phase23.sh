#!/bin/bash
# run_elastic_phase23.sh — Phase 2 (Soft Masking) / Phase 3 (Hard Masking) 학습
#
# Phase 2: L1 penalty 로 불필요한 MLP 차원을 서서히 0으로 유도
# Phase 3: 추가로 threshold 이하 mask → 0 강제 고정 (--hard_threshold > 0)
#
# Usage:
#   bash scripts/run_elastic_phase23.sh <dataset> [lambda_l1] [hard_threshold] [date_tag]
#
#   dataset       : piqa | lex_glue | medmcqa
#   lambda_l1     : L1 penalty 강도 (기본값 0.01)
#                   작게(0.001): 부드럽게, 크게(0.1): 공격적 sparsity
#   hard_threshold: Phase 3 임계값 (0.0 = Phase 2 soft only)
#   date_tag      : 폴더 suffix
#
# Examples:
#   # Phase 2: Soft masking (λ=0.01)
#   bash scripts/run_elastic_phase23.sh medmcqa 0.01 0.0 0326
#
#   # Phase 3: Hard masking (λ=0.01, threshold=0.05)
#   bash scripts/run_elastic_phase23.sh medmcqa 0.01 0.05 0326
#
#   # λ 비교 실험
#   for lam in 0.001 0.01 0.05; do
#     bash scripts/run_elastic_phase23.sh medmcqa $lam 0.0 0326
#   done

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results}"

if [ -z "${PYTHON:-}" ]; then
    if   [ -x "/opt/venv/bin/python" ];                then PYTHON="/opt/venv/bin/python"
    elif [ -x "${HOME}/venvs/medtrain/bin/python" ];   then PYTHON="${HOME}/venvs/medtrain/bin/python"
    else                                                    PYTHON="python3"
    fi
fi

# ── 인자 ──────────────────────────────────────────────────────────────────────
DATASET="${1:-medmcqa}"
LAMBDA="${2:-0.01}"
HARD_THRESHOLD="${3:-0.0}"
DATE_TAG="${4:-$(date +%m%d)}"
MASK_LR="${MASK_LR:-0.001}"   # proximal gradient shrinkage per step (0=off)

# 모델 설정 (1b 고정)
MODEL_SIZE="1b"
MODEL_PATH="${PROJECT_DIR}/models/Llama-3.2-1B"

# Phase 2 vs Phase 3 판별
if (( $(python3 -c "print(1 if float('${HARD_THRESHOLD}') > 0 else 0)") )); then
    PHASE_TAG="phase3"
    PHASE_DESC="Hard Masking (threshold=${HARD_THRESHOLD})"
else
    PHASE_TAG="phase2"
    PHASE_DESC="Soft Masking"
fi

# 배치 / gradient accum (1B full FT 기준)
PER_DEVICE_BATCH="${BATCH_SIZE:-8}"
GRAD_ACCUM="${ACCUM_STEPS:-2}"

# medmcqa 배치 절반
if [ "${DATASET}" = "medmcqa" ]; then
    PER_DEVICE_BATCH=$(( PER_DEVICE_BATCH / 2 < 1 ? 1 : PER_DEVICE_BATCH / 2 ))
    GRAD_ACCUM=$(( GRAD_ACCUM * 2 ))
fi

NGPU="${NGPU:-${SLURM_GPUS_ON_NODE:-$(${PYTHON} -c "import torch; print(torch.cuda.device_count())")}}"

OUTPUT_DIR="${RESULTS_DIR}/output/elastic/${PHASE_TAG}/${MODEL_SIZE}/${DATASET}/output_elastic_${DATASET}_${MODEL_SIZE}_l${LAMBDA}_ht${HARD_THRESHOLD}_${DATE_TAG}"
LOG_DIR="${RESULTS_DIR}/logs/elastic/${PHASE_TAG}/${MODEL_SIZE}/${DATASET}/logs_elastic_${DATASET}_${MODEL_SIZE}_l${LAMBDA}_ht${HARD_THRESHOLD}_${DATE_TAG}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

echo "=========================================="
echo "  Elastic Block-Pruning: ${PHASE_DESC}"
echo "  dataset  : ${DATASET}"
echo "  model    : ${MODEL_PATH}"
echo "  lambda_l1: ${LAMBDA}"
echo "  hard_thr : ${HARD_THRESHOLD}"
echo "  mask_lr  : ${MASK_LR}"
echo "  output   : ${OUTPUT_DIR}"
echo "  GPUs     : ${NGPU}"
echo "  batch    : ${PER_DEVICE_BATCH} x ${NGPU} (accum ${GRAD_ACCUM})"
echo "=========================================="

export HF_HOME="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DISABLED=true

# bf16 여부 판단
CC_MAJOR=$("${PYTHON}" -c "import torch; print(torch.cuda.get_device_properties(0).major)" 2>/dev/null || echo 0)
if [ "${CC_MAJOR}" -ge 8 ]; then PRECISION_ARG="--bf16 true"
else                              PRECISION_ARG="--fp16 true"
fi
echo "  precision: ${PRECISION_ARG}"

MASTER_PORT="${MASTER_PORT:-29510}"

"${PYTHON}" -m torch.distributed.run \
    --nproc_per_node="${NGPU}" \
    --master_port="${MASTER_PORT}" \
    "${PROJECT_DIR}/train/train_elastic_mlp.py" \
    --dataset                "${DATASET}" \
    --model_name_or_path     "${MODEL_PATH}" \
    --output_dir             "${OUTPUT_DIR}" \
    --num_train_epochs       "${NUM_EPOCHS:-3}" \
    --per_device_train_batch_size "${PER_DEVICE_BATCH}" \
    --per_device_eval_batch_size  "${PER_DEVICE_BATCH}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --learning_rate          2e-5 \
    --lr_scheduler_type      cosine \
    --warmup_ratio           0.03 \
    ${PRECISION_ARG} \
    --optim                  adamw_torch \
    --logging_steps          10 \
    --eval_strategy          epoch \
    --save_strategy          steps \
    --save_steps             500 \
    --save_total_limit       5 \
    --max_length             512 \
    --ddp_find_unused_parameters false \
    --report_to              none \
    --logging_dir            "${LOG_DIR}" \
    --lambda_l1              "${LAMBDA}" \
    --hard_threshold         "${HARD_THRESHOLD}" \
    --mask_lr                "${MASK_LR}" \
    --mask_log_steps         50 \
    --eval_acc_samples       400 \
    2>&1 | tee "${LOG_DIR}/train.log"

echo ""
echo "학습 완료! 결과: ${OUTPUT_DIR}"
echo "Mask 값  : ${OUTPUT_DIR}/elastic_metrics/mask_final.json"

# 시각화
echo ""
echo "Phase 2-4 시각화 생성 중..."
"${PYTHON}" "${PROJECT_DIR}/viz/visualize_elastic.py" \
    --phase24_dir "${OUTPUT_DIR}" \
    --output_dir  "${OUTPUT_DIR}/elastic_plots" \
    2>&1 | tee -a "${LOG_DIR}/train.log" \
    || echo "[warn] 시각화 실패"

echo ""
echo "다음: bash scripts/run_elastic_phase5.sh ${OUTPUT_DIR} [threshold] [date_tag]"
