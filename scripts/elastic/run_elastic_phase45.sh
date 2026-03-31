#!/bin/bash
# run_elastic_phase45.sh — Phase 4: MLP + Attention Head 동시 Masking
#
# Phase 2/3의 MLP masking에 더해 Attention Head mask를 추가합니다.
# (--with_attn_mask 플래그 활성화)
#
# Usage:
#   bash scripts/run_elastic_phase45.sh <dataset> [lambda_l1] [hard_threshold] [date_tag]
#
# Examples:
#   bash scripts/run_elastic_phase45.sh medmcqa 0.01 0.0 0326
#   bash scripts/run_elastic_phase45.sh medmcqa 0.01 0.05 0326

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

DATASET="${1:-medmcqa}"
LAMBDA="${2:-0.01}"
HARD_THRESHOLD="${3:-0.0}"
DATE_TAG="${4:-$(date +%m%d)}"

MODEL_PATH="${PROJECT_DIR}/models/Llama-3.2-1B"
MODEL_SIZE="1b"

PER_DEVICE_BATCH="${BATCH_SIZE:-8}"
GRAD_ACCUM="${ACCUM_STEPS:-2}"
if [ "${DATASET}" = "medmcqa" ]; then
    PER_DEVICE_BATCH=$(( PER_DEVICE_BATCH / 2 < 1 ? 1 : PER_DEVICE_BATCH / 2 ))
    GRAD_ACCUM=$(( GRAD_ACCUM * 2 ))
fi
NGPU="${NGPU:-${SLURM_GPUS_ON_NODE:-$(${PYTHON} -c "import torch; print(torch.cuda.device_count())")}}"

OUTPUT_DIR="${RESULTS_DIR}/output/elastic/phase4/${MODEL_SIZE}/${DATASET}/output_elastic_${DATASET}_${MODEL_SIZE}_mlp+attn_l${LAMBDA}_ht${HARD_THRESHOLD}_${DATE_TAG}"
LOG_DIR="${RESULTS_DIR}/logs/elastic/phase4/${MODEL_SIZE}/${DATASET}/logs_elastic_${DATASET}_${MODEL_SIZE}_mlp+attn_l${LAMBDA}_ht${HARD_THRESHOLD}_${DATE_TAG}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

echo "=========================================="
echo "  Phase 4: MLP + Attention Head Masking"
echo "  dataset  : ${DATASET}"
echo "  lambda_l1: ${LAMBDA}"
echo "  hard_thr : ${HARD_THRESHOLD}"
echo "  output   : ${OUTPUT_DIR}"
echo "  GPUs     : ${NGPU}"
echo "=========================================="

export HF_HOME="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DISABLED=true

CC_MAJOR=$("${PYTHON}" -c "import torch; print(torch.cuda.get_device_properties(0).major)" 2>/dev/null || echo 0)
if [ "${CC_MAJOR}" -ge 8 ]; then PRECISION_ARG="--bf16 true"
else                              PRECISION_ARG="--fp16 true"
fi

MASTER_PORT="${MASTER_PORT:-29511}"

"${PYTHON}" -m torch.distributed.run \
    --nproc_per_node="${NGPU}" \
    --master_port="${MASTER_PORT}" \
    "${PROJECT_DIR}/train/train_elastic_mlp.py" \
    --dataset                "${DATASET}" \
    --model_name_or_path     "${MODEL_PATH}" \
    --output_dir             "${OUTPUT_DIR}" \
    --num_train_epochs       3 \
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
    --with_attn_mask \
    --mask_log_steps         50 \
    --eval_acc_samples       400 \
    2>&1 | tee "${LOG_DIR}/train.log"

echo ""
echo "Phase 4 학습 완료! 결과: ${OUTPUT_DIR}"

"${PYTHON}" "${PROJECT_DIR}/viz/visualize_elastic.py" \
    --phase24_dir "${OUTPUT_DIR}" \
    --output_dir  "${OUTPUT_DIR}/elastic_plots" \
    2>&1 | tee -a "${LOG_DIR}/train.log" \
    || echo "[warn] 시각화 실패"
