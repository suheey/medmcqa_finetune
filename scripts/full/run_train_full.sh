#!/bin/bash
# run_train_full.sh — Full fine-tuning (LoRA 없음) 모델 선택 가능
#
# Usage:
#   bash run_train_full.sh 1b
#   bash run_train_full.sh 3b
#   bash run_train_full.sh 7b
#   CUDA_VISIBLE_DEVICES=0,1 NGPU=2 bash run_train_full.sh 3b

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON="${HOME}/venvs/medtrain/bin/python"
[ -x "${PYTHON}" ] || PYTHON="/opt/conda/envs/trimllm/bin/python"
[ -x "${PYTHON}" ] || PYTHON="/opt/venv/bin/python"

# ── 모델 선택 ──────────────────────────────────────────────────────────────────
MODEL_SIZE="${1:-7b}"

case "${MODEL_SIZE}" in
    1b)
        MODEL_PATH="${PROJECT_DIR}/models/Llama-3.2-1B"
        PER_DEVICE_BATCH=8
        GRAD_ACCUM=2
        ;;
    3b)
        MODEL_PATH="${PROJECT_DIR}/models/Llama-3.2-3B"
        PER_DEVICE_BATCH=4
        GRAD_ACCUM=4
        ;;
    7b)
        MODEL_PATH="${PROJECT_DIR}/models/llama-7b"
        PER_DEVICE_BATCH=2
        GRAD_ACCUM=8
        ;;
    *)
        echo "ERROR: 지원하지 않는 모델 크기 '${MODEL_SIZE}'. 1b / 3b / 7b 중 선택하세요."
        exit 1
        ;;
esac

# ── 출력/로그 경로 ────────────────────────────────────────────────────────────
OUTPUT_DIR="${PROJECT_DIR}/output_full_${MODEL_SIZE}"
LOG_DIR="${PROJECT_DIR}/logs_full_${MODEL_SIZE}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

# ── GPU 수 ───────────────────────────────────────────────────────────────────
NGPU="${NGPU:-$(${PYTHON} -c "import torch; print(torch.cuda.device_count())")}"

echo "=========================================="
echo "  MedMCQA Full Fine-Tuning"
echo "  model  : ${MODEL_PATH}"
echo "  output : ${OUTPUT_DIR}"
echo "  logs   : ${LOG_DIR}"
echo "  GPUs   : ${NGPU}"
echo "  batch  : ${PER_DEVICE_BATCH} x ${NGPU} GPUs (accum ${GRAD_ACCUM})"
echo "=========================================="

${PYTHON} -m torch.distributed.run \
    --nproc_per_node="${NGPU}" \
    "${PROJECT_DIR}/train/train_full.py" \
    --model_name_or_path "${MODEL_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --num_train_epochs 3 \
    --per_device_train_batch_size "${PER_DEVICE_BATCH}" \
    --per_device_eval_batch_size "${PER_DEVICE_BATCH}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --learning_rate 2e-5 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.03 \
    --bf16 true \
    --logging_steps 10 \
    --evaluation_strategy epoch \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 5 \
    --max_length 512 \
    --ddp_find_unused_parameters false \
    --report_to none \
    --logging_dir "${LOG_DIR}" \
    2>&1 | tee "${LOG_DIR}/train.log"

echo ""
echo "학습 완료. 결과: ${OUTPUT_DIR} / 로그: ${LOG_DIR}/train.log"
