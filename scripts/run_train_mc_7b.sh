#!/bin/bash
# run_train_mc_7b.sh — 7b LoRA Fine-Tuning (piqa / sciq / lex_glue / medmcqa)
#
# 메모리 전략: LoRA는 optimizer 상태가 매우 작아 DDP로도 충분
#   model(13.5GB) + LoRA grad(~30MB) + LoRA optimizer(~60MB) ≈ 14GB/GPU
#   → AdamW_torch 사용 가능 (8bit 불필요)
#
# Usage:
#   bash run_train_mc_7b.sh <dataset> [date_tag]
#
#   dataset : piqa | sciq | lex_glue | medmcqa
#   date_tag: 폴더명 suffix (기본값: 오늘 날짜 MMDD)
#
# Examples:
#   bash run_train_mc_7b.sh piqa 0315
#   bash run_train_mc_7b.sh medmcqa 0315

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -z "${PYTHON:-}" ]; then
    if   [ -x "/opt/venv/bin/python" ];                then PYTHON="/opt/venv/bin/python"
    elif [ -x "${HOME}/venvs/medtrain/bin/python" ];   then PYTHON="${HOME}/venvs/medtrain/bin/python"
    elif [ -x "/opt/conda/envs/trimllm/bin/python" ];  then PYTHON="/opt/conda/envs/trimllm/bin/python"
    else                                                    PYTHON="python3"
    fi
fi

# ── 데이터셋 선택 ──────────────────────────────────────────────────────────────
DATASET="${1:-}"
if [ -z "${DATASET}" ]; then
    echo "ERROR: dataset을 지정하세요. piqa | sciq | lex_glue | medmcqa"
    echo "Usage: bash run_train_mc_7b.sh <dataset> [date_tag]"
    exit 1
fi

case "${DATASET}" in
    piqa|sciq|lex_glue|medmcqa) ;;
    *)
        echo "ERROR: 지원하지 않는 dataset '${DATASET}'. piqa | sciq | lex_glue | medmcqa 중 선택하세요."
        exit 1
        ;;
esac

# ── 모델 / 배치 설정 ───────────────────────────────────────────────────────────
MODEL_PATH="${PROJECT_DIR}/models/llama-7b"
PER_DEVICE_BATCH=4
GRAD_ACCUM=2
OPTIM="adamw_torch"

# ── medmcqa 배치 축소 ─────────────────────────────────────────────────────────
if [ "${DATASET}" = "medmcqa" ]; then
    PER_DEVICE_BATCH=2
    GRAD_ACCUM=4
fi

# ── 출력/로그 경로 ─────────────────────────────────────────────────────────────
DATE_TAG="${2:-$(date +%m%d)}"
OUTPUT_DIR="${PROJECT_DIR}/output/lora/7b/${DATASET}/output_lora_${DATASET}_7b_${DATE_TAG}"
LOG_DIR="${PROJECT_DIR}/logs/lora/7b/${DATASET}/logs_lora_${DATASET}_7b_${DATE_TAG}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

# ── GPU 수 ─────────────────────────────────────────────────────────────────────
NGPU="${NGPU:-$(${PYTHON} -c "import torch; print(torch.cuda.device_count())")}"
MASTER_PORT="${MASTER_PORT:-29500}"

echo "=========================================="
echo "  7b LoRA Fine-Tuning"
echo "  dataset: ${DATASET}"
echo "  model  : ${MODEL_PATH}"
echo "  output : ${OUTPUT_DIR}"
echo "  logs   : ${LOG_DIR}"
echo "  GPUs   : ${NGPU}"
echo "  batch  : ${PER_DEVICE_BATCH} x ${NGPU} GPUs (accum ${GRAD_ACCUM})"
echo "=========================================="

export HF_HOME=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/.cache/huggingface
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DISABLED=true

${PYTHON} -m torch.distributed.run \
    --nproc_per_node="${NGPU}" \
    --master_port="${MASTER_PORT}" \
    "${PROJECT_DIR}/train/train_mc.py" \
    --dataset "${DATASET}" \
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
    --optim "${OPTIM}" \
    --logging_steps 10 \
    --evaluation_strategy epoch \
    --save_strategy epoch \
    --save_total_limit 3 \
    --max_length 512 \
    --lora_r 8 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --ddp_find_unused_parameters false \
    --report_to none \
    --logging_dir "${LOG_DIR}" \
    2>&1 | tee "${LOG_DIR}/train.log"

echo ""
echo "학습 완료. 결과: ${OUTPUT_DIR} / 로그: ${LOG_DIR}/train.log"

# ── 평가 ─────────────────────────────────────────────────────────────────────
EVAL_PYTHON="${PYTHON}"
LATEST_CKPT=""
LATEST_STEP=0
for d in "${OUTPUT_DIR}"/checkpoint-*/; do
    [ -d "$d" ] || continue
    bn="$(basename "$d")"
    [[ "${bn}" == *"early"* ]] && continue
    step="${bn##checkpoint-}"
    [[ "${step}" =~ ^[0-9]+$ ]] || continue
    if [ "${step}" -gt "${LATEST_STEP}" ]; then
        LATEST_STEP="${step}"
        LATEST_CKPT="${d%/}"
    fi
done

if [ -z "${LATEST_CKPT}" ]; then
    echo "WARNING: 체크포인트를 찾지 못했습니다. 수동으로 평가하세요."
    exit 0
fi

ABS_CKPT="$(cd "${LATEST_CKPT}" && pwd)"
echo ""
echo "=========================================="
echo "  자동 평가 시작"
echo "  checkpoint : ${ABS_CKPT}"
echo "  dataset    : ${DATASET}"
echo "=========================================="

if [ "${DATASET}" = "medmcqa" ]; then
    "${EVAL_PYTHON}" "${PROJECT_DIR}/eval/eval_base.py" \
        --model "${ABS_CKPT}" \
        --tokenizer "${MODEL_PATH}" \
        --split validation \
        2>&1 | tee "${LOG_DIR}/eval_step${LATEST_STEP}.log"
else
    "${EVAL_PYTHON}" "${PROJECT_DIR}/eval/eval_mc.py" \
        --dataset "${DATASET}" \
        --model "${ABS_CKPT}" \
        --tokenizer "${MODEL_PATH}" \
        2>&1 | tee "${LOG_DIR}/eval_step${LATEST_STEP}.log"
fi

echo ""
echo "평가 로그: ${LOG_DIR}/eval_step${LATEST_STEP}.log"
echo "=========================================="
