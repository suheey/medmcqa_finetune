#!/bin/bash
# run_train_layerdrop_7b.sh — 7b Full MC FT + 1 MLP Layer Drop
#
# 메모리 전략: Adafactor optimizer
#   AdamW fp32 상태 ~27GB → Adafactor ~100MB: DDP로도 39.49GB GPU에 적합
#
# Usage:
#   bash run_train_layerdrop_7b.sh <dataset> [drop_method] [recovery_epochs] [date_tag]
#
#   dataset        : piqa | sciq | lex_glue | medmcqa
#   drop_method    : zerofreeze (기본값) | identity (TrimLLM 방식)
#   recovery_epochs: drop 후 추가 학습 epoch 수 (기본값 2)
#   date_tag       : 폴더명 suffix (기본값: 오늘 날짜 MMDD)
#
# Examples:
#   bash run_train_layerdrop_7b.sh piqa zerofreeze 2 0315
#   bash run_train_layerdrop_7b.sh piqa identity   2 0315
#   MASTER_PORT=29501 bash run_train_layerdrop_7b.sh piqa zerofreeze 5 0315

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
    echo "Usage: bash run_train_layerdrop_7b.sh <dataset> [zerofreeze|identity] [recovery_epochs] [date_tag]"
    exit 1
fi

case "${DATASET}" in
    piqa|sciq|lex_glue|medmcqa) ;;
    *)
        echo "ERROR: 지원하지 않는 dataset '${DATASET}'."
        exit 1
        ;;
esac

# ── 모델 / 배치 설정 ───────────────────────────────────────────────────────────
MODEL_PATH="${PROJECT_DIR}/models/llama-7b"
PER_DEVICE_BATCH=1
GRAD_ACCUM=16
OPTIM="adafactor"   # AdamW fp32 27GB → Adafactor ~100MB

# ── medmcqa 배치 축소 ─────────────────────────────────────────────────────────
if [ "${DATASET}" = "medmcqa" ]; then
    PER_DEVICE_BATCH=1
    GRAD_ACCUM=32
fi

# ── drop method ────────────────────────────────────────────────────────────────
DROP_METHOD="${2:-zerofreeze}"
case "${DROP_METHOD}" in
    zerofreeze|identity) ;;
    *)
        echo "ERROR: drop_method는 zerofreeze | identity 중 선택하세요."
        exit 1
        ;;
esac

# ── epoch 설정 ─────────────────────────────────────────────────────────────────
RECOVERY_EPOCHS="${3:-2}"
DROP_EPOCH=1
NUM_EPOCHS=$(( DROP_EPOCH + RECOVERY_EPOCHS ))

# ── 출력/로그 경로 ─────────────────────────────────────────────────────────────
DATE_TAG="${4:-$(date +%m%d)}"
OUTPUT_DIR="${PROJECT_DIR}/output/layerdrop/7b/${DATASET}/output_layerdrop_${DATASET}_7b_${DROP_METHOD}_rec${RECOVERY_EPOCHS}_${DATE_TAG}"
LOG_DIR="${PROJECT_DIR}/logs/layerdrop/7b/${DATASET}/logs_layerdrop_${DATASET}_7b_${DROP_METHOD}_rec${RECOVERY_EPOCHS}_${DATE_TAG}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

# ── GPU 수 ─────────────────────────────────────────────────────────────────────
NGPU="${NGPU:-$(${PYTHON} -c "import torch; print(torch.cuda.device_count())")}"
MASTER_PORT="${MASTER_PORT:-29500}"

echo "=========================================="
echo "  7b LayerDrop Full FT (Adafactor)"
echo "  dataset: ${DATASET}"
echo "  model  : ${MODEL_PATH}"
echo "  output : ${OUTPUT_DIR}"
echo "  logs   : ${LOG_DIR}"
echo "  GPUs   : ${NGPU}"
echo "  batch  : ${PER_DEVICE_BATCH} x ${NGPU} GPUs (accum ${GRAD_ACCUM})"
echo "  epochs : ${NUM_EPOCHS} total (drop@epoch ${DROP_EPOCH} + ${RECOVERY_EPOCHS} recovery)"
echo "  drop   : MLP 1개, method=${DROP_METHOD}"
echo "=========================================="

export HF_HOME=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/.cache/huggingface
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DISABLED=true

${PYTHON} -m torch.distributed.run \
    --nproc_per_node="${NGPU}" \
    --master_port="${MASTER_PORT}" \
    "${PROJECT_DIR}/train/train_full_mc_layerdrop.py" \
    --dataset "${DATASET}" \
    --model_name_or_path "${MODEL_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --num_train_epochs "${NUM_EPOCHS}" \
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
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 5 \
    --max_length 512 \
    --ddp_find_unused_parameters true \
    --report_to none \
    --logging_dir "${LOG_DIR}" \
    --drop_epoch 1 \
    --drop_method "${DROP_METHOD}" \
    --scan_batches 50 \
    2>&1 | tee "${LOG_DIR}/train.log"

echo ""
echo "학습 완료. 결과: ${OUTPUT_DIR} / 로그: ${LOG_DIR}/train.log"
echo "Drop 정보: ${OUTPUT_DIR}/layer_drop_scores.json"

# ── 학습 곡선 시각화 ───────────────────────────────────────────────────────────
PLOT_PYTHON="${PYTHON}"
[ -x "${PLOT_PYTHON}" ] || PLOT_PYTHON="${PYTHON}"
echo ""
echo "학습 곡선 생성 중..."
"${PLOT_PYTHON}" "${PROJECT_DIR}/viz/plot_full_training.py" \
    --output_dir "${OUTPUT_DIR}" \
    2>&1 | tee -a "${LOG_DIR}/train.log"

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
