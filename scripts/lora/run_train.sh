#!/bin/bash
# run_train.sh — 모델 선택 가능한 MedMCQA LoRA 학습 스크립트
#
# Usage:
#   bash run_train.sh 1b                    # Llama-3.2-1B
#   bash run_train.sh 3b                    # Llama-3.2-3B
#   bash run_train.sh 7b                    # LLaMA-7B (기본값)
#   CUDA_VISIBLE_DEVICES=0,1 bash run_train.sh 3b   # GPU 지정
#   NGPU=2 bash run_train.sh 3b             # GPU 수 지정

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# PYTHON: 외부 지정 → NFS venv → Docker /opt/venv → conda 순으로 탐색
if [ -z "${PYTHON:-}" ]; then
    if   [ -x "/opt/venv/bin/python" ];                then PYTHON="/opt/venv/bin/python"
    elif [ -x "${HOME}/venvs/medtrain/bin/python" ];   then PYTHON="${HOME}/venvs/medtrain/bin/python"
    elif [ -x "/opt/conda/envs/trimllm/bin/python" ];  then PYTHON="/opt/conda/envs/trimllm/bin/python"
    else                                                    PYTHON="python3"
    fi
fi

# ── 모델 선택 ──────────────────────────────────────────────────────────────────
MODEL_SIZE="${1:-7b}"

case "${MODEL_SIZE}" in
    1b)
        MODEL_PATH="${PROJECT_DIR}/models/Llama-3.2-1B"
        PER_DEVICE_BATCH=16
        ;;
    3b)
        MODEL_PATH="${PROJECT_DIR}/models/Llama-3.2-3B"
        PER_DEVICE_BATCH=8
        ;;
    7b)
        MODEL_PATH="${PROJECT_DIR}/models/llama-7b"
        PER_DEVICE_BATCH=8
        ;;
    *)
        echo "ERROR: 지원하지 않는 모델 크기 '${MODEL_SIZE}'. 1b / 3b / 7b 중 선택하세요."
        exit 1
        ;;
esac

# ── 출력/로그 경로 (모델별 구분) ────────────────────────────────────────────────
OUTPUT_DIR="${PROJECT_DIR}/output_${MODEL_SIZE}"
LOG_DIR="${PROJECT_DIR}/logs_${MODEL_SIZE}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

# ── GPU 수 ─────────────────────────────────────────────────────────────────────
NGPU="${NGPU:-$(python3 -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 1)}"

echo "=========================================="
echo "  MedMCQA LoRA Training"
echo "  model  : ${MODEL_PATH}"
echo "  output : ${OUTPUT_DIR}"
echo "  logs   : ${LOG_DIR}"
echo "  GPUs   : ${NGPU}"
echo "=========================================="

${PYTHON} -m torch.distributed.run \
    --nproc_per_node="${NGPU}" \
    "${PROJECT_DIR}/train/train.py" \
    --model_name_or_path "${MODEL_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --num_train_epochs 3 \
    --per_device_train_batch_size "${PER_DEVICE_BATCH}" \
    --per_device_eval_batch_size "${PER_DEVICE_BATCH}" \
    --gradient_accumulation_steps 1 \
    --learning_rate 2e-5 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.03 \
    --bf16 true \
    --logging_steps 50 \
    --evaluation_strategy epoch \
    --save_strategy epoch \
    --save_total_limit 1 \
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

# ── 전체 체크포인트 평가 ───────────────────────────────────────────────────────
EVAL_PYTHON="${PYTHON}"
echo ""
echo "=========================================="
echo "  전체 체크포인트 자동 평가 시작"
echo "  output : ${OUTPUT_DIR}"
echo "  logs   : ${LOG_DIR}"
echo "=========================================="

for ckpt_path in "${OUTPUT_DIR}"/checkpoint-*/; do
    [ -d "${ckpt_path}" ] || continue
    ckpt_name="$(basename "${ckpt_path}")"
    [[ "${ckpt_name}" == *"early"* ]] && continue
    step="${ckpt_name##checkpoint-}"
    [[ "${step}" =~ ^[0-9]+$ ]] || continue

    out_file="${LOG_DIR}/eval_step${step}.log"
    if [ -f "${out_file}" ]; then
        echo "  [skip] ${ckpt_name} (이미 평가됨)"
        continue
    fi

    echo "  [eval] ${ckpt_name} ..."
    "${EVAL_PYTHON}" "${PROJECT_DIR}/eval/eval_base.py" \
        --model "${ckpt_path%/}" \
        --tokenizer "${MODEL_PATH}" \
        --split validation \
        2>&1 | tee "${out_file}"
done

echo ""
echo "전체 체크포인트 평가 완료. 로그: ${LOG_DIR}/"
echo "=========================================="
