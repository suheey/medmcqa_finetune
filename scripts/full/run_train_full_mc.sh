#!/bin/bash
# run_train_full_mc.sh — PIQA / LexGLUE(case_hold) Full Fine-Tuning
# run_train_full.sh 구조 그대로, dataset 인자 추가
#
# Usage:
#   bash run_train_full_mc.sh <dataset> [model_size] [date_tag]
#
#   dataset   : piqa | lex_glue | medmcqa
#   model_size: 1b (기본값) | 3b | 7b
#   date_tag  : 폴더명 suffix (기본값: 오늘 날짜 MMDD, 예: 0315)
#
# Examples:
#   bash run_train_full_mc.sh piqa
#   bash run_train_full_mc.sh piqa 1b 0315
#   bash run_train_full_mc.sh medmcqa 1b 0315
#   bash run_train_full_mc.sh lex_glue 3b 0315
#   CUDA_VISIBLE_DEVICES=0,1 NGPU=2 bash run_train_full_mc.sh piqa 1b 0315

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results}"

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
    echo "ERROR: dataset을 지정하세요. piqa | lex_glue | medmcqa"
    echo "Usage: bash run_train_full_mc.sh <dataset> [1b|3b|7b] [date_tag]"
    exit 1
fi

case "${DATASET}" in
    piqa|lex_glue|medmcqa|pubmedqa) ;;
    *)
        echo "ERROR: 지원하지 않는 dataset '${DATASET}'. piqa | lex_glue | medmcqa | pubmedqa 중 선택하세요."
        exit 1
        ;;
esac

# ── 모델 선택 ──────────────────────────────────────────────────────────────────
MODEL_SIZE="${2:-1b}"

case "${MODEL_SIZE}" in
    1b)
        MODEL_PATH="${PROJECT_DIR}/models/Llama-3.2-1B"
        PER_DEVICE_BATCH=8
        GRAD_ACCUM=2
        OPTIM="adamw_torch"
        ;;
    3b)
        MODEL_PATH="${PROJECT_DIR}/models/Llama-3.2-3B"
        PER_DEVICE_BATCH=4
        GRAD_ACCUM=4
        OPTIM="adamw_torch"
        ;;
    7b)
        MODEL_PATH="${PROJECT_DIR}/models/llama-7b"
        PER_DEVICE_BATCH=1
        GRAD_ACCUM=16
        OPTIM="paged_adamw_8bit"  # GPU OOM 방지: 8-bit + paged (CPU 자동 오프로드)
        ;;
    8b)
        MODEL_PATH="${PROJECT_DIR}/models/Llama-3.1-8B"
        PER_DEVICE_BATCH=1
        GRAD_ACCUM=16
        OPTIM="paged_adamw_8bit"
        ;;
    *)
        echo "ERROR: 지원하지 않는 모델 크기 '${MODEL_SIZE}'. 1b / 3b / 7b / 8b 중 선택하세요."
        exit 1
        ;;
esac

# ── 출력/로그 경로 (데이터셋 + 모델별 구분) ─────────────────────────────────────
DATE_TAG="${3:-$(date +%m%d)}"
OUTPUT_DIR="${RESULTS_DIR}/output/full/${MODEL_SIZE}/${DATASET}/output_full_${DATASET}_${MODEL_SIZE}_${DATE_TAG}"
LOG_DIR="${RESULTS_DIR}/logs/full/${MODEL_SIZE}/${DATASET}/logs_full_${DATASET}_${MODEL_SIZE}_${DATE_TAG}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

# ── GPU 수 ─────────────────────────────────────────────────────────────────────
NGPU="${NGPU:-${SLURM_GPUS_ON_NODE:-$(${PYTHON} -c "import torch; print(torch.cuda.device_count())")}}"

echo "=========================================="
echo "  MC Full Fine-Tuning"
echo "  dataset: ${DATASET}"
echo "  model  : ${MODEL_PATH}"
echo "  output : ${OUTPUT_DIR}"
echo "  logs   : ${LOG_DIR}"
echo "  GPUs   : ${NGPU}"
echo "  batch  : ${PER_DEVICE_BATCH} x ${NGPU} GPUs (accum ${GRAD_ACCUM})"
echo "=========================================="

# ── 배치 오버라이드 (sbatch --export=ALL,BATCH_SIZE=8,ACCUM_STEPS=2 로 지정) ──
PER_DEVICE_BATCH="${BATCH_SIZE:-${PER_DEVICE_BATCH}}"
GRAD_ACCUM="${ACCUM_STEPS:-${GRAD_ACCUM}}"

# ── medmcqa 배치 축소 ─────────────────────────────────────────────────────────
if [ "${DATASET}" = "medmcqa" ]; then
    PER_DEVICE_BATCH=$(( PER_DEVICE_BATCH / 2 < 1 ? 1 : PER_DEVICE_BATCH / 2 ))
    GRAD_ACCUM=$(( GRAD_ACCUM * 2 ))
fi

if [ "${DATASET}" = "medmcqa" ]; then
    # medmcqa는 전용 train_full.py 사용
    TRAIN_SCRIPT="${PROJECT_DIR}/train/train_full.py"
    DATASET_ARG=""
else
    TRAIN_SCRIPT="${PROJECT_DIR}/train/train_full_mc.py"
    DATASET_ARG="--dataset ${DATASET}"
fi

# pubmedqa: context가 길어 배치 축소
if [ "${DATASET}" = "pubmedqa" ]; then
    PER_DEVICE_BATCH=$(( PER_DEVICE_BATCH / 2 < 1 ? 1 : PER_DEVICE_BATCH / 2 ))
    GRAD_ACCUM=$(( GRAD_ACCUM * 2 ))
fi

# bf16: compute capability >= 8 (Ampere+)인 경우에만 사용
CC_MAJOR=$("${PYTHON}" -c "import torch; print(torch.cuda.get_device_properties(0).major)" 2>/dev/null || echo 0)
if [ "${CC_MAJOR}" -ge 8 ]; then
    PRECISION_ARG="--bf16 true"
else
    PRECISION_ARG="--fp16 true"
fi
echo "  precision: ${PRECISION_ARG} (CC ${CC_MAJOR}.x)"

${PYTHON} -m torch.distributed.run \
    --nproc_per_node="${NGPU}" \
    "${TRAIN_SCRIPT}" \
    ${DATASET_ARG} \
    --model_name_or_path "${MODEL_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --num_train_epochs 3 \
    --per_device_train_batch_size "${PER_DEVICE_BATCH}" \
    --per_device_eval_batch_size "${PER_DEVICE_BATCH}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --learning_rate 2e-5 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.03 \
    ${PRECISION_ARG} \
    --optim "${OPTIM}" \
    --logging_steps 10 \
    --eval_strategy epoch \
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

# ── 학습 곡선 시각화 ───────────────────────────────────────────────────────────
PLOT_PYTHON="${PYTHON}"
echo ""
echo "학습 곡선 생성 중..."
"${PLOT_PYTHON}" "${PROJECT_DIR}/viz/plot_full_training.py" \
    --output_dir "${OUTPUT_DIR}" \
    2>&1 | tee -a "${LOG_DIR}/train.log"
echo "그림 저장: ${OUTPUT_DIR}/training_plots/"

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
    if [ "${DATASET}" = "medmcqa" ]; then
        "${EVAL_PYTHON}" "${PROJECT_DIR}/eval/eval_base.py" \
            --model "${ckpt_path%/}" \
            --tokenizer "${MODEL_PATH}" \
            --split validation \
            2>&1 | tee "${out_file}"
    else
        "${EVAL_PYTHON}" "${PROJECT_DIR}/eval/eval_mc.py" \
            --dataset "${DATASET}" \
            --model "${ckpt_path%/}" \
            --tokenizer "${MODEL_PATH}" \
            2>&1 | tee "${out_file}"
    fi
done

echo ""
echo "전체 체크포인트 평가 완료. 로그: ${LOG_DIR}/"
echo "=========================================="
