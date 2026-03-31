#!/bin/bash
# run_train_layerdrop_trimllm.sh — Full MC FT + TrimLLM-style MLP Layer Drop
#
# TrimLLM의 layer 선택 방법 적용:
#   - 각 MLP layer를 임시로 zero-out → eval loss 측정 → 복원
#   - loss 증가가 가장 적은 layer (argmax(-eval_loss)) 를 drop
#   - 나중 layer가 먼저 선택됨 (TrimLLM 논문 결과와 일치)
#
# Usage:
#   bash run_train_layerdrop_trimllm.sh <dataset> [model_size] [num_drops] [recovery_epochs] [date_tag] [drop_method]
#
#   dataset        : piqa | lex_glue | medmcqa
#   model_size     : 1b (기본값) | 3b | 7b
#   num_drops      : 총 drop할 MLP layer 수 (기본값 1)
#                    start_drop_epoch(=1)부터 매 epoch 1개씩 drop
#   recovery_epochs: 마지막 drop 이후 추가 학습 epoch 수 (기본값 2)
#                    총 epochs = start_drop_epoch(1) + num_drops - 1 + recovery_epochs
#                    예) num_drops=1, recovery_epochs=2 → 총 3 epoch
#                        num_drops=3, recovery_epochs=2 → 총 5 epoch
#   date_tag       : 폴더명 suffix (기본값: 오늘 날짜 MMDD)
#   drop_method    : zerofreeze (기본값) | identity
#
# Examples:
#   # 1개 drop, 2 epoch recovery
#   bash run_train_layerdrop_trimllm.sh medmcqa 1b 1 2 0318
#
#   # 3개 drop, 3 epoch recovery (총 6 epoch)
#   bash run_train_layerdrop_trimllm.sh medmcqa 1b 3 3 0318
#
#   # 7b 모델, identity drop
#   bash run_train_layerdrop_trimllm.sh medmcqa 7b 1 2 0318 identity
#
#   # 포트 지정 (다른 실험과 충돌 방지)
#   MASTER_PORT=29502 bash run_train_layerdrop_trimllm.sh medmcqa 1b 1 2 0318

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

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
    echo "Usage: bash run_train_layerdrop_trimllm.sh <dataset> [1b|3b|7b] [num_drops] [recovery_epochs] [date_tag] [drop_method]"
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
        OPTIM="paged_adamw_8bit"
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

# ── medmcqa / pubmedqa 배치 축소 (context 길이) ────────────────────────────────
if [ "${DATASET}" = "medmcqa" ] || [ "${DATASET}" = "pubmedqa" ]; then
    PER_DEVICE_BATCH=$(( PER_DEVICE_BATCH / 2 < 1 ? 1 : PER_DEVICE_BATCH / 2 ))
    GRAD_ACCUM=$(( GRAD_ACCUM * 2 ))
fi

# ── drop 설정 ─────────────────────────────────────────────────────────────────
NUM_DROPS="${3:-1}"
RECOVERY_EPOCHS="${4:-2}"
START_DROP_EPOCH=1

# 총 epoch: start_drop_epoch + (num_drops - 1) + recovery_epochs
#   drop이 start_drop_epoch에 1번, 이후 매 epoch 1번씩 총 num_drops번
#   마지막 drop 이후 recovery_epochs만큼 추가 학습
NUM_EPOCHS=$(( START_DROP_EPOCH + NUM_DROPS - 1 + RECOVERY_EPOCHS ))

# ── drop method / forced drop ──────────────────────────────────────────────────
DROP_METHOD="${6:-zerofreeze}"
FORCED_DROP_IDXS="${FORCED_DROP_IDXS:-}"   # env var, 기본값 빈 문자열 (set -u 대응)
case "${DROP_METHOD}" in
    zerofreeze|identity) ;;
    *)
        echo "ERROR: drop_method는 zerofreeze | identity 중 선택하세요."
        exit 1
        ;;
esac

# ── 출력/로그 경로 ─────────────────────────────────────────────────────────────
DATE_TAG="${5:-$(date +%m%d)}"
OUTPUT_DIR="${PROJECT_DIR}/output/layerdrop_trimllm/${MODEL_SIZE}/${DATASET}/output_trimllm_${DATASET}_${MODEL_SIZE}_${DROP_METHOD}_drop${NUM_DROPS}_rec${RECOVERY_EPOCHS}_${DATE_TAG}"
LOG_DIR="${PROJECT_DIR}/logs/layerdrop_trimllm/${MODEL_SIZE}/${DATASET}/logs_trimllm_${DATASET}_${MODEL_SIZE}_${DROP_METHOD}_drop${NUM_DROPS}_rec${RECOVERY_EPOCHS}_${DATE_TAG}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

# ── GPU 수 ─────────────────────────────────────────────────────────────────────
NGPU="${NGPU:-${SLURM_GPUS_ON_NODE:-$(${PYTHON} -c "import torch; print(torch.cuda.device_count())")}}"

echo "=========================================="
echo "  TrimLLM-style LayerDrop Full FT"
echo "  dataset     : ${DATASET}"
echo "  model       : ${MODEL_PATH}"
echo "  output      : ${OUTPUT_DIR}"
echo "  logs        : ${LOG_DIR}"
echo "  GPUs        : ${NGPU}"
echo "  batch       : ${PER_DEVICE_BATCH} x ${NGPU} GPUs (accum ${GRAD_ACCUM})"
echo "  epochs      : ${NUM_EPOCHS} total"
echo "               (drop @ epoch ${START_DROP_EPOCH}, then every epoch, ${NUM_DROPS} drops total)"
echo "               (${RECOVERY_EPOCHS} recovery epochs after last drop)"
echo "  num_drops   : ${NUM_DROPS}"
echo "  drop_method : ${DROP_METHOD}"
if [ -n "${FORCED_DROP_IDXS:-}" ]; then
echo "  selection   : FORCED (scan 없음) → ${FORCED_DROP_IDXS}"
else
echo "  selection   : TrimLLM-style (argmax eval-loss impact)"
echo "               → 나중 layer 먼저 선택됨 (논문 결과 일치)"
fi
echo "=========================================="

export HF_HOME=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/.cache/huggingface
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
TORCH_MAJOR=$("${PYTHON}" -c "import torch; print(int(torch.__version__.split('.')[0]))" 2>/dev/null || echo 0)
if [ "${TORCH_MAJOR}" -ge 2 ]; then
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fi
export WANDB_DISABLED=true
export TENSORBOARD_LOGGING_DIR="${LOG_DIR}"

# bf16 지원 여부 자동 감지 (A100+ → bf16, RTX 6000 Pro 등 → fp16)
if "${PYTHON}" -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()" 2>/dev/null; then
    PRECISION_ARG="--bf16 true"
else
    PRECISION_ARG="--fp16 true"
fi
echo "  precision: ${PRECISION_ARG}"

MASTER_PORT="${MASTER_PORT:-29500}"

${PYTHON} -m torch.distributed.run \
    --nproc_per_node="${NGPU}" \
    --master_port="${MASTER_PORT}" \
    "${PROJECT_DIR}/train/train_full_mc_layerdrop_trimllm.py" \
    --dataset "${DATASET}" \
    --model_name_or_path "${MODEL_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --num_train_epochs "${NUM_EPOCHS}" \
    --per_device_train_batch_size "${PER_DEVICE_BATCH}" \
    --per_device_eval_batch_size "${PER_DEVICE_BATCH}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --learning_rate 2e-5 \
    --lr_scheduler_type cosine \
    --warmup_steps 100 \
    ${PRECISION_ARG} \
    --optim "${OPTIM}" \
    --logging_steps 1 \
    --eval_strategy epoch \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 5 \
    --max_length 512 \
    --ddp_find_unused_parameters true \
    --report_to none \
    --start_drop_epoch "${START_DROP_EPOCH}" \
    --num_drops "${NUM_DROPS}" \
    --drop_method "${DROP_METHOD}" \
    --scan_batches 50 \
    ${FORCED_DROP_IDXS:+--forced_drop_idxs "${FORCED_DROP_IDXS}"} \
    2>&1 | tee "${LOG_DIR}/train.log"

echo ""
echo "학습 완료. 결과: ${OUTPUT_DIR} / 로그: ${LOG_DIR}/train.log"
echo "Drop 정보: ${OUTPUT_DIR}/layer_drop_scores_epoch*.json"

# ── trimllm_metrics 기반 상세 시각화 ──────────────────────────────────────────
PLOT_PYTHON="${PYTHON}"
[ -x "${PLOT_PYTHON}" ] || PLOT_PYTHON="${PYTHON}"
echo ""
echo "TrimLLM metrics 상세 시각화 생성 중..."
"${PLOT_PYTHON}" "${PROJECT_DIR}/viz/visualize_trimllm.py" \
    --output_dir "${OUTPUT_DIR}" \
    2>&1 | tee -a "${LOG_DIR}/train.log" || echo "[warn] visualize_trimllm.py 실패 (무시)" | tee -a "${LOG_DIR}/train.log"
echo "그림 저장: ${OUTPUT_DIR}/trimllm_metrics/plots/"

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
