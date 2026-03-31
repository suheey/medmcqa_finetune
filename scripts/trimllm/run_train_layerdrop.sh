#!/bin/bash
# run_train_layerdrop.sh — Full MC FT + 1 MLP Layer Drop (activation Frobenius norm 기준)
#
# full FT와 완전히 동일한 학습/평가 방식.
# epoch 1 완료 후 activation norm이 가장 작은 MLP를 zero+freeze.
# 이후 recovery_epochs 만큼 추가 학습.  총 epochs = 1 + recovery_epochs
#
# Usage:
#   bash run_train_layerdrop.sh <dataset> [model_size] [drop_method] [recovery_epochs] [date_tag]
#
#   dataset        : piqa | lex_glue | medmcqa
#   model_size     : 1b (기본값) | 3b | 7b
#   drop_method    : zerofreeze (기본값, 진짜 skip) | identity (TrimLLM 방식)
#   recovery_epochs: drop 후 추가 학습 epoch 수 (기본값 2)
#   date_tag       : 폴더명 suffix (기본값: 오늘 날짜 MMDD)
#
# Examples:
#   bash run_train_layerdrop.sh piqa 1b zerofreeze 2 0315
#   bash run_train_layerdrop.sh piqa 1b identity   2 0315
#   bash run_train_layerdrop.sh piqa 1b zerofreeze 5 0315
#   bash run_train_layerdrop.sh piqa 1b zerofreeze 10 0315
#   bash run_train_layerdrop.sh medmcqa 1b zerofreeze 5 0315
#   MASTER_PORT=29501 bash run_train_layerdrop.sh piqa 1b identity 5 0315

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
    echo "Usage: bash run_train_layerdrop.sh <dataset> [1b|3b|7b] [date_tag]"
    exit 1
fi

case "${DATASET}" in
    piqa|lex_glue|medmcqa) ;;
    *)
        echo "ERROR: 지원하지 않는 dataset '${DATASET}'. piqa | lex_glue | medmcqa 중 선택하세요."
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

# ── medmcqa 배치 축소 ─────────────────────────────────────────────────────────
if [ "${DATASET}" = "medmcqa" ]; then
    PER_DEVICE_BATCH=$(( PER_DEVICE_BATCH / 2 < 1 ? 1 : PER_DEVICE_BATCH / 2 ))
    GRAD_ACCUM=$(( GRAD_ACCUM * 2 ))
fi

# ── drop method ────────────────────────────────────────────────────────────────
DROP_METHOD="${3:-zerofreeze}"
case "${DROP_METHOD}" in
    zerofreeze|identity) ;;
    *)
        echo "ERROR: drop_method는 zerofreeze | identity 중 선택하세요."
        exit 1
        ;;
esac

# ── epoch 설정: drop epoch(1) + recovery_epochs ────────────────────────────────
RECOVERY_EPOCHS="${4:-2}"
# ── 고정 drop 레이어 ─────────────────────────────────────────────────────────
#   $6: 단일 drop (음수=뒤에서부터, 예: -3). -1이면 scan 사용 (기본값)
#   $7: 다중 drop (쉼표 구분, 예: "-3,-4"). 지정 시 $6 무시
FORCED_DROP_IDX="${6:--1}"
FORCED_DROP_IDXS="${7:-}"   # e.g. "-3,-4" for sequential multi-drop
DROP_EPOCH=1

if [ -n "${FORCED_DROP_IDXS}" ]; then
    # 다중 drop: 개수 계산
    IFS=',' read -ra _IDXS_ARR <<< "${FORCED_DROP_IDXS}"
    _N_DROPS=${#_IDXS_ARR[@]}
    NUM_EPOCHS=$(( DROP_EPOCH + _N_DROPS - 1 + RECOVERY_EPOCHS ))
    _CLEAN="${FORCED_DROP_IDXS//,/_}"   # "-3,-4" → "-3_-4" (폴더명용)
    DROP_SUFFIX="forced${_CLEAN}"
else
    NUM_EPOCHS=$(( DROP_EPOCH + RECOVERY_EPOCHS ))
    if [ "${FORCED_DROP_IDX}" != "-1" ]; then
        DROP_SUFFIX="forced${FORCED_DROP_IDX}"
    else
        DROP_SUFFIX="${DROP_METHOD}"
    fi
fi

# ── 출력/로그 경로 ─────────────────────────────────────────────────────────────
DATE_TAG="${5:-$(date +%m%d)}"
OUTPUT_DIR="${PROJECT_DIR}/output/layerdrop/${MODEL_SIZE}/${DATASET}/output_layerdrop_${DATASET}_${MODEL_SIZE}_${DROP_SUFFIX}_rec${RECOVERY_EPOCHS}_${DATE_TAG}"
LOG_DIR="${PROJECT_DIR}/logs/layerdrop/${MODEL_SIZE}/${DATASET}/logs_layerdrop_${DATASET}_${MODEL_SIZE}_${DROP_SUFFIX}_rec${RECOVERY_EPOCHS}_${DATE_TAG}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

# ── GPU 수 ─────────────────────────────────────────────────────────────────────
NGPU="${NGPU:-${SLURM_GPUS_ON_NODE:-$(${PYTHON} -c "import torch; print(torch.cuda.device_count())")}}"

echo "=========================================="
echo "  LayerDrop Full FT"
echo "  dataset: ${DATASET}"
echo "  model  : ${MODEL_PATH}"
echo "  output : ${OUTPUT_DIR}"
echo "  logs   : ${LOG_DIR}"
echo "  GPUs   : ${NGPU}"
echo "  batch  : ${PER_DEVICE_BATCH} x ${NGPU} GPUs (accum ${GRAD_ACCUM})"
echo "  epochs : ${NUM_EPOCHS} total (drop@epoch ${DROP_EPOCH} + ${RECOVERY_EPOCHS} recovery)"
if [ -n "${FORCED_DROP_IDXS}" ]; then
echo "  drop   : forced multi-drop [${FORCED_DROP_IDXS}], method=${DROP_METHOD}"
elif [ "${FORCED_DROP_IDX}" != "-1" ]; then
echo "  drop   : forced single-drop [${FORCED_DROP_IDX}], method=${DROP_METHOD}"
else
echo "  drop   : MLP 1개, method=${DROP_METHOD} (activation Fro-norm 최소 레이어)"
fi
echo "=========================================="

export HF_HOME=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/.cache/huggingface
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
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
    --drop_epoch 1 \
    --drop_method "${DROP_METHOD}" \
    --scan_batches 50 \
    --forced_drop_idx "${FORCED_DROP_IDX}" \
    ${FORCED_DROP_IDXS:+--forced_drop_idxs="${FORCED_DROP_IDXS}"} \
    2>&1 | tee "${LOG_DIR}/train.log"

echo ""
echo "학습 완료. 결과: ${OUTPUT_DIR} / 로그: ${LOG_DIR}/train.log"
echo "Drop 정보: ${OUTPUT_DIR}/layer_drop_scores.json"

# ── trimllm_metrics 기반 상세 시각화 ──────────────────────────────────────────
PLOT_PYTHON="${PYTHON}"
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
