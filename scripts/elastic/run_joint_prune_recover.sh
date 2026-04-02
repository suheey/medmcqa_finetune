#!/bin/bash
# run_joint_prune_recover.sh — Joint MLP + Attention Head Pruning + Recovery Fine-Tuning
#
# MLP  : gaussian_3q position method + MAV neuron selection
# Attn : activation-based KV-group importance (GQA-aware)
#   Strategy A: attn_drop = mlp_drop * 0.25  (MLP-heavy)
#   Strategy B: attn_drop = mlp_drop * 0.50  (balanced)
#
# Usage:
#   bash scripts/elastic/run_joint_prune_recover.sh <dataset> <mlp_drop_pct> <attn_strategy> <recover_epochs> [date_tag] [base_model]
#
#   dataset       : piqa | lex_glue | medmcqa
#   mlp_drop_pct  : MLP neuron drop % (예: 60 70 80 90)
#   attn_strategy : A | B
#   recover_epochs: recovery 학습 에폭 수
#   date_tag      : 폴더 suffix (기본값: mmdd)
#   base_model    : pruning 기준 모델 경로 (기본값: Llama-3.2-1B pretrained)

set -euo pipefail
umask 000

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
RESULTS_DIR="${RESULTS_DIR:-/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results}"

if [ -z "${PYTHON:-}" ]; then
    if   [ -x "/opt/venv/bin/python" ]; then PYTHON="/opt/venv/bin/python"
    elif [ -x "${HOME}/venvs/medtrain/bin/python" ]; then PYTHON="${HOME}/venvs/medtrain/bin/python"
    else PYTHON="python3"; fi
fi

DATASET="${1:-piqa}"
MLP_DROP_PCT="${2:-70}"
ATTN_STRATEGY="${3:-A}"
RECOVER_EPOCHS="${4:-3}"
DATE_TAG="${5:-$(date +%m%d)}"
BASE_MODEL="${6:-${PROJECT_DIR}/models/Llama-3.2-1B}"
MODEL_SIZE="${MODEL_SIZE:-1b}"
N_SAMPLES="${N_SAMPLES:-500}"

NGPU="${NGPU:-${SLURM_GPUS_ON_NODE:-$(${PYTHON} -c "import torch; print(torch.cuda.device_count())")}}"
PER_DEVICE_BATCH="${BATCH_SIZE:-8}"
GRAD_ACCUM="${ACCUM_STEPS:-2}"
if [ "${DATASET}" = "medmcqa" ]; then
    PER_DEVICE_BATCH=$(( PER_DEVICE_BATCH / 2 < 1 ? 1 : PER_DEVICE_BATCH / 2 ))
    GRAD_ACCUM=$(( GRAD_ACCUM * 2 ))
fi

# 결과 경로: joint/strat{A|B}/{model}/{dataset}/mlp{drop}pct_{date}
# 레거시(1b): joint/strat{A|B}/{dataset}/mlp{drop}pct_{date}  (호환)
if [ "${MODEL_SIZE}" = "1b" ]; then
    PRUNE_DIR="${RESULTS_DIR}/output/joint/strat${ATTN_STRATEGY}/${DATASET}/mlp${MLP_DROP_PCT}pct_${DATE_TAG}"
    RECOVER_DIR="${PRUNE_DIR}/recover_ep${RECOVER_EPOCHS}"
    LOG_DIR="${RESULTS_DIR}/logs/joint/strat${ATTN_STRATEGY}/${DATASET}"
else
    PRUNE_DIR="${RESULTS_DIR}/output/joint/strat${ATTN_STRATEGY}/${MODEL_SIZE}/${DATASET}/mlp${MLP_DROP_PCT}pct_${DATE_TAG}"
    RECOVER_DIR="${PRUNE_DIR}/recover_ep${RECOVER_EPOCHS}"
    LOG_DIR="${RESULTS_DIR}/logs/joint/strat${ATTN_STRATEGY}/${MODEL_SIZE}/${DATASET}"
fi
mkdir -p "${PRUNE_DIR}" "${RECOVER_DIR}" "${LOG_DIR}"

echo "=================================================="
echo "  Joint MLP + Attention Head Pruning + Recovery"
echo "  dataset        : ${DATASET}"
echo "  mlp_drop       : ${MLP_DROP_PCT}%  (gaussian_3q)"
echo "  attn_strategy  : ${ATTN_STRATEGY}  (ratio=$([ "${ATTN_STRATEGY}" = "A" ] && echo "0.25" || echo "0.50"))"
echo "  base_model     : ${BASE_MODEL}"
echo "  recover_epochs : ${RECOVER_EPOCHS}"
echo "  prune_dir      : ${PRUNE_DIR}"
echo "  recover_dir    : ${RECOVER_DIR}"
echo "  GPUs           : ${NGPU}"
echo "=================================================="

export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DISABLED=true
MASTER_PORT="${MASTER_PORT:-29521}"

# ── Step 1: Joint MLP + Attention Pruning ────────────────────────────────────
echo ""
echo "[Step 1/3] Joint pruning (MLP ${MLP_DROP_PCT}%, Attn strategy ${ATTN_STRATEGY})..."

"${PYTHON}" "${PROJECT_DIR}/elastic/joint_prune.py" \
    --model_path   "${BASE_MODEL}" \
    --dataset      "${DATASET}" \
    --mlp_drop_pct "${MLP_DROP_PCT}" \
    --attn_strategy "${ATTN_STRATEGY}" \
    --n_samples    "${N_SAMPLES}" \
    --output_dir   "${PRUNE_DIR}" \
    --eval_samples 300 \
    2>&1 | tee "${LOG_DIR}/prune_mlp${MLP_DROP_PCT}pct_strat${ATTN_STRATEGY}_${DATE_TAG}.log"

PRUNED_MODEL="${PRUNE_DIR}/pruned_model"
echo ""
echo "  Pruned model: ${PRUNED_MODEL}"

# ── Step 1b: Pruning 결과 시각화 ─────────────────────────────────────────────
echo ""
echo "[Step 1b/3] Generating pruning plots..."
"${PYTHON}" "${PROJECT_DIR}/viz/visualize_joint_prune.py" \
    --prune_dir "${PRUNE_DIR}" \
    --dataset   "${DATASET}" \
    2>&1 | tee -a "${LOG_DIR}/prune_mlp${MLP_DROP_PCT}pct_strat${ATTN_STRATEGY}_${DATE_TAG}.log" || true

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
    --dataset                     "${DATASET}" \
    --model_name_or_path          "${PRUNED_MODEL}" \
    --output_dir                  "${RECOVER_DIR}" \
    --num_train_epochs            "${RECOVER_EPOCHS}" \
    --per_device_train_batch_size "${PER_DEVICE_BATCH}" \
    --per_device_eval_batch_size  "${PER_DEVICE_BATCH}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --learning_rate               1e-5 \
    --lr_scheduler_type           cosine \
    --warmup_ratio                0.05 \
    ${PRECISION_ARG} \
    --optim                       adamw_torch \
    --logging_steps               10 \
    --eval_strategy               epoch \
    --save_strategy               epoch \
    --save_total_limit            2 \
    --max_length                  512 \
    --ddp_find_unused_parameters  false \
    --report_to                   none \
    --logging_dir                 "${LOG_DIR}" \
    2>&1 | tee "${LOG_DIR}/recover_mlp${MLP_DROP_PCT}pct_strat${ATTN_STRATEGY}_ep${RECOVER_EPOCHS}_${DATE_TAG}.log"

# ── Step 3: Final Evaluation ──────────────────────────────────────────────────
echo ""
echo "[Step 3/3] Final evaluation..."
EVAL_LOG="${RECOVER_DIR}/eval_final.log"

"${PYTHON}" "${PROJECT_DIR}/eval/eval_mc.py" \
    --dataset  "${DATASET}" \
    --model    "${RECOVER_DIR}" \
    2>&1 | tee "${EVAL_LOG}"

ACC=$(grep "Accuracy" "${EVAL_LOG}" | tail -1 | awk '{print $NF}')
PRUNE_RPT="${PRUNE_DIR}/prune_report.json"
PRUNE_ACC=$(python3 -c "
import json, sys
try:
    d = json.load(open('${PRUNE_RPT}'))
    print(f\"{d.get('pruned_accuracy', 'N/A')}\")
except:
    print('N/A')
" 2>/dev/null || echo "N/A")

echo ""
echo "=================================================="
echo "  Summary: ${DATASET}  MLP_drop=${MLP_DROP_PCT}%  Strategy=${ATTN_STRATEGY}"
echo "  After pruning (no FT)  : ${PRUNE_ACC}%"
echo "  After recovery (${RECOVER_EPOCHS} ep): ${ACC}"
echo "  Recover dir: ${RECOVER_DIR}"
echo "=================================================="
