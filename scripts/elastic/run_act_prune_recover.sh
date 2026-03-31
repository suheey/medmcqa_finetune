#!/bin/bash
# run_act_prune_recover.sh — Activation Pruning + Recovery Fine-Tuning
#
# Usage:
#   bash scripts/run_act_prune_recover.sh <dataset> <drop_pct> <recover_epochs> [date_tag] [base_model]
#
#   dataset        : piqa | lex_glue | medmcqa
#   drop_pct       : 제거할 dim 비율 (1 / 5 / 10 / 15 / 20)
#   recover_epochs : pruning 후 recovery 학습 에폭 수
#   date_tag       : 폴더 suffix (기본값: mmdd)
#   base_model     : pruning 기준 모델 경로 (기본값: Llama-3.2-1B pretrained)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results}"

if [ -z "${PYTHON:-}" ]; then
    if   [ -x "/opt/venv/bin/python" ]; then PYTHON="/opt/venv/bin/python"
    elif [ -x "${HOME}/venvs/medtrain/bin/python" ]; then PYTHON="${HOME}/venvs/medtrain/bin/python"
    else PYTHON="python3"; fi
fi

DATASET="${1:-piqa}"
DROP_PCT="${2:-10}"
RECOVER_EPOCHS="${3:-2}"
DATE_TAG="${4:-$(date +%m%d)}"
BASE_MODEL="${5:-${PROJECT_DIR}/models/Llama-3.2-1B}"

KEEP_RATIO=$(python3 -c "print(f'{(100-int(${DROP_PCT}))/100:.2f}')")
N_SAMPLES="${N_SAMPLES:-500}"

NGPU="${NGPU:-${SLURM_GPUS_ON_NODE:-$(${PYTHON} -c "import torch; print(torch.cuda.device_count())")}}"
PER_DEVICE_BATCH="${BATCH_SIZE:-8}"
GRAD_ACCUM="${ACCUM_STEPS:-2}"
if [ "${DATASET}" = "medmcqa" ]; then
    PER_DEVICE_BATCH=$(( PER_DEVICE_BATCH / 2 < 1 ? 1 : PER_DEVICE_BATCH / 2 ))
    GRAD_ACCUM=$(( GRAD_ACCUM * 2 ))
fi

MODEL_TAG="${MODEL_TAG:-unknown}"
PRUNE_DIR="${RESULTS_DIR}/output/elastic/act_prune/${DATASET}/${MODEL_TAG}/drop${DROP_PCT}pct_${DATE_TAG}"
RECOVER_DIR="${RESULTS_DIR}/output/elastic/act_prune_recover/${DATASET}/${MODEL_TAG}/drop${DROP_PCT}pct_ep${RECOVER_EPOCHS}_${DATE_TAG}"
LOG_DIR="${RESULTS_DIR}/logs/elastic/act_prune_recover/${DATASET}/${MODEL_TAG}"
mkdir -p "${PRUNE_DIR}" "${RECOVER_DIR}" "${LOG_DIR}"
chmod -R 777 "${RESULTS_DIR}/logs/elastic" "${RESULTS_DIR}/output/elastic" 2>/dev/null || true

echo "=================================================="
echo "  Activation Prune + Recovery Fine-Tuning"
echo "  dataset        : ${DATASET}"
echo "  drop           : ${DROP_PCT}%  (keep ${KEEP_RATIO})"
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
MASTER_PORT="${MASTER_PORT:-29520}"

# ── Skip logic: eval_final.log 이 이미 있으면 prune/recover/eval skip ────────
EVAL_LOG="${RECOVER_DIR}/eval_final.log"
if [ -f "${EVAL_LOG}" ] && grep -q "Accuracy" "${EVAL_LOG}" 2>/dev/null; then
    echo "[SKIP] Already completed: ${RECOVER_DIR}"
    ACC=$(grep "Accuracy" "${EVAL_LOG}" | tail -1 | awk '{print $NF}')
    echo "  Accuracy: ${ACC}"

    # viz 01-03 이 없으면 생성
    if [ -f "${PRUNE_DIR}/mask_final.json" ] && ! ls "${PRUNE_DIR}/plots/"*.png >/dev/null 2>&1; then
        echo "[Viz] Generating missing plots for ${PRUNE_DIR} ..."
        if [ -x "/opt/venv/bin/python" ]; then VIZ_PY="/opt/venv/bin/python"; else VIZ_PY="python3"; fi
        mkdir -p "${PRUNE_DIR}/plots"
        "${VIZ_PY}" "${PROJECT_DIR}/viz/visualize_act_prune.py" \
            --base_dir   "$(dirname "${PRUNE_DIR}")" \
            --drop_dirs  "$(basename "${PRUNE_DIR}")" \
            --output_dir "${PRUNE_DIR}/plots" \
            2>&1 | tee "${LOG_DIR}/viz_drop${DROP_PCT}pct_${DATE_TAG}.log" || true
    fi
    exit 0
fi

# recovery model 이 존재하지만 eval 만 실패한 경우 → eval 만 재실행
SKIP_TO_EVAL=0
if [ -d "${RECOVER_DIR}" ] && ls "${RECOVER_DIR}"/*.safetensors >/dev/null 2>&1; then
    echo "[INFO] Recovery model exists, re-running eval only: ${RECOVER_DIR}"
    SKIP_TO_EVAL=1
fi

# ── Step 1: Activation Pruning ─────────────────────────────────────────────
echo ""
echo "[Step 1/3] Activation-based pruning (drop ${DROP_PCT}%)..."
if [ "${SKIP_TO_EVAL}" = "1" ]; then
    echo "  [SKIP] Pruned model already exists"
else
    "${PYTHON}" "${PROJECT_DIR}/elastic/activation_prune.py" \
        --model_path   "${BASE_MODEL}" \
        --dataset      "${DATASET}" \
        --keep_ratio   "${KEEP_RATIO}" \
        --n_samples    "${N_SAMPLES}" \
        --output_dir   "${PRUNE_DIR}" \
        --eval_samples 300 \
        2>&1 | tee "${LOG_DIR}/prune_drop${DROP_PCT}pct_${DATE_TAG}.log"
fi

PRUNED_MODEL="${PRUNE_DIR}/pruned_model"
echo ""
echo "  Pruned model: ${PRUNED_MODEL}"

# ── Visualization 01-03: 이 drop의 MAV 분석 그래프 ────────────────────────────
if [ -f "${PRUNE_DIR}/mask_final.json" ]; then
    echo ""
    echo "[Viz] Generating per-drop plots → ${PRUNE_DIR}/plots/ ..."
    if [ -x "/opt/venv/bin/python" ]; then VIZ_PY="/opt/venv/bin/python"; else VIZ_PY="python3"; fi
    mkdir -p "${PRUNE_DIR}/plots"
    "${VIZ_PY}" "${PROJECT_DIR}/viz/visualize_act_prune.py" \
        --base_dir   "$(dirname "${PRUNE_DIR}")" \
        --drop_dirs  "$(basename "${PRUNE_DIR}")" \
        --output_dir "${PRUNE_DIR}/plots" \
        2>&1 | tee "${LOG_DIR}/viz_drop${DROP_PCT}pct_${DATE_TAG}.log" || true
fi

# ── Step 2: Recovery Fine-Tuning ───────────────────────────────────────────
echo ""
echo "[Step 2/3] Recovery fine-tuning (${RECOVER_EPOCHS} epochs, lr=1e-5)..."
if [ "${SKIP_TO_EVAL}" = "1" ]; then
    echo "  [SKIP] Recovery model already exists"
else

# accelerate 가 importlib.metadata.version("torch") 를 호출할 때
# torch dist-info 가 없으면 PackageNotFoundError 가 발생하는 문제 방지
"${PYTHON}" -c "
import importlib.metadata, torch, pathlib
try:
    importlib.metadata.version('torch')
except importlib.metadata.PackageNotFoundError:
    site = pathlib.Path('${PYTHON}').parent.parent / 'lib/python3.10/site-packages'
    d = site / f'torch-{torch.__version__}.dist-info'
    d.mkdir(exist_ok=True)
    (d / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: torch\nVersion: {torch.__version__}\n')
    print(f'[setup] Created torch dist-info: {d}')
" 2>/dev/null || true

CC_MAJOR=$("${PYTHON}" -c "import torch; print(torch.cuda.get_device_properties(0).major)" 2>/dev/null || echo 0)
if [ "${CC_MAJOR}" -ge 8 ]; then PRECISION_ARG="--bf16 true"
else                              PRECISION_ARG="--fp16 true"
fi

"${PYTHON}" -m torch.distributed.run \
    --nproc_per_node="${NGPU}" \
    --master_port="${MASTER_PORT}" \
    "${PROJECT_DIR}/train/train_full_mc.py" \
    --dataset                    "${DATASET}" \
    --model_name_or_path         "${PRUNED_MODEL}" \
    --output_dir                 "${RECOVER_DIR}" \
    --num_train_epochs           "${RECOVER_EPOCHS}" \
    --per_device_train_batch_size "${PER_DEVICE_BATCH}" \
    --per_device_eval_batch_size  "${PER_DEVICE_BATCH}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --learning_rate              1e-5 \
    --lr_scheduler_type          cosine \
    --warmup_ratio               0.05 \
    ${PRECISION_ARG} \
    --optim                      adamw_torch \
    --logging_steps              10 \
    --eval_strategy              epoch \
    --save_strategy              epoch \
    --save_total_limit           2 \
    --max_length                 512 \
    --ddp_find_unused_parameters false \
    --report_to                  none \
    --logging_dir                "${LOG_DIR}" \
    2>&1 | tee "${LOG_DIR}/recover_drop${DROP_PCT}pct_ep${RECOVER_EPOCHS}_${DATE_TAG}.log"
fi  # end SKIP_TO_EVAL

# ── Step 3: Final Evaluation ───────────────────────────────────────────────
echo ""
echo "[Step 3/3] Final evaluation..."
EVAL_LOG="${RECOVER_DIR}/eval_final.log"

"${PYTHON}" "${PROJECT_DIR}/eval/eval_mc.py" \
    --dataset  "${DATASET}" \
    --model    "${RECOVER_DIR}" \
    2>&1 | tee "${EVAL_LOG}"

ACC=$(grep "Accuracy" "${EVAL_LOG}" | tail -1 | awk '{print $NF}')
PRUNE_ACC=$(grep "Accuracy" "${PRUNE_DIR}/eval_result.json" 2>/dev/null | head -1 | grep -oP '[0-9.]+' | head -1 || echo "N/A")

echo ""
echo "=================================================="
echo "  Summary: ${DATASET} drop=${DROP_PCT}%"
echo "  Before pruning (base)  : ~79%"
echo "  After pruning (no FT)  : ${PRUNE_ACC}%"
echo "  After recovery (${RECOVER_EPOCHS} ep): ${ACC}"
echo "  Recover dir: ${RECOVER_DIR}"
echo "=================================================="
