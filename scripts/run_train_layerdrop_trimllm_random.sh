#!/bin/bash
# run_train_layerdrop_trimllm_random.sh — Random layer drop baseline
#
# TrimLLM scan 대신 랜덤으로 layer를 선택해서 drop.
# 나머지 학습 설정은 run_train_layerdrop_trimllm.sh와 동일.
#
# Usage:
#   bash run_train_layerdrop_trimllm_random.sh <dataset> [model_size] [num_drops] [recovery_epochs] [date_tag] [drop_method]
#
#   인자 순서와 의미는 run_train_layerdrop_trimllm.sh와 동일.
#   단, selection이 random이므로 date_tag에 "random" 접미사가 자동 추가됨.
#
# Examples:
#   bash run_train_layerdrop_trimllm_random.sh piqa 1b 8 20 0324
#   bash run_train_layerdrop_trimllm_random.sh medmcqa 3b 4 4 0324

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ -z "${PYTHON:-}" ]; then
    if   [ -x "/opt/venv/bin/python" ];                then PYTHON="/opt/venv/bin/python"
    elif [ -x "${HOME}/venvs/medtrain/bin/python" ];   then PYTHON="${HOME}/venvs/medtrain/bin/python"
    elif [ -x "/opt/conda/envs/trimllm/bin/python" ];  then PYTHON="/opt/conda/envs/trimllm/bin/python"
    else                                                    PYTHON="python3"
    fi
fi

# ── 인자 파싱 (run_train_layerdrop_trimllm.sh와 동일 순서) ────────────────────
DATASET="${1:-}"
if [ -z "${DATASET}" ]; then
    echo "ERROR: dataset을 지정하세요. piqa | sciq | lex_glue | medmcqa"
    echo "Usage: bash run_train_layerdrop_trimllm_random.sh <dataset> [1b|3b|7b] [num_drops] [recovery_epochs] [date_tag] [drop_method]"
    exit 1
fi

MODEL_SIZE="${2:-1b}"
NUM_DROPS="${3:-1}"
RECOVERY_EPOCHS="${4:-2}"
DATE_TAG="${5:-$(date +%m%d)}"
DROP_METHOD="${6:-zerofreeze}"

# ── 모델 크기에 따른 총 layer 수 결정 ──────────────────────────────────────────
# (Llama-3.2-1B: 16 layers, 3B: 28 layers, Llama-7B: 32 layers)
case "${MODEL_SIZE}" in
    1b) NUM_LAYERS=16 ;;
    3b) NUM_LAYERS=28 ;;
    7b) NUM_LAYERS=32 ;;
    *)
        echo "ERROR: 지원하지 않는 모델 크기 '${MODEL_SIZE}'. 1b / 3b / 7b 중 선택하세요."
        exit 1
        ;;
esac

# ── 랜덤 layer 순서 생성 (Python random.sample, 재현 가능하도록 seed 출력) ────
RANDOM_SEED="${RANDOM_SEED:-$(date +%s)}"
FORCED_DROP_IDXS="$(
    "${PYTHON}" -c "
import random, sys
random.seed(${RANDOM_SEED})
n_layers = ${NUM_LAYERS}
n_drops  = ${NUM_DROPS}
if n_drops > n_layers:
    print(f'ERROR: num_drops({n_drops}) > num_layers({n_layers})', file=sys.stderr)
    sys.exit(1)
idxs = random.sample(range(n_layers), n_drops)
print(','.join(map(str, idxs)))
"
)"

echo "=========================================="
echo "  Random Layer Drop Baseline"
echo "  dataset     : ${DATASET}"
echo "  model_size  : ${MODEL_SIZE}  (${NUM_LAYERS} layers)"
echo "  num_drops   : ${NUM_DROPS}"
echo "  random_seed : ${RANDOM_SEED}"
echo "  drop_order  : ${FORCED_DROP_IDXS}"
echo "=========================================="

# ── 실제 학습 실행 (FORCED_DROP_IDXS 환경변수로 전달) ──────────────────────────
FORCED_DROP_IDXS="${FORCED_DROP_IDXS}" \
    bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" \
        "${DATASET}" \
        "${MODEL_SIZE}" \
        "${NUM_DROPS}" \
        "${RECOVERY_EPOCHS}" \
        "${DATE_TAG}_random${RANDOM_SEED}" \
        "${DROP_METHOD}"
