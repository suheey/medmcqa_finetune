#!/bin/bash
# run_all_layerdrop_0318.sh — layerdrop 전체 실험 순차 실행
# 1b forced(-3,-4) × 4datasets
# 3b forced(-3) × 4datasets
# 3b forced(-3,-4) × 4datasets
# 총 12개
# 하나 실패해도 나머지 실험은 계속 실행됨

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOG_FILE="${PROJECT_DIR}/logs/run_all_layerdrop_0318.log"
mkdir -p "$(dirname "${LOG_FILE}")"

FAILED=()

run() {
    local dataset="$1" model_size="$2" forced_idx="$3" forced_idxs="${4:-}"
    local desc="${forced_idxs:-${forced_idx}}"
    local tag="${dataset} ${model_size} forced[${desc}] rec20"
    echo "========================================"
    echo "  [$(date '+%Y-%m-%d %H:%M:%S')] START: ${tag}"
    echo "========================================"
    local ok=true
    if [ -n "${forced_idxs}" ]; then
        bash "${SCRIPT_DIR}/run_train_layerdrop.sh" \
            "${dataset}" "${model_size}" zerofreeze 20 0318 "${forced_idx}" "${forced_idxs}" || ok=false
    else
        bash "${SCRIPT_DIR}/run_train_layerdrop.sh" \
            "${dataset}" "${model_size}" zerofreeze 20 0318 "${forced_idx}" || ok=false
    fi
    if [ "${ok}" = true ]; then
        echo "  [$(date '+%Y-%m-%d %H:%M:%S')] DONE : ${tag}"
    else
        echo "  [$(date '+%Y-%m-%d %H:%M:%S')] FAILED: ${tag}"
        FAILED+=("${tag}")
    fi
    echo ""
}

{
# ── 1b forced(-3,-4) ─────────────────────────────────────────────────────────
run piqa     1b -1 "-3,-4"
run sciq     1b -1 "-3,-4"
run lex_glue 1b -1 "-3,-4"
run medmcqa  1b -1 "-3,-4"

# ── 3b forced(-3) ────────────────────────────────────────────────────────────
run piqa     3b -3
run sciq     3b -3
run lex_glue 3b -3
run medmcqa  3b -3

# ── 3b forced(-3,-4) ─────────────────────────────────────────────────────────
run piqa     3b -1 "-3,-4"
run sciq     3b -1 "-3,-4"
run lex_glue 3b -1 "-3,-4"
run medmcqa  3b -1 "-3,-4"

echo "========================================"
echo "  [$(date '+%Y-%m-%d %H:%M:%S')] ALL DONE (12 experiments)"
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "  FAILED (${#FAILED[@]}):"
    for f in "${FAILED[@]}"; do echo "    - ${f}"; done
else
    echo "  모든 실험 성공"
fi
echo "========================================"
} 2>&1 | tee "${LOG_FILE}"
