#!/bin/bash
# run_all_trimllm_0318.sh — layerdrop_trimllm 전체 실험 순차 실행
# 1b/3b × drop1/2/3 × piqa/sciq/lex_glue/medmcqa (총 24개)
# 하나 실패해도 나머지 실험은 계속 실행됨

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOG_FILE="${PROJECT_DIR}/logs/run_all_trimllm_0318.log"
mkdir -p "$(dirname "${LOG_FILE}")"

FAILED=()

run() {
    local dataset="$1" model_size="$2" num_drops="$3"
    local tag="${dataset} ${model_size} drop${num_drops} rec20"
    echo "========================================"
    echo "  [$(date '+%Y-%m-%d %H:%M:%S')] START: ${tag}"
    echo "========================================"
    if bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" \
            "${dataset}" "${model_size}" "${num_drops}" 20 0318; then
        echo "  [$(date '+%Y-%m-%d %H:%M:%S')] DONE : ${tag}"
    else
        echo "  [$(date '+%Y-%m-%d %H:%M:%S')] FAILED: ${tag}"
        FAILED+=("${tag}")
    fi
    echo ""
}

{
# ── 1b ──────────────────────────────────────────────────────────────────────
run piqa     1b 1
run sciq     1b 1
run lex_glue 1b 1
run medmcqa  1b 1

run piqa     1b 2
run sciq     1b 2
run lex_glue 1b 2
run medmcqa  1b 2

run piqa     1b 3
run sciq     1b 3
run lex_glue 1b 3
run medmcqa  1b 3

# ── 3b ──────────────────────────────────────────────────────────────────────
run piqa     3b 1
run sciq     3b 1
run lex_glue 3b 1
run medmcqa  3b 1

run piqa     3b 2
run sciq     3b 2
run lex_glue 3b 2
run medmcqa  3b 2

run piqa     3b 3
run sciq     3b 3
run lex_glue 3b 3
run medmcqa  3b 3

echo "========================================"
echo "  [$(date '+%Y-%m-%d %H:%M:%S')] ALL DONE (24 experiments)"
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "  FAILED (${#FAILED[@]}):"
    for f in "${FAILED[@]}"; do echo "    - ${f}"; done
else
    echo "  모든 실험 성공"
fi
echo "========================================"
} 2>&1 | tee "${LOG_FILE}"
