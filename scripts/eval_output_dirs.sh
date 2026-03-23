#!/bin/bash
# eval_output_dirs.sh
# output_full_* 폴더의 체크포인트를 평가하고 결과를 logs/ 에 저장
set -euo pipefail

if [ -z "${PYTHON:-}" ]; then
    if   [ -x "/opt/venv/bin/python" ];                then PYTHON="/opt/venv/bin/python"
    elif [ -x "${HOME}/venvs/medtrain/bin/python" ];   then PYTHON="${HOME}/venvs/medtrain/bin/python"
    elif [ -x "/opt/conda/envs/trimllm/bin/python" ];  then PYTHON="/opt/conda/envs/trimllm/bin/python"
    else                                                    PYTHON="python3"
    fi
fi
EVAL_PYTHON="${PYTHON}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

eval_dir() {
    local out_dir="$1"
    local log_dir="$2"
    local dataset="$3"
    local tokenizer="$4"

    mkdir -p "${log_dir}"

    echo ""
    echo "=============================="
    echo "  ${out_dir##*/}  [${dataset}]"
    echo "=============================="

    for ckpt_path in "${out_dir}"/checkpoint-*/; do
        [ -d "${ckpt_path}" ] || continue
        local ckpt_name
        ckpt_name="$(basename "${ckpt_path}")"
        [[ "${ckpt_name}" == *"early"* ]] && continue

        local step="${ckpt_name##checkpoint-}"
        local out_file="${log_dir}/eval_step${step}.log"

        if [ -f "${out_file}" ]; then
            echo "  [skip] ${ckpt_name} (이미 평가됨)"
            continue
        fi

        echo "  [eval] ${ckpt_name} ..."
        if [ "${dataset}" = "medmcqa" ]; then
            "${EVAL_PYTHON}" "${PROJECT_DIR}/eval/eval_base.py" \
                --model "${ckpt_path%/}" \
                --tokenizer "${tokenizer}" \
                --split validation \
                2>&1 | tee "${out_file}"
        else
            "${EVAL_PYTHON}" "${PROJECT_DIR}/eval/eval_mc.py" \
                --dataset "${dataset}" \
                --model "${ckpt_path%/}" \
                --tokenizer "${tokenizer}" \
                2>&1 | tee "${out_file}"
        fi
    done

    echo ""
    echo "  결과 저장: ${log_dir}/"
}

# ── piqa 1b ───────────────────────────────────────────────────────────────────
eval_dir \
    "${PROJECT_DIR}/output/full/1b/output_full_piqa_1b_0314" \
    "${PROJECT_DIR}/logs/full/1b/logs_full_piqa_1b_0314" \
    "piqa" \
    "${PROJECT_DIR}/models/Llama-3.2-1B"

# ── piqa 3b ───────────────────────────────────────────────────────────────────
eval_dir \
    "${PROJECT_DIR}/output/full/3b/output_full_piqa_3b_0314" \
    "${PROJECT_DIR}/logs/full/3b/logs_full_piqa_3b_0314" \
    "piqa" \
    "${PROJECT_DIR}/models/Llama-3.2-3B"

# ── sciq 1b ───────────────────────────────────────────────────────────────────
eval_dir \
    "${PROJECT_DIR}/output/full/1b/output_full_sciq_1b_0314" \
    "${PROJECT_DIR}/logs/full/1b/logs_full_sciq_1b_0314" \
    "sciq" \
    "${PROJECT_DIR}/models/Llama-3.2-1B"

# ── sciq 3b ───────────────────────────────────────────────────────────────────
eval_dir \
    "${PROJECT_DIR}/output/full/3b/output_full_sciq_3b_0314" \
    "${PROJECT_DIR}/logs/full/3b/logs_full_sciq_3b_0314" \
    "sciq" \
    "${PROJECT_DIR}/models/Llama-3.2-3B"

# ── lex_glue 3b ───────────────────────────────────────────────────────────────
eval_dir \
    "${PROJECT_DIR}/output/full/3b/output_full_lex_glue_3b_0314" \
    "${PROJECT_DIR}/logs/full/3b/logs_full_lex_glue_3b_0314" \
    "lex_glue" \
    "${PROJECT_DIR}/models/Llama-3.2-3B"

echo ""
echo "전체 평가 완료."
