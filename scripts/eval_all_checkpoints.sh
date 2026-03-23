#!/bin/bash
# eval_all_checkpoints.sh
# output/full, output/lora, output/layerdrop 의 모든 체크포인트를 평가하고
# 결과를 logs/full, logs/lora, logs/layerdrop 에 eval_step{STEP}.log 로 저장
# 이미 평가된 체크포인트는 스킵
#
# Usage:
#   bash eval_all_checkpoints.sh              # 전체 평가
#   bash eval_all_checkpoints.sh full         # full 만
#   bash eval_all_checkpoints.sh lora         # lora 만
#   bash eval_all_checkpoints.sh layerdrop    # layerdrop 만

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [ -z "${PYTHON:-}" ]; then
    if   [ -x "/opt/venv/bin/python" ];                then PYTHON="/opt/venv/bin/python"
    elif [ -x "${HOME}/venvs/medtrain/bin/python" ];   then PYTHON="${HOME}/venvs/medtrain/bin/python"
    elif [ -x "/opt/conda/envs/trimllm/bin/python" ];  then PYTHON="/opt/conda/envs/trimllm/bin/python"
    else                                                    PYTHON="python3"
    fi
fi
EVAL_PYTHON="${PYTHON}"

export HF_HOME=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/.cache/huggingface
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# ── 데이터셋·토크나이저 추론 ────────────────────────────────────────────────────
infer_dataset() {
    local name="$1"
    if   [[ "${name}" == *"medmcqa"* ]]; then echo "medmcqa"
    elif [[ "${name}" == *"piqa"*    ]]; then echo "piqa"
    elif [[ "${name}" == *"sciq"*    ]]; then echo "sciq"
    elif [[ "${name}" == *"lex_glue"* ]]; then echo "lex_glue"
    else echo ""
    fi
}

infer_tokenizer() {
    local name="$1"
    if   [[ "${name}" == *"7b"* ]]; then echo "${PROJECT_DIR}/models/llama-7b"
    elif [[ "${name}" == *"3b"* ]]; then echo "${PROJECT_DIR}/models/Llama-3.2-3B"
    else                                  echo "${PROJECT_DIR}/models/Llama-3.2-1B"
    fi
}

# ── 단일 output 디렉토리의 모든 체크포인트 평가 ─────────────────────────────────
eval_all_in_dir() {
    local out_dir="$1"   # 절대경로
    local log_dir="$2"   # 절대경로
    local dataset="$3"
    local tokenizer="$4"

    if [ -z "${dataset}" ]; then
        echo "  [skip] $(basename ${out_dir}) — dataset 추론 불가, 스킵"
        return 0
    fi

    mkdir -p "${log_dir}"

    local found_ckpt=0
    for ckpt_path in "${out_dir}"/checkpoint-*/; do
        [ -d "${ckpt_path}" ] || continue
        local ckpt_name
        ckpt_name="$(basename "${ckpt_path}")"
        [[ "${ckpt_name}" == *"early"* ]] && continue
        local step="${ckpt_name##checkpoint-}"
        [[ "${step}" =~ ^[0-9]+$ ]] || continue

        found_ckpt=1
        local out_file="${log_dir}/eval_step${step}.log"

        if [ -f "${out_file}" ]; then
            echo "  [skip] ${ckpt_name}  (이미 평가됨: ${out_file##${PROJECT_DIR}/})"
            continue
        fi

        echo "  [eval] ${ckpt_name}  dataset=${dataset}  tokenizer=$(basename ${tokenizer})..."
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

    if [ "${found_ckpt}" -eq 0 ]; then
        echo "  [skip] $(basename ${out_dir}) — 체크포인트 없음"
    fi
}

# ── 서브디렉토리 그룹별 처리 ─────────────────────────────────────────────────
eval_group() {
    local group="$1"   # full | lora | layerdrop
    local out_base="${PROJECT_DIR}/output/${group}"
    local log_base="${PROJECT_DIR}/logs/${group}"

    [ -d "${out_base}" ] || { echo "SKIP: ${out_base} 없음"; return 0; }

    echo ""
    echo "=========================================="
    echo "  그룹: ${group}"
    echo "=========================================="

    # output/{group}/{size}/{name}/ 구조 순회
    for size_dir in "${out_base}"/*/; do
        [ -d "${size_dir}" ] || continue
        local size
        size="$(basename "${size_dir}")"

        for out_dir in "${size_dir}"/*/; do
            [ -d "${out_dir}" ] || continue
            local dir_name
            dir_name="$(basename "${out_dir}")"

            # output_ → logs_ 로 접두사 교체하여 log_dir 결정
            local log_name="${dir_name/output_/logs_}"
            local log_dir="${log_base}/${size}/${log_name}"

            local dataset
            dataset="$(infer_dataset "${dir_name}")"
            local tokenizer
            tokenizer="$(infer_tokenizer "${dir_name}")"

            echo ""
            echo "  --- [${size}] ${dir_name}  [dataset=${dataset:-?}, tok=$(basename ${tokenizer})] ---"
            eval_all_in_dir "${out_dir%/}" "${log_dir}" "${dataset}" "${tokenizer}"
        done
    done
}

# ── 실행 ────────────────────────────────────────────────────────────────────────
TARGET="${1:-all}"

if [ "${TARGET}" = "all" ]; then
    eval_group full
    eval_group lora
    eval_group layerdrop
else
    eval_group "${TARGET}"
fi

echo ""
echo "=========================================="
echo "  전체 평가 완료."
echo "=========================================="
