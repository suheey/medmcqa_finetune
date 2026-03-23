#!/bin/bash
# Llama 3.2 1B / 3B / 8B 모델 다운로드
# 저장 위치: /nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/models/

set -euo pipefail

MODELS_DIR="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/models"
PYTHON="/opt/venv/bin/python"

# ── HF 토큰 ───────────────────────────────────────────────────────────────────
TOKEN_FILE="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/config/hf_token.txt"

if [ -z "${HF_TOKEN:-}" ]; then
    if [ -f "${TOKEN_FILE}" ]; then
        HF_TOKEN="$(cat "${TOKEN_FILE}")"
    else
        echo "토큰 파일이 없습니다. 아래 파일에 토큰을 넣어두세요:"
        echo "  ${TOKEN_FILE}"
        echo ""
        echo "또는 직접 입력:"
        read -r -s HF_TOKEN
        echo ""
    fi
fi

mkdir -p "${MODELS_DIR}"

# ── 다운로드 함수 ──────────────────────────────────────────────────────────────
# tokenizer.json 으로 완전한 다운로드 여부 확인 (config.json은 symlink 없이 존재해서 불충분)
download_model() {
    local repo_id="$1"
    local local_dir="$2"
    if [ -f "${local_dir}/tokenizer.json" ] && [ ! -L "${local_dir}/tokenizer.json" ]; then
        echo "[skip] 이미 존재: ${local_dir}"
        return
    fi
    echo "[download] ${repo_id} → ${local_dir}"
    "${PYTHON}" -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='${repo_id}',
    local_dir='${local_dir}',
    token='${HF_TOKEN}',
    local_dir_use_symlinks=False,
    ignore_patterns=['*.pt', 'original/*'],
)
print('완료: ${local_dir}')
"
}

download_model "meta-llama/Llama-3.2-1B" "${MODELS_DIR}/Llama-3.2-1B"
download_model "meta-llama/Llama-3.2-3B" "${MODELS_DIR}/Llama-3.2-3B"
download_model "huggyllama/llama-7b"      "${MODELS_DIR}/llama-7b"

echo ""
echo "모든 모델 다운로드 완료: ${MODELS_DIR}"
ls -lh "${MODELS_DIR}"
