#!/bin/bash
# setup_env.sh — 새 도커에서 medeval / medtrain 가상환경 세팅
#
# Usage:
#   bash setup_env.sh            # 두 환경 모두 생성
#   bash setup_env.sh medeval    # 평가용만
#   bash setup_env.sh medtrain   # 학습용만

set -euo pipefail

TARGET="${1:-all}"

# Python 3.9 경로 탐색 (trimllm conda env 우선, 없으면 시스템)
if [ -f "/opt/conda/envs/trimllm/bin/python" ]; then
    BASE_PYTHON="/opt/conda/envs/trimllm/bin/python"
    USE_SYSTEM_SITE="--system-site-packages"   # torch 등 재활용
    echo "Base: trimllm conda env (system-site-packages 재활용)"
else
    BASE_PYTHON="$(which python3.9 2>/dev/null || which python3)"
    USE_SYSTEM_SITE=""
    echo "Base: system python (torch 별도 설치 필요)"
fi

VENV_DIR="${HOME}/venvs"
mkdir -p "${VENV_DIR}"

install_env() {
    local NAME="$1"
    local VENV="${VENV_DIR}/${NAME}"

    echo ""
    echo "=== Creating ${NAME} ==="
    ${BASE_PYTHON} -m venv ${USE_SYSTEM_SITE} "${VENV}"

    # trimllm 없는 환경이면 torch 먼저 설치
    if [ -z "${USE_SYSTEM_SITE}" ]; then
        echo "Installing torch..."
        "${VENV}/bin/pip" install torch --index-url https://download.pytorch.org/whl/cu118 -q
    fi

    echo "Installing core packages..."
    "${VENV}/bin/pip" install \
        "transformers==4.57.6" \
        "peft==0.17.1" \
        "accelerate==1.10.1" \
        "datasets==2.18.0" \
        "safetensors==0.4.3" \
        "tokenizers==0.22.2" \
        "huggingface_hub==0.36.2" \
        "tqdm==4.66.2" \
        -q

    echo "Done: ${VENV}/bin/python"
    "${VENV}/bin/python" -c "import transformers, peft, accelerate; print(f'  transformers={transformers.__version__}, peft={peft.__version__}, accelerate={accelerate.__version__}')"
}

case "${TARGET}" in
    medeval) install_env medeval ;;
    medtrain) install_env medtrain ;;
    all)
        install_env medeval
        install_env medtrain
        ;;
    *)
        echo "Usage: bash setup_env.sh [medeval|medtrain|all]"
        exit 1
        ;;
esac

echo ""
echo "=== 완료 ==="
echo "평가: ~/venvs/medeval/bin/python eval.py ..."
echo "학습: ~/venvs/medtrain/bin/python train.py ..."
