#!/bin/bash
# setup_layerdrop_env.sh — full FT / LoRA / LayerDrop 전용 conda 환경 생성
#
# trimllm에서 실제 동작 확인된 버전만 설치 (불필요한 패키지 제외)
#
# 사용법:
#   bash setup_layerdrop_env.sh
#
# 생성 환경:  medlayerdrop  (Python 3.9, CUDA 12.8)
# 활성화:     conda activate medlayerdrop

set -euo pipefail

ENV_NAME="medlayerdrop"

echo "=========================================="
echo "  환경 생성: ${ENV_NAME}"
echo "  Python 3.9 / CUDA 12.8 / trimllm 검증 버전"
echo "=========================================="

# ── conda 환경 생성 ────────────────────────────────────────────────────────────
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "이미 존재하는 환경: ${ENV_NAME}"
    echo "재생성하려면: conda env remove -n ${ENV_NAME} 후 재실행"
    exit 0
fi

conda create -y -n "${ENV_NAME}" python=3.9

# ── PyTorch (CUDA 12.8) ───────────────────────────────────────────────────────
echo ""
echo "[1/4] PyTorch 2.8.0 + CUDA 12.8..."
conda run -n "${ENV_NAME}" pip install \
    torch==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu128

# ── 학습 핵심 패키지 (trimllm 검증 버전) ──────────────────────────────────────
echo ""
echo "[2/4] transformers / peft / datasets / accelerate..."
conda run -n "${ENV_NAME}" pip install \
    "transformers==4.31.0" \
    "peft==0.3.0" \
    "datasets==2.18.0" \
    "accelerate==1.10.1" \
    "tokenizers==0.13.3"

# ── optimizer / 유틸 ──────────────────────────────────────────────────────────
echo ""
echo "[3/4] bitsandbytes / evaluate / sentencepiece..."
conda run -n "${ENV_NAME}" pip install \
    "bitsandbytes==0.48.2" \
    "evaluate==0.4.1" \
    "sentencepiece==0.2.0" \
    "protobuf==4.25.3" \
    "numpy==1.26.4" \
    "scipy==1.13.0"

# ── 시각화 ────────────────────────────────────────────────────────────────────
echo ""
echo "[4/4] matplotlib..."
conda run -n "${ENV_NAME}" pip install matplotlib

# ── 설치 확인 ─────────────────────────────────────────────────────────────────
echo ""
echo "=========================================="
echo "  설치 확인"
echo "=========================================="
conda run -n "${ENV_NAME}" python -c "
import torch, transformers, peft, datasets, accelerate, bitsandbytes
print(f'torch         {torch.__version__}  (CUDA {torch.version.cuda})')
print(f'transformers  {transformers.__version__}')
print(f'peft          {peft.__version__}')
print(f'datasets      {datasets.__version__}')
print(f'accelerate    {accelerate.__version__}')
print(f'bitsandbytes  {bitsandbytes.__version__}')
print(f'GPU available : {torch.cuda.is_available()}')
print(f'GPU count     : {torch.cuda.device_count()}')
"

echo ""
echo "=========================================="
echo "  완료!"
echo ""
echo "  활성화:"
echo "    conda activate ${ENV_NAME}"
echo ""
echo "  실행 예시:"
echo "    bash run_train_full_mc.sh piqa 1b 0316"
echo "    bash run_train_mc.sh piqa 1b 0316"
echo "    bash run_train_layerdrop.sh piqa 1b zerofreeze 2 0316"
echo "=========================================="
