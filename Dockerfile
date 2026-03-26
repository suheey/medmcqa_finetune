# ── Base ───────────────────────────────────────────────────────────────────────
# PyTorch cu128 wheel이 CUDA 라이브러리를 포함 → python:slim으로 충분
FROM python:3.10-slim

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# ── OS 패키지 + Node.js (Claude Code 용) ──────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        wget \
        curl \
        ca-certificates \
        nodejs \
        npm \
        tmux \
        procps \
    && rm -rf /var/lib/apt/lists/*

# ── Claude Code 설치 ───────────────────────────────────────────────────────────
RUN npm install -g @anthropic-ai/claude-code

# ── uv 설치 ────────────────────────────────────────────────────────────────────
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# ── 빌드 컨텍스트 복사 ─────────────────────────────────────────────────────────
WORKDIR /build
COPY pyproject.toml uv.lock ./

# ── /opt/venv 생성 + 패키지 설치 ──────────────────────────────────────────────
# --frozen         : uv.lock 그대로 설치 (버전 변경 불가)
# --no-install-project : 이 pyproject.toml 자체를 패키지로 설치하지 않음
# UV_PROJECT_ENVIRONMENT : venv 경로를 /opt/venv로 지정
RUN uv venv /opt/venv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
RUN uv sync --frozen --no-install-project

# ── 환경 변수 ──────────────────────────────────────────────────────────────────
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENV HF_HOME=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/.cache/huggingface

# ── 설치 검증 ──────────────────────────────────────────────────────────────────
RUN python -c "\
import torch, transformers, peft, accelerate, bitsandbytes; \
print('torch', torch.__version__, '| cuda', torch.version.cuda); \
print('transformers', transformers.__version__, \
      '| peft', peft.__version__, \
      '| accelerate', accelerate.__version__, \
      '| bitsandbytes', bitsandbytes.__version__)"

# ── Entrypoint: 컨테이너 시작 시 ~/venvs/medtrain → /opt/venv 링크 자동 생성 ──
COPY scripts/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

# ── 런타임: 코드는 마운트로 주입 (이미지에 코드 미포함) ──────────────────────────
WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["bash"]
