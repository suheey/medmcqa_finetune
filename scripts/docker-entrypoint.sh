#!/bin/bash
# 컨테이너 시작 시 자동 설정:
#   1. ~/venvs/medtrain → /opt/venv 심볼릭 링크
#   2. Claude Code 인증 파일 → NFS 심볼릭 링크 (로그인 없이 바로 사용)

NFS_HOME="/lab-di/nfsdata/home/suhee.yoon"

# ── 1. Python venv 링크 ────────────────────────────────────────────────────────
VENV_BIN="${HOME}/venvs/medtrain/bin"
if [ ! -x "${VENV_BIN}/python" ]; then
    mkdir -p "${VENV_BIN}"
    ln -sf /opt/venv/bin/python   "${VENV_BIN}/python"
    ln -sf /opt/venv/bin/torchrun "${VENV_BIN}/torchrun"
fi

# ── 2. Claude Code 인증 → NFS 파일로 링크 ─────────────────────────────────────
if [ -f "${NFS_HOME}/.claude.json" ]; then
    ln -sf "${NFS_HOME}/.claude.json" "${HOME}/.claude.json"
fi
if [ -f "${NFS_HOME}/.claude/.credentials.json" ]; then
    mkdir -p "${HOME}/.claude"
    ln -sf "${NFS_HOME}/.claude/.credentials.json" "${HOME}/.claude/.credentials.json"
fi

exec "$@"
