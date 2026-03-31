#!/bin/bash
# 컨테이너 시작 시 자동 설정:
#   Claude Code 인증 파일 → NFS 심볼릭 링크 (로그인 없이 바로 사용)

NFS_HOME="/nfsdata/home/suhee.yoon"

# ── Claude Code 인증 → NFS 파일로 링크 ────────────────────────────────────────
if [ -f "${NFS_HOME}/.claude.json" ]; then
    ln -sf "${NFS_HOME}/.claude.json" "${HOME}/.claude.json"
fi
if [ -f "${NFS_HOME}/.claude/.credentials.json" ]; then
    mkdir -p "${HOME}/.claude"
    ln -sf "${NFS_HOME}/.claude/.credentials.json" "${HOME}/.claude/.credentials.json"
fi

exec "$@"
