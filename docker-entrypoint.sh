#!/bin/bash
# 컨테이너 시작 시 ~/venvs/medtrain → /opt/venv 심볼릭 링크 자동 생성
# run_train*.sh 스크립트가 ~/venvs/medtrain/bin/python을 우선 탐색하므로,
# /opt/venv를 그 경로로 연결해둠

VENV_BIN="${HOME}/venvs/medtrain/bin"

if [ ! -x "${VENV_BIN}/python" ]; then
    mkdir -p "${VENV_BIN}"
    ln -sf /opt/venv/bin/python   "${VENV_BIN}/python"
    ln -sf /opt/venv/bin/torchrun "${VENV_BIN}/torchrun"
fi

exec "$@"
