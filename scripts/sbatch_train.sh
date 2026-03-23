#!/bin/bash
# ── Pyxis (NVIDIA Slurm) 학습 제출 스크립트 ──────────────────────────────────
#
# 사용법:
#   sbatch sbatch_train.sh lora      piqa   3b
#   sbatch sbatch_train.sh full      piqa   3b
#   sbatch sbatch_train.sh layerdrop piqa   3b [zerofreeze|identity] [recovery_epochs]
#
# Docker 없이 직접 실행:
#   PYTHON=/opt/conda/envs/trimllm/bin/python bash sbatch_train.sh lora piqa 3b

#SBATCH --job-name=medmcqa-train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

# ── Pyxis 컨테이너 설정 ────────────────────────────────────────────────────────
# docker build -t medmcqa-env . && enroot import -o medmcqa-env.sqsh dockerd://medmcqa-env:latest
#SBATCH --container-image=/lab-di/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/medmcqa-env.sqsh
#SBATCH --container-mounts=/lab-di/nfsdata:/lab-di/nfsdata
#SBATCH --container-workdir=/lab-di/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune

# ── 경로/Python ────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# NFS venv 우선 탐색 → 컨테이너 /opt/venv → 외부 환경변수 오버라이드 가능
NFS_VENV="/lab-di/nfsdata/home/suhee.yoon/venvs/medtrain/bin/python"
if [ -z "${PYTHON:-}" ]; then
    if   [ -x "${NFS_VENV}" ];            then export PYTHON="${NFS_VENV}"
    elif [ -x "/opt/venv/bin/python" ];   then export PYTHON="/opt/venv/bin/python"
    else                                       export PYTHON="python3"
    fi
fi

NGPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
NGPU="${NGPU:-1}"

# ── 인자 파싱 ──────────────────────────────────────────────────────────────────
TRAIN_TYPE="${1:-lora}"    # lora | full | layerdrop
DATASET="${2:-medmcqa}"    # piqa | sciq | lex_glue | medmcqa
MODEL_SIZE="${3:-3b}"      # 1b | 3b | 7b

echo "========================================"
echo "  Type     : ${TRAIN_TYPE}"
echo "  Dataset  : ${DATASET}"
echo "  Model    : ${MODEL_SIZE}"
echo "  GPUs     : ${NGPU}"
echo "  Python   : ${PYTHON}"
echo "========================================"

case "${TRAIN_TYPE}" in
    lora)
        NGPU="${NGPU}" bash "${SCRIPT_DIR}/run_train_mc.sh" \
            "${DATASET}" "${MODEL_SIZE}"
        ;;
    full)
        NGPU="${NGPU}" bash "${SCRIPT_DIR}/run_train_full_mc.sh" \
            "${DATASET}" "${MODEL_SIZE}"
        ;;
    layerdrop)
        DROP_METHOD="${4:-zerofreeze}"
        RECOVERY_EPOCHS="${5:-2}"
        NGPU="${NGPU}" bash "${SCRIPT_DIR}/run_train_layerdrop.sh" \
            "${DATASET}" "${MODEL_SIZE}" "${DROP_METHOD}" "${RECOVERY_EPOCHS}"
        ;;
    *)
        echo "ERROR: train_type은 lora | full | layerdrop 중 선택하세요."
        exit 1
        ;;
esac
