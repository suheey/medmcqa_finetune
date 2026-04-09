#!/bin/bash
#SBATCH --job-name=reg_prune
#SBATCH --gres=gpu:4
#SBATCH --qos=qos-di-mid-high
#SBATCH --cpus-per-task=64
#SBATCH --mem=960G
#SBATCH --time=120:00:00
#SBATCH --output=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/reg_prune_%j.log
#SBATCH --error=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/reg_prune_%j.log
#SBATCH --container-image=/lab-di/docker_img/suhee.yoon/medmcqa-env+latest.sqsh
#SBATCH --container-mounts=/lab-di:/lab-di,/nfsdata:/nfsdata
#SBATCH --container-workdir=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune

umask 000

PROJECT_ROOT="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune"
REG_PRUNE_SCRIPT_DIR="${PROJECT_ROOT}/scripts/reg_prune"
RESULTS_ROOT="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results"
export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "${PROJECT_ROOT}"

/opt/venv/bin/python -c "import torch; n=torch.cuda.device_count(); print(f'[GPU CHECK] cuda={torch.cuda.is_available()}, devices={n}'); [print(f'  GPU{i}: {torch.cuda.get_device_name(i)}') for i in range(n)]"

chmod -R 777 "${HF_HOME}/" 2>/dev/null || true
chmod -R 777 "${RESULTS_ROOT}/" 2>/dev/null || true

# NFS stale file handle 방지: runner 스크립트를 /tmp로 복사
RUNNER_LOCAL="/tmp/run_reg_prune_$$.sh"
cp "${REG_PRUNE_SCRIPT_DIR}/run_reg_prune.sh" "${RUNNER_LOCAL}"
chmod 777 "${RUNNER_LOCAL}"

# ── 인자 ──────────────────────────────────────────────────────────────────────
DATASET="${DATASET:-medmcqa}"
METHOD="${METHOD:-A}"
DROP_RATIOS="${DROP_RATIOS:-5 10 20 30 40 50 60 70 80 90}"
LAMBDAS="${LAMBDAS:-${LAMBDA:-1e-4}}"   # 공백 구분 여러 개 가능: "1e-4 5e-4 1e-3"

# ── 고정 하이퍼파라미터 ───────────────────────────────────────────────────────
TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
RECOVERY_EPOCHS="${RECOVERY_EPOCHS:-3}"
PRUNE_START_EPOCH="${PRUNE_START_EPOCH:-4}"
PRUNE_INTERVAL="${PRUNE_INTERVAL:-100}"
EMA_ALPHA="${EMA_ALPHA:-0.9}"
DATE_TAG="${DATE_TAG:-$(date +%m%d)}"

if [ "${DATASET}" = "medmcqa" ]; then
    PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-4}"; GRAD_ACCUM="${GRAD_ACCUM:-4}"
else
    PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-8}"; GRAD_ACCUM="${GRAD_ACCUM:-2}"
fi

echo "=========================================="
echo "  Reg-Prune SWEEP"
echo "  dataset     : ${DATASET}"
echo "  method      : ${METHOD}"
echo "  drop_ratios : ${DROP_RATIOS}"
echo "  lambdas     : ${LAMBDAS}"
echo "  total_epochs: ${TOTAL_EPOCHS}  (recovery: last ${RECOVERY_EPOCHS})"
echo "  prune_interval: ${PRUNE_INTERVAL}"
echo "  date_tag    : ${DATE_TAG}"
echo "=========================================="

for LAMBDA in ${LAMBDAS}; do
for DROP_PCT in ${DROP_RATIOS}; do
    echo ""
    echo "------------------------------------------"
    echo "  Lambda ${LAMBDA}  /  Drop ${DROP_PCT}%"
    echo "------------------------------------------"

    LOG_DIR="${RESULTS_ROOT}/logs/reg_prune/reg_prune_${DATASET}_method${METHOD}_p${DROP_PCT}pct_lam${LAMBDA}_${DATE_TAG}"

    if [ -f "${LOG_DIR}/eval_metrics.csv" ] && [ "$(wc -l < "${LOG_DIR}/eval_metrics.csv")" -gt 1 ]; then
        echo "  [SKIP] 이미 완료됨"
        continue
    fi

    PROJECT_ROOT="${PROJECT_ROOT}" \
    RESULTS_ROOT="${RESULTS_ROOT}" \
    DATASET="${DATASET}" \
    METHOD="${METHOD}" \
    TOTAL_EPOCHS="${TOTAL_EPOCHS}" \
    RECOVERY_EPOCHS="${RECOVERY_EPOCHS}" \
    PRUNE_START_EPOCH="${PRUNE_START_EPOCH}" \
    LAMBDA="${LAMBDA}" \
    PRUNE_INTERVAL="${PRUNE_INTERVAL}" \
    EMA_ALPHA="${EMA_ALPHA}" \
    PER_DEVICE_BATCH="${PER_DEVICE_BATCH}" \
    GRAD_ACCUM="${GRAD_ACCUM}" \
    DATE_TAG="${DATE_TAG}" \
    bash "${RUNNER_LOCAL}" \
        "${DROP_PCT}"
done
done

echo ""
echo "=========================================="
echo "  SWEEP 완료  (${DATASET}, Method ${METHOD})"
echo "=========================================="
