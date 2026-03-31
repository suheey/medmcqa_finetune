#!/bin/bash
# Pipeline B (Adaptive) — Phase 2: reversed methods (median_rev / top10_rev / alive_rev)
#   activity 높은 layer → 더 많이 drop
#   순서: piqa → medmcqa → lex_glue, drop 5/10/15/20/30/50/90
#
# 사용법:
#   sbatch scripts/elastic/slurm/sbatch_adaptive_prune_sweep_reverse.sh
#
# 환경변수로 오버라이드:
#   sbatch --export=ALL,MODEL_SIZE=1b   scripts/elastic/slurm/sbatch_adaptive_prune_sweep_reverse.sh
#   sbatch --export=ALL,DATASETS=piqa  scripts/elastic/slurm/sbatch_adaptive_prune_sweep_reverse.sh
#
#SBATCH --job-name=adaptive_reverse
#SBATCH --gres=gpu:4
#SBATCH --qos=qos-di-mid-low
#SBATCH --cpus-per-task=64
#SBATCH --mem=960G
#SBATCH --time=96:00:00
#SBATCH --output=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/slurm_%j_%x.log
#SBATCH --error=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/slurm_%j_%x.log
#SBATCH --container-image=/lab-di/docker_img/suhee.yoon/medmcqa-env+latest.sqsh
#SBATCH --container-mounts=/lab-di:/lab-di,/nfsdata:/nfsdata
#SBATCH --container-workdir=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune

umask 000  # 이후 생성되는 모든 파일/디렉토리 권한을 777로

PROJECT_ROOT="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune"
ELASTIC_SCRIPT_DIR="${PROJECT_ROOT}/scripts/elastic"
RESULTS_DIR="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results"
export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "${PROJECT_ROOT}"

/opt/venv/bin/python -c "import torch; n=torch.cuda.device_count(); print(f'[GPU CHECK] cuda={torch.cuda.is_available()}, devices={n}'); [print(f'  GPU{i}: {torch.cuda.get_device_name(i)}') for i in range(n)]"

chmod -R 777 "${HF_HOME}/" 2>/dev/null || true
chmod -R 777 "${RESULTS_DIR}/" 2>/dev/null || true

# NFS stale file handle 방지: 실행 스크립트를 로컬 /tmp로 복사
RUNNER_LOCAL="/tmp/run_adaptive_prune_recover_$$.sh"
cp "${ELASTIC_SCRIPT_DIR}/run_adaptive_prune_recover.sh" "${RUNNER_LOCAL}"
chmod 777 "${RUNNER_LOCAL}"

DATE_TAG="${DATE_TAG:-$(date +%m%d)}"
MODEL_SIZE="${MODEL_SIZE:-1b}"
DATASETS="${DATASETS:-piqa,medmcqa,lex_glue}"
DROP_STEPS="${DROP_STEPS:-5,10,15,20,30,50,90}"
RECOVER_EPOCHS="${RECOVER_EPOCHS:-3}"
N_SAMPLES="${N_SAMPLES:-500}"

case "${MODEL_SIZE}" in
    8b) BATCH_SIZE="${BATCH_SIZE:-2}"; ACCUM_STEPS="${ACCUM_STEPS:-8}" ;;
    3b) BATCH_SIZE="${BATCH_SIZE:-4}"; ACCUM_STEPS="${ACCUM_STEPS:-4}" ;;
    *)  BATCH_SIZE="${BATCH_SIZE:-8}"; ACCUM_STEPS="${ACCUM_STEPS:-2}" ;;
esac

declare -A FT_MODEL
FT_MODEL["1b:piqa"]="${RESULTS_DIR}/output/full/1b/piqa/output_full_piqa_1b_0314"
FT_MODEL["1b:medmcqa"]="${RESULTS_DIR}/output/full/1b/medmcqa/output_full_medmcqa_1b_0315"
FT_MODEL["1b:lex_glue"]="${RESULTS_DIR}/output/full/1b/lex_glue/output_full_lex_glue_1b"
FT_MODEL["3b:piqa"]="${RESULTS_DIR}/output/full/3b/piqa/output_full_piqa_3b_0318"
FT_MODEL["3b:medmcqa"]="${RESULTS_DIR}/output/full/3b/medmcqa/output_full_medmcqa_3b_0318"
FT_MODEL["3b:lex_glue"]="${RESULTS_DIR}/output/full/3b/lex_glue/output_full_lex_glue_3b_0318"
FT_MODEL["8b:piqa"]="${RESULTS_DIR}/output/full/8b/piqa/output_full_piqa_8b_0326"
FT_MODEL["8b:medmcqa"]="${RESULTS_DIR}/output/full/8b/medmcqa/output_full_medmcqa_8b_0324"
FT_MODEL["8b:lex_glue"]="${RESULTS_DIR}/output/full/8b/lex_glue/output_full_lex_glue_8b_0324"

declare -A PRETRAINED
PRETRAINED["1b"]="${PROJECT_ROOT}/models/Llama-3.2-1B"
PRETRAINED["3b"]="${PROJECT_ROOT}/models/Llama-3.2-3B"
PRETRAINED["8b"]="${PROJECT_ROOT}/models/Llama-3.1-8B"

IFS=',' read -ra DATASET_LIST <<< "${DATASETS}"
IFS=',' read -ra DROP_LIST    <<< "${DROP_STEPS}"

METHODS=("median_rev" "top10_rev" "alive_rev")
TOTAL=$(( ${#METHODS[@]} * ${#DATASET_LIST[@]} * ${#DROP_LIST[@]} ))

echo "=================================================="
echo "  Pipeline B — Phase 2: reversed methods"
echo "  methods        : ${METHODS[*]}"
echo "  model_size     : ${MODEL_SIZE}"
echo "  datasets       : ${DATASETS}"
echo "  drop_steps     : ${DROP_STEPS}%"
echo "  recover_epochs : ${RECOVER_EPOCHS}"
echo "  date_tag       : ${DATE_TAG}"
echo "  total runs     : ${TOTAL}"
echo "  순서: dataset → method → drop"
echo "=================================================="

for DATASET in "${DATASET_LIST[@]}"; do
    echo ""
    echo "████████████████████████████████████████████████████████████"
    echo "  Dataset: ${DATASET}"
    echo "████████████████████████████████████████████████████████████"

    FT_KEY="${MODEL_SIZE}:${DATASET}"
    if [ -n "${FT_MODEL[$FT_KEY]+x}" ] && [ -e "${FT_MODEL[$FT_KEY]}" ]; then
        BASE_MODEL="${FT_MODEL[$FT_KEY]}"
        MODEL_SRC="FT"
    else
        BASE_MODEL="${PRETRAINED[$MODEL_SIZE]}"
        MODEL_SRC="pretrained"
    fi

    if [ ! -e "${BASE_MODEL}" ]; then
        echo "  [SKIP] Model not found: ${BASE_MODEL}"
        continue
    fi
    echo "  base_model: ${BASE_MODEL}  (${MODEL_SRC})"

    for METHOD in "${METHODS[@]}"; do
        echo ""
        echo "  ╔══════════════════════════════════════════════════════╗"
        echo "    [${DATASET}] Method: ${METHOD}"
        echo "  ╚══════════════════════════════════════════════════════╝"

        for DROP_PCT in "${DROP_LIST[@]}"; do
            RECOVER_DIR="${RESULTS_DIR}/output/elastic/method/${METHOD}/${DATASET}/drop${DROP_PCT}pct_${DATE_TAG}/recover_ep${RECOVER_EPOCHS}"
            EVAL_LOG="${RECOVER_DIR}/eval_final.log"

            if [ -f "${EVAL_LOG}" ] && grep -q "Accuracy" "${EVAL_LOG}" 2>/dev/null; then
                echo "  [SKIP] ${DATASET}/${METHOD} drop${DROP_PCT}% already done"
                continue
            fi

            echo ""
            echo "  ── [${DATASET}] [${METHOD}] drop ${DROP_PCT}% ──"

            ADAPTIVE_METHOD="${METHOD}" \
            PROJECT_DIR="${PROJECT_ROOT}" \
            RESULTS_DIR="${RESULTS_DIR}" \
            BATCH_SIZE="${BATCH_SIZE}" \
            ACCUM_STEPS="${ACCUM_STEPS}" \
            N_SAMPLES="${N_SAMPLES}" \
            bash "${RUNNER_LOCAL}" \
                "${DATASET}" \
                "${DROP_PCT}" \
                "${RECOVER_EPOCHS}" \
                "${DATE_TAG}" \
                "${BASE_MODEL}"
        done
    done
done

echo ""
echo "=================================================="
echo "  Phase 2 (reversed) Done  |  Date: ${DATE_TAG}"
echo "  model: ${MODEL_SIZE}  datasets: ${DATASETS}"
echo "=================================================="
