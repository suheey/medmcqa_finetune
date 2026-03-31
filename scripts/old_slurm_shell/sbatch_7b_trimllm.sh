#!/bin/bash
# 7B (huggyllama/llama-7b) TrimLLM-style LayerDrop — piqa / lex_glue / medmcqa
#
# LLaMA-7B: 32개 transformer layer
# drop 설정: 1 / 5 / 10 layers, recovery 20 epochs
#
# 사용법:
#   sbatch scripts/slurm/sbatch_7b_trimllm.sh
#   sbatch --export=ALL,DATE_TAG=0326 scripts/slurm/sbatch_7b_trimllm.sh
#
#SBATCH --job-name=7b_trimllm
#SBATCH --gres=gpu:8
#SBATCH --qos=qos-di-low
#SBATCH --cpus-per-task=64
#SBATCH --mem=960G
#SBATCH --time=72:00:00
#SBATCH --output=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/slurm_%j.log
#SBATCH --error=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/slurm_%j.log
#SBATCH --container-image=/lab-di/docker_img/suhee.yoon/medmcqa-env+latest.sqsh
#SBATCH --container-mounts=/lab-di:/lab-di,/nfsdata:/nfsdata
#SBATCH --container-workdir=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune

PROJECT_ROOT="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune"
SCRIPT_DIR="${PROJECT_ROOT}/scripts"
export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "${PROJECT_ROOT}"

# GPU 접근 확인
/opt/venv/bin/python -c "import torch; n=torch.cuda.device_count(); print(f'[GPU CHECK] cuda={torch.cuda.is_available()}, devices={n}'); [print(f'  GPU{i}: {torch.cuda.get_device_name(i)}') for i in range(n)]"

chmod -R 777 "${HF_HOME}/" 2>/dev/null || true
chmod -R 777 "${PROJECT_ROOT}/logs/" 2>/dev/null || true
chmod -R 777 "${PROJECT_ROOT}/output/" 2>/dev/null || true

DATE_TAG="${DATE_TAG:-$(date +%m%d)}"

# ── TrimLLM LayerDrop (eval-loss 기준, 1/5/10 drop, recovery 20) ─────────────
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" piqa     7b 5  20 "${DATE_TAG}"
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 7b 1  20 "${DATE_TAG}" && \
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  7b 1  20 "${DATE_TAG}" && \
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" piqa     7b 5  20 "${DATE_TAG}" && \
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 7b 5  20 "${DATE_TAG}" && \
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  7b 5  20 "${DATE_TAG}" && \
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" piqa     7b 10 20 "${DATE_TAG}" && \
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 7b 10 20 "${DATE_TAG}" && \
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  7b 10 20 "${DATE_TAG}"
