#!/bin/bash
#SBATCH --job-name=layerdrop_3b_0323
#SBATCH --gres=gpu:8
#SBATCH --qos=qos-di-mid-low
#SBATCH --cpus-per-task=64
#SBATCH --mem=960G
#SBATCH --time=72:00:00
#SBATCH --output=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/logs/slurm/slurm_%j.log
#SBATCH --error=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/logs/slurm/slurm_%j.log
#SBATCH --container-image=/lab-di/docker_img/suhee.yoon/medmcqa-env+latest.sqsh
#SBATCH --container-mounts=/lab-di:/lab-di,/nfsdata:/nfsdata
#SBATCH --container-workdir=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune

export NGPU=8
PROJECT_ROOT="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune"
SCRIPT_DIR="${PROJECT_ROOT}/scripts"
export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"

cd "${PROJECT_ROOT}"

# NFS root squashing 대응: cache 디렉토리 권한 보장
chmod -R 777 "${PROJECT_ROOT}/.cache/huggingface/" 2>/dev/null || true

bash "${SCRIPT_DIR}/run_train_layerdrop.sh"          medmcqa  3b zerofreeze 20 0323 -1 "-3,-4" && \
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh"  piqa     3b 1 20 0323 && \
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh"  sciq     3b 1 20 0323 && \
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh"  lex_glue 3b 1 20 0323 && \
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh"  medmcqa  3b 1 20 0323 && \
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh"  piqa     3b 2 20 0323 && \
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh"  sciq     3b 2 20 0323 && \
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh"  lex_glue 3b 2 20 0323 && \
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh"  medmcqa  3b 2 20 0323 && \
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh"  piqa     3b 3 20 0323 && \
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh"  sciq     3b 3 20 0323 && \
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh"  lex_glue 3b 3 20 0323 && \
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh"  medmcqa  3b 3 20 0323
