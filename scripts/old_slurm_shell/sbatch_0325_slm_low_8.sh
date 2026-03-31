#!/bin/bash
# 사용법:
#   sbatch scripts/sbatch_8b.sh                                      # 기본값
#   sbatch --export=ALL,BATCH_SIZE=8 scripts/sbatch_8b.sh            # 배치 사이즈만 변경
#   sbatch --export=ALL,BATCH_SIZE=8,ACCUM_STEPS=2 scripts/sbatch_8b.sh  # 배치+어큐뮬 변경
#   sbatch --export=ALL,DATE_TAG=0325,BATCH_SIZE=8 scripts/sbatch_8b.sh  # 날짜+배치 동시
#
# 8b 기본값: LoRA PER_DEVICE_BATCH=2/GRAD_ACCUM=4, Full FT PER_DEVICE_BATCH=1/GRAD_ACCUM=16
#SBATCH --job-name=8b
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
export HF_HOME="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune/.cache/huggingface"

cd "${PROJECT_ROOT}"

# GPU 접근 확인
/opt/venv/bin/python -c "import torch; n=torch.cuda.device_count(); print(f'[GPU CHECK] cuda={torch.cuda.is_available()}, devices={n}'); [print(f'  GPU{i}: {torch.cuda.get_device_name(i)}') for i in range(n)]"

# NFS root squashing 대응: 권한 보장
# chmod -R 777 "${HF_HOME}/" 2>/dev/null || true
# chmod -R 777 "${PROJECT_ROOT}/logs/" 2>/dev/null || true
# chmod -R 777 "${PROJECT_ROOT}/output/" 2>/dev/null || true

DATE_TAG="${DATE_TAG:-$(date +%m%d)}"

bash "${SCRIPT_DIR}/run_train_full_mc.sh" piqa     8b "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  8b 1  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue  8b 1  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  8b 5  20 "${DATE_TAG}" || true
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue  8b 5  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  8b 15 20 "${DATE_TAG}" || true
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue  8b 15  20 "${DATE_TAG}" || true