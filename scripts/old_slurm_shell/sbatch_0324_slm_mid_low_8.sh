#!/bin/bash
# TrimLLM 미실행 실험 일괄 실행 (PIQA / LEX_GLUE / MEDMCQA)
#   sbatch scripts/sbatch_0324_slm_mid_low_8.sh
#   sbatch --export=ALL,DATE_TAG=0326 scripts/sbatch_0324_slm_mid_low_8.sh
#
#SBATCH --job-name=trimllm_missing
#SBATCH --gres=gpu:8
#SBATCH --qos=qos-di-mid-low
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

/opt/venv/bin/python -c "import torch; n=torch.cuda.device_count(); print(f'[GPU CHECK] cuda={torch.cuda.is_available()}, devices={n}'); [print(f'  GPU{i}: {torch.cuda.get_device_name(i)}') for i in range(n)]"

DATE_TAG="${DATE_TAG:-$(date +%m%d)}"

# ══════════════════════════════════════════════════════════════
# 1B — 미실행 / eval 미완료 => A100으로 돌림
# ══════════════════════════════════════════════════════════════
# # piqa: drop5 (eval 미완료로 재실행)
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" piqa     1b 5  20 "${DATE_TAG}" || true
# # lex_glue: drop1
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 1b 1  20 "${DATE_TAG}" || true
# # medmcqa: drop1, drop5, drop8
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  1b 1  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  1b 5  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  1b 8  20 "${DATE_TAG}" || true

# ══════════════════════════════════════════════════════════════
# 3B — 미실행 (drop10, drop15 전체 + lex_glue/medmcqa 일부)
# ══════════════════════════════════════════════════════════════
# piqa: drop10, drop15
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" piqa     3b 10 20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" piqa     3b 15 20 "${DATE_TAG}" || true
# lex_glue: drop3, drop5, drop8, drop10, drop15
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 3b 3  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 3b 5  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 3b 8  20 "${DATE_TAG}" || true
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 3b 10 20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 3b 15 20 "${DATE_TAG}" || true
# medmcqa: drop2, drop3, drop5, drop8, drop10, drop15
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  3b 2  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  3b 3  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  3b 5  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  3b 8  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  3b 10 20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  3b 15 20 "${DATE_TAG}" || true

# ══════════════════════════════════════════════════════════════
# 8B — 미실행
# ══════════════════════════════════════════════════════════════
# piqa: drop2, drop3, drop8 (drop1/5/10/15 완료)
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" piqa     8b 2  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" piqa     8b 3  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" piqa     8b 8  20 "${DATE_TAG}" || true
# lex_glue: 전체 => slm_mid_high_4
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 8b 1  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 8b 2  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 8b 3  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 8b 5  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 8b 8  20 "${DATE_TAG}" || true
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 8b 10 20 "${DATE_TAG}" || true
bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" lex_glue 8b 15 20 "${DATE_TAG}" || true
# medmcqa: 전체 => slm_low_4
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  8b 1  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  8b 2  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  8b 3  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  8b 5  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  8b 8  20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  8b 10 20 "${DATE_TAG}" || true
# bash "${SCRIPT_DIR}/run_train_layerdrop_trimllm.sh" medmcqa  8b 15 20 "${DATE_TAG}" || true
