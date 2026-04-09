#!/bin/bash
# sbatch_trimllm_8b_sweep.sh — TrimLLM 8B MLP Layer Drop Sweep
#
# Drop% → num_drops 변환 (Llama-3.1-8B: 32 layers):
#   5%→2, 10%→3, 15%→5, 20%→6, 30%→10,
#   50%→16, 60%→19, 70%→22, 80%→26, 90%→29
#
# Usage:
#   # 단일 데이터셋
#   sbatch --export=ALL,DATASET=medmcqa scripts/trimllm/sbatch_trimllm_8b_sweep.sh
#   sbatch --export=ALL,DATASET=piqa    scripts/trimllm/sbatch_trimllm_8b_sweep.sh
#   sbatch --export=ALL,DATASET=lex_glue scripts/trimllm/sbatch_trimllm_8b_sweep.sh
#
#   # 특정 drop만 실행 (쉼표 구분)
#   sbatch --export=ALL,DATASET=medmcqa,DROP_PCTS="50 70 90" scripts/trimllm/sbatch_trimllm_8b_sweep.sh
#
#   # recovery_epochs 변경 (기본값: 3)
#   sbatch --export=ALL,DATASET=medmcqa,RECOVERY_EPOCHS=5 scripts/trimllm/sbatch_trimllm_8b_sweep.sh
#
#SBATCH --job-name=trimllm_8b_sweep
#SBATCH --gres=gpu:4
#SBATCH --qos=qos-di-mid-low
#SBATCH --cpus-per-task=64
#SBATCH --mem=960G
#SBATCH --time=160:00:00
#SBATCH --output=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/trimllm_8b_%j.log
#SBATCH --error=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm/trimllm_8b_%j.log
#SBATCH --container-image=/lab-di/docker_img/suhee.yoon/medmcqa-env+latest.sqsh
#SBATCH --container-mounts=/lab-di:/lab-di,/nfsdata:/nfsdata
#SBATCH --container-workdir=/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune

set -euo pipefail

PROJECT_ROOT="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune"
RESULTS_ROOT="/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results"
SCRIPT="${PROJECT_ROOT}/scripts/trimllm/run_train_layerdrop_trimllm.sh"

export HF_HOME="${PROJECT_ROOT}/.cache/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_DISABLED=true

# ── 설정 ──────────────────────────────────────────────────────────────────────
DATASET="${DATASET:-medmcqa}"
MODEL_SIZE="8b"
DROP_METHOD="zerofreeze"
RECOVERY_EPOCHS="${RECOVERY_EPOCHS:-20}"
DATE_TAG="${DATE_TAG:-$(date +%m%d)}"

# 기본: 전체 drop 수준 (5%→2, 10%→3, 15%→5, 20%→6, 30%→10,
#                        50%→16, 60%→19, 70%→22, 80%→26, 90%→29)
# DROP_PCTS 환경변수로 override 가능 (예: "50 70 90")
DROP_PCTS="${DROP_PCTS:-5 10 15 20 30 50 60 70 80 90}"

# Llama-3.1-8B: 32 layers
declare -A PCT_TO_DROPS
PCT_TO_DROPS[5]=2
PCT_TO_DROPS[10]=3
PCT_TO_DROPS[15]=5
PCT_TO_DROPS[20]=6
PCT_TO_DROPS[30]=10
PCT_TO_DROPS[50]=16
PCT_TO_DROPS[60]=19
PCT_TO_DROPS[70]=22
PCT_TO_DROPS[80]=26
PCT_TO_DROPS[90]=29

# ── GPU 확인 ──────────────────────────────────────────────────────────────────
if   [ -x "/opt/venv/bin/python" ];              then PYTHON="/opt/venv/bin/python"
elif [ -x "${HOME}/venvs/medtrain/bin/python" ]; then PYTHON="${HOME}/venvs/medtrain/bin/python"
else                                                  PYTHON="python3"
fi

"${PYTHON}" -c "
import torch
n = torch.cuda.device_count()
print(f'[GPU CHECK] cuda={torch.cuda.is_available()}, devices={n}')
for i in range(n):
    print(f'  GPU{i}: {torch.cuda.get_device_name(i)}')
"

mkdir -p "${RESULTS_ROOT}/logs/slurm"

echo "=========================================="
echo "  TrimLLM 8B MLP Layer Drop Sweep"
echo "  dataset         : ${DATASET}"
echo "  model           : ${MODEL_SIZE} (32 layers)"
echo "  drop_method     : ${DROP_METHOD}"
echo "  recovery_epochs : ${RECOVERY_EPOCHS}"
echo "  date_tag        : ${DATE_TAG}"
echo "  drop %% levels  : ${DROP_PCTS}"
echo "=========================================="

# ── 스윕 실행 ─────────────────────────────────────────────────────────────────
SKIPPED=()
DONE=()
FAILED=()

for PCT in ${DROP_PCTS}; do
    NUM_DROPS="${PCT_TO_DROPS[${PCT}]}"

    # 출력 디렉토리 (run_train_layerdrop_trimllm.sh와 동일한 naming)
    OUTPUT_DIR="${RESULTS_ROOT}/output/layerdrop_trimllm/${MODEL_SIZE}/${DATASET}/output_trimllm_${DATASET}_${MODEL_SIZE}_${DROP_METHOD}_drop${NUM_DROPS}_rec${RECOVERY_EPOCHS}_${DATE_TAG}"

    echo ""
    echo "------------------------------------------"
    echo "  Drop ${PCT}%  (num_drops=${NUM_DROPS})"
    echo "  Output: ${OUTPUT_DIR}"
    echo "------------------------------------------"

    # ── skip 조건: checkpoint + eval_step*.log 둘 다 확인 ──────────────────────
    # checkpoint 있음 + eval 있음 → 완전 SKIP
    # checkpoint 있음 + eval 없음 → 학습 SKIP, eval만 재실행
    # checkpoint 없음            → 학습 + eval 전체 실행
    EXISTING_OUTPUT=""
    EXISTING_LOG=""
    for candidate in "${RESULTS_ROOT}/output/layerdrop_trimllm/${MODEL_SIZE}/${DATASET}/output_trimllm_${DATASET}_${MODEL_SIZE}_${DROP_METHOD}_drop${NUM_DROPS}_rec"*; do
        [ -d "${candidate}" ] || continue
        if ls "${candidate}"/checkpoint-* &>/dev/null 2>&1; then
            EXISTING_OUTPUT="${candidate}"
            break
        fi
    done
    if [ -n "${EXISTING_OUTPUT}" ]; then
        # 대응하는 logs 디렉토리 이름 추출 (output → logs)
        OUT_BASENAME="$(basename "${EXISTING_OUTPUT}")"
        LOG_BASENAME="${OUT_BASENAME/output_trimllm/logs_trimllm}"
        EXISTING_LOG="${RESULTS_ROOT}/logs/layerdrop_trimllm/${MODEL_SIZE}/${DATASET}/${LOG_BASENAME}"

        if ls "${EXISTING_LOG}"/eval_step*.log &>/dev/null 2>&1; then
            echo "  [SKIP] 학습+eval 모두 완료: $(basename "${EXISTING_OUTPUT}")"
            SKIPPED+=("${PCT}% (drop${NUM_DROPS})")
            continue
        else
            echo "  [EVAL-ONLY] checkpoint 있음, eval 누락 → eval만 재실행"
            echo "    output : ${EXISTING_OUTPUT}"
            echo "    logdir : ${EXISTING_LOG}"
            mkdir -p "${EXISTING_LOG}"
            MODEL_PATH="${PROJECT_ROOT}/models/Llama-3.1-${MODEL_SIZE^^}"
            for ckpt_path in "${EXISTING_OUTPUT}"/checkpoint-*/; do
                step="${ckpt_path##*checkpoint-}"; step="${step%/}"
                out_file="${EXISTING_LOG}/eval_step${step}.log"
                [ -f "${out_file}" ] && { echo "    [skip eval] step${step}"; continue; }
                echo "    [eval] step${step}..."
                if [ "${DATASET}" = "medmcqa" ]; then
                    "${PYTHON}" "${PROJECT_ROOT}/eval/eval_base.py" \
                        --model "${ckpt_path%/}" \
                        --tokenizer "${MODEL_PATH}" \
                        --split validation \
                        2>&1 | tee "${out_file}"
                else
                    "${PYTHON}" "${PROJECT_ROOT}/eval/eval_mc.py" \
                        --dataset "${DATASET}" \
                        --model "${ckpt_path%/}" \
                        --tokenizer "${MODEL_PATH}" \
                        2>&1 | tee "${out_file}"
                fi
            done
            DONE+=("${PCT}% (drop${NUM_DROPS}) [eval-only]")
            continue
        fi
    fi

    echo "  [RUN] 학습 시작..."
    if bash "${SCRIPT}" \
        "${DATASET}" \
        "${MODEL_SIZE}" \
        "${NUM_DROPS}" \
        "${RECOVERY_EPOCHS}" \
        "${DATE_TAG}" \
        "${DROP_METHOD}"; then
        echo "  [DONE] drop${NUM_DROPS} 완료"
        DONE+=("${PCT}% (drop${NUM_DROPS})")
    else
        echo "  [FAIL] drop${NUM_DROPS} 실패 (종료 코드 $?)"
        FAILED+=("${PCT}% (drop${NUM_DROPS})")
    fi
done

# ── 최종 요약 ─────────────────────────────────────────────────────────────────
echo ""
echo "=========================================="
echo "  스윕 완료 요약 — ${DATASET} 8B TrimLLM"
echo "=========================================="
echo "  완료: ${#DONE[@]}개   ${DONE[*]:-없음}"
echo "  스킵: ${#SKIPPED[@]}개  ${SKIPPED[*]:-없음}"
echo "  실패: ${#FAILED[@]}개  ${FAILED[*]:-없음}"
echo "=========================================="
