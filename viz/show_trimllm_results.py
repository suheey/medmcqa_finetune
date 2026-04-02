"""
show_trimllm_results.py — TrimLLM layer-drop 결과 테이블 출력

사용법:
    python viz/show_trimllm_results.py
    python viz/show_trimllm_results.py --model 1b 3b
    python viz/show_trimllm_results.py --dataset piqa
    python viz/show_trimllm_results.py --model 3b --dataset piqa medmcqa
"""

import argparse
import glob
import os
import re

LOGS_DIR = os.environ.get(
    "TRIMLLM_LOGS_DIR",
    "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/layerdrop_trimllm"
)
LOGS_FULL_DIR = os.environ.get(
    "LOGS_FULL_DIR",
    "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/full"
)

ALL_MODELS   = ["1b", "3b", "7b", "8b"]
ALL_DATASETS = ["piqa", "medmcqa", "lex_glue"]

# 총 레이어 수 (모델별)
TOTAL_LAYERS = {"1b": 16, "3b": 28, "7b": 32, "8b": 32}


def load_full():
    results = {}
    for f in glob.glob(f"{LOGS_FULL_DIR}/*/*/*/eval_step*.log"):
        parts = f.replace(LOGS_FULL_DIR + "/", "").split("/")
        if len(parts) < 4:
            continue
        model, dataset = parts[0], parts[1]
        try:
            acc = None
            for line in open(f):
                if "Accuracy" in line:
                    m = re.search(r'[\d.]+%', line)
                    if m:
                        acc = float(m.group().replace("%", ""))
            if acc is not None:
                key = (dataset, model)
                if key not in results or acc > results[key]:
                    results[key] = acc
        except Exception:
            pass
    return results


def load_trimllm(model_filter=None, dataset_filter=None):
    """
    반환: {(model, dataset, num_drops): best_accuracy}
    로그 디렉토리 구조:
      {LOGS_DIR}/{model}/{dataset}/logs_trimllm_{dataset}_{model}_zerofreeze_drop{N}_rec{R}_{date}/eval_step*.log
    """
    results = {}
    pattern = f"{LOGS_DIR}/*/*/logs_trimllm_*/eval_step*.log"
    for f in glob.glob(pattern):
        rel = f.replace(LOGS_DIR + "/", "")
        parts = rel.split("/")
        if len(parts) < 4:
            continue
        model, dataset, log_dir = parts[0], parts[1], parts[2]

        if model_filter and model not in model_filter:
            continue
        if dataset_filter and dataset not in dataset_filter:
            continue

        m = re.search(r'_drop(\d+)_rec(\d+)_(\d+)', log_dir)
        if not m:
            continue
        num_drops = int(m.group(1))
        date = m.group(3)

        # random suffix 있는 건 제외 (random seed 실험)
        if 'random' in log_dir:
            continue

        try:
            acc = None
            for line in open(f):
                if "Accuracy" in line:
                    mv = re.search(r'[\d.]+%', line)
                    if mv:
                        acc = float(mv.group().replace("%", ""))
            if acc is not None:
                key = (model, dataset, num_drops)
                if key not in results or acc > results[key][0]:
                    results[key] = (acc, date)
        except Exception:
            pass

    return {k: v[0] for k, v in results.items()}


def fmt_delta(val):
    if val is None:
        return "    -"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.1f}"


def print_table(full, trimllm, models, datasets):
    # 발견된 num_drops 목록 (정렬)
    all_drops = sorted({nd for (mo, ds, nd) in trimllm if mo in models and ds in datasets})
    if not all_drops:
        print("결과 없음.")
        return

    total_l = TOTAL_LAYERS  # 레이어 수 dict

    COL   = 18
    LABEL = 14
    MODEL = 18

    n_cols  = len(all_drops)
    total_w = MODEL + 3 + LABEL + 3 + n_cols * (COL + 3)

    for dataset in datasets:
        print()
        print("=" * total_w)
        print(f"  {dataset.upper()}")
        print("=" * total_w)

        # 헤더: drop 수 + 비율
        header_cells = []
        for nd in all_drops:
            # 모델별로 비율이 다르므로 가장 먼저 발견된 모델 기준 표기
            m_ref = next((mo for mo in models if (mo, dataset, nd) in trimllm), models[0])
            tl = total_l.get(m_ref, '?')
            pct = f"{nd/tl*100:.0f}%" if isinstance(tl, int) else "?"
            header_cells.append(f"drop{nd}({pct})".center(COL))
        header = (f"{'Model':<{MODEL}} | {'':>{LABEL}} | "
                  + " | ".join(header_cells))
        print(header)
        print("-" * total_w)

        for model in models:
            full_acc = full.get((dataset, model))
            tl = total_l.get(model, '?')
            full_label = f"{model} [={full_acc:.1f}]" if full_acc else f"{model} [=  - ]"

            has_any = any((model, dataset, nd) in trimllm for nd in all_drops)
            if not has_any:
                continue

            cells = []
            for nd in all_drops:
                acc = trimllm.get((model, dataset, nd))
                if acc is None:
                    cells.append(f"{'':^{COL}}")
                elif full_acc is not None:
                    s = f"{acc:.1f} ({fmt_delta(acc - full_acc)})"
                    cells.append(f"{s:^{COL}}")
                else:
                    cells.append(f"{acc:.1f}".center(COL))
            print(f"{full_label:<{MODEL}} | {'best ckpt':>{LABEL}} | " + " | ".join(cells))

        print()

    print()
    print("* accuracy (%),  best checkpoint across all steps")
    print("* drop{N}({%}): N = 제거한 MLP layer 수, % = 전체 레이어 대비 비율")
    print("* (Δfull): full FT 대비 증감")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",   nargs="+", default=None)
    p.add_argument("--dataset", nargs="+", default=None)
    p.add_argument("--logs-dir", default=None)
    args = p.parse_args()

    global LOGS_DIR
    if args.logs_dir:
        LOGS_DIR = args.logs_dir

    models   = args.model   or ALL_MODELS
    datasets = args.dataset or ALL_DATASETS

    print(f"[TrimLLM results from {LOGS_DIR}]")

    full    = load_full()
    trimllm = load_trimllm(model_filter=models, dataset_filter=datasets)

    found = sorted({(mo, ds, nd) for (mo, ds, nd) in trimllm
                    if mo in models and ds in datasets})
    print(f"[Found {len(found)} entries: models={sorted({x[0] for x in found})}, "
          f"datasets={sorted({x[1] for x in found})}, "
          f"drops={sorted({x[2] for x in found})}]\n")

    print_table(full, trimllm, models, datasets)


if __name__ == "__main__":
    main()
