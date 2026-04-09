"""
show_trimllm_results_parameters.py — TrimLLM 남은 파라미터 % 기준 비교

TrimLLM은 레이어 전체(MLP + Attn)를 제거하므로,
같은 drop% 표기여도 MLP-only 방법과 실제 남은 파라미터 수가 다름.

사용법:
    python viz/show_trimllm_results_parameters.py --model 1b
    python viz/show_trimllm_results_parameters.py --model 1b 3b --dataset piqa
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


# ── 모델 아키텍처 상수 ─────────────────────────────────────────────────────────
MODEL_ARCH = {
    "1b": dict(hidden=2048, intermediate=8192, num_layers=16,
               num_q=32, num_kv=8, head_dim=64, vocab=128256),
    "3b": dict(hidden=3072, intermediate=8192, num_layers=28,
               num_q=24, num_kv=8, head_dim=128, vocab=128256),
    "7b": dict(hidden=4096, intermediate=14336, num_layers=32,
               num_q=32, num_kv=8, head_dim=128, vocab=128256),
    "8b": dict(hidden=4096, intermediate=14336, num_layers=32,
               num_q=32, num_kv=8, head_dim=128, vocab=128256),
}


# ── 파라미터 계산 ─────────────────────────────────────────────────────────────

def _layer_params(arch):
    """레이어 하나당 파라미터 수 (MLP + Attn)"""
    H, I = arch["hidden"], arch["intermediate"]
    num_q, num_kv, hd = arch["num_q"], arch["num_kv"], arch["head_dim"]
    mlp_per_layer  = 3 * I * H
    attn_per_layer = (num_q + num_kv * 2 + num_q) * hd * H
    return mlp_per_layer + attn_per_layer


def _total_params(arch):
    emb = arch["vocab"] * arch["hidden"]
    return _layer_params(arch) * arch["num_layers"] + emb


def remaining_params_pct(model_size, num_drops):
    """num_drops개 레이어 제거 후 남은 파라미터 %"""
    if model_size not in MODEL_ARCH:
        return None
    arch = MODEL_ARCH[model_size]
    total = _total_params(arch)
    kept_layer_params = _layer_params(arch) * (arch["num_layers"] - num_drops)
    emb = arch["vocab"] * arch["hidden"]
    return (kept_layer_params + emb) / total * 100.0


def total_params_M(model_size):
    if model_size not in MODEL_ARCH:
        return None
    return _total_params(MODEL_ARCH[model_size]) / 1e6


# ── 결과 로더 ─────────────────────────────────────────────────────────────────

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
    """반환: {(model, dataset, num_drops): best_accuracy}"""
    results = {}
    pattern = f"{LOGS_DIR}/*/*/logs_trimllm_*/eval_step*.log"
    for f in glob.glob(pattern):
        rel   = f.replace(LOGS_DIR + "/", "")
        parts = rel.split("/")
        if len(parts) < 4:
            continue
        model, dataset, log_dir = parts[0], parts[1], parts[2]

        if model_filter   and model   not in model_filter:
            continue
        if dataset_filter and dataset not in dataset_filter:
            continue
        if 'random' in log_dir:
            continue

        m = re.search(r'_drop(\d+)_rec(\d+)_(\d+)', log_dir)
        if not m:
            continue
        num_drops = int(m.group(1))

        try:
            acc = None
            for line in open(f):
                if "Accuracy" in line:
                    mv = re.search(r'[\d.]+%', line)
                    if mv:
                        acc = float(mv.group().replace("%", ""))
            if acc is not None:
                key = (model, dataset, num_drops)
                if key not in results or acc > results[key]:
                    results[key] = acc
        except Exception:
            pass
    return results


# ── 테이블 출력 ───────────────────────────────────────────────────────────────

def fmt_delta(val):
    if val is None:
        return "  -  "
    return f"{val:+5.1f}"


def print_table(full, trimllm, models, datasets):
    # 컬럼: 데이터에서 발견된 num_drops 전체 (rem_pct 내림차순)
    all_drops = sorted(
        {nd for (mo, ds, nd) in trimllm if mo in models and ds in datasets}
    )
    if not all_drops:
        print("  결과 없음.")
        return

    # 모든 모델에서 rem_pct를 계산해 헤더용 대표값 선정 (첫 번째 발견 모델 기준)
    def col_label(nd):
        ref_model = next((mo for mo in models
                          if remaining_params_pct(mo, nd) is not None), None)
        if ref_model is None:
            return f"drop{nd}"
        rem = remaining_params_pct(ref_model, nd)
        return f"drop{nd} ({rem:.0f}%)"

    COL   = 21
    LABEL = 14
    MODEL = 18

    col_labels   = [col_label(nd) for nd in all_drops]
    n_cols       = len(all_drops)
    total_w      = MODEL + 3 + LABEL + 3 + n_cols * (COL + 3)

    header = (f"{'Model [=full%]':<{MODEL}} | {'':>{LABEL}} | "
              + " | ".join(f"{lbl:^{COL}}" for lbl in col_labels))

    for dataset in datasets:
        print()
        print("=" * total_w)
        print(f"  {dataset.upper()}")
        print("=" * total_w)
        print(header)
        print("-" * total_w)

        for model in models:
            full_acc  = full.get((dataset, model))
            full_label = f"{model} [={full_acc:.1f}]" if full_acc else model
            tm = total_params_M(model)

            has_any = any((model, dataset, nd) in trimllm for nd in all_drops)
            if not has_any:
                continue

            cells = []
            for nd in all_drops:
                acc = trimllm.get((model, dataset, nd))
                if acc is None:
                    cells.append(f"{'':^{COL}}")
                else:
                    rem = remaining_params_pct(model, nd)
                    df  = fmt_delta(acc - full_acc) if full_acc else "     "
                    rem_str = f"{rem:.0f}%" if rem is not None else "?"
                    s   = f"{acc:.1f} ({df}) [{rem_str}]"
                    cells.append(f"{s:^{COL}}")

            info = f"  ({tm:.0f}M total)" if tm else ""
            print(f"{full_label:<{MODEL}} | {'best ckpt':>{LABEL}} | " + " | ".join(cells) + info)

        print()

    print()
    print("* drop{N} ({X}%): N = 제거 레이어 수, X = 남은 파라미터 % (모델 크기 기준)")
    print("* (Δfull): full FT 대비 증감  |  [XX%]: 실제 남은 파라미터 %")
    print("* TrimLLM은 레이어 전체(MLP+Attn) 제거 → 같은 rem%에서 MLP-only 대비 Attn 손실 더 큼")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",    nargs="+", default=None)
    p.add_argument("--dataset",  nargs="+", default=None)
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

    found     = {(mo, ds) for (mo, ds, _) in trimllm if mo in models and ds in datasets}
    all_drops = sorted({nd for (_, _, nd) in trimllm})
    print(f"[Found: {len(trimllm)} entries, {len(found)} (model,dataset) pairs]")
    print(f"[Drop counts: {all_drops}]\n")

    print_table(full, trimllm, models, datasets)


if __name__ == "__main__":
    main()
