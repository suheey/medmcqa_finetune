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

PARAM_LEVELS = [97, 93, 90, 87, 81, 75, 68, 61, 54, 48, 41]
PARAM_TOL    = 4.0   # ±4% (TrimLLM은 레이어 단위라 이산적)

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


def nearest_level(rem_pct, levels=PARAM_LEVELS, tol=PARAM_TOL):
    if rem_pct is None:
        return None
    best = min(levels, key=lambda l: abs(l - rem_pct))
    return best if abs(best - rem_pct) <= tol else None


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


# ── 파라미터 레벨 테이블 구성 ─────────────────────────────────────────────────

def build_param_table(trimllm, models, datasets):
    """
    반환: {(model, dataset, level): (accuracy, actual_rem_pct, num_drops)}
    """
    table = {}
    for (model, dataset, num_drops), acc in trimllm.items():
        if model not in models or dataset not in datasets:
            continue
        rem_pct = remaining_params_pct(model, num_drops)
        level   = nearest_level(rem_pct)
        if level is None:
            continue
        key = (model, dataset, level)
        if key in table:
            _, existing_rem, _ = table[key]
            if abs(existing_rem - level) <= abs(rem_pct - level):
                continue
        table[key] = (acc, rem_pct, num_drops)
    return table


# ── 테이블 출력 ───────────────────────────────────────────────────────────────

def fmt_delta(val):
    if val is None:
        return "  -  "
    return f"{val:+5.1f}"


def print_table(full, param_table, trimllm_raw, models, datasets, levels):
    # 실제 데이터 있는 레벨만
    active_levels = [lv for lv in levels
                     if any((mo, ds, lv) in param_table
                            for mo in models for ds in datasets)]
    if not active_levels:
        print("  결과 없음.")
        return

    COL   = 22
    LABEL = 14
    MODEL = 18

    n_cols  = len(active_levels)
    total_w = MODEL + 3 + LABEL + 3 + n_cols * (COL + 3)

    header = (f"{'Model [=full%]':<{MODEL}} | {'':>{LABEL}} | "
              + " | ".join(f"{'≈'+str(lv)+'% params':^{COL}}" for lv in active_levels))

    for dataset in datasets:
        print()
        print("=" * total_w)
        print(f"  {dataset.upper()}")
        print("=" * total_w)

        # 헤더 아래 실제 num_drops 정보 참고용
        for model in models:
            tm = total_params_M(model)
            full_acc = full.get((dataset, model))
            if tm and any((model, dataset, _) in trimllm_raw
                          for _ in range(100)):
                full_str = f"{full_acc:.1f}" if full_acc else "-"
                drop_info = []
                for lv in active_levels:
                    entry = param_table.get((model, dataset, lv))
                    if entry:
                        drop_info.append(f"≈{lv}%→drop{entry[2]}")
                print(f"  {model}: total={tm:.0f}M  full={full_str}%"
                      + (f"  ({', '.join(drop_info)})" if drop_info else ""))
        print()
        print(header)
        print("-" * total_w)

        for model in models:
            full_acc = full.get((dataset, model))
            full_label = f"{model} [={full_acc:.1f}]" if full_acc else f"{model}"

            has_any = any((model, dataset, lv) in param_table for lv in active_levels)
            if not has_any:
                continue

            cells = []
            for lv in active_levels:
                entry = param_table.get((model, dataset, lv))
                if entry is None:
                    cells.append(f"{'':^{COL}}")
                else:
                    acc, rem, nd = entry
                    df = fmt_delta(acc - full_acc) if full_acc else "     "
                    s  = f"{acc:.1f} ({df}) [{rem:.0f}%,d{nd}]"
                    cells.append(f"{s:^{COL}}")

            print(f"{full_label:<{MODEL}} | {'best ckpt':>{LABEL}} | " + " | ".join(cells))

        print()

    print()
    print("* ≈X% params: 원본 대비 남은 파라미터 비율 (±4% 허용 오차)")
    print("* (Δfull): full FT 대비 증감  |  [XX%,dN]: 실제 rem% / 제거 레이어 수")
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

    full        = load_full()
    trimllm_raw = load_trimllm(model_filter=models, dataset_filter=datasets)
    param_table = build_param_table(trimllm_raw, models, datasets)

    found = {(mo, ds) for (mo, ds, _) in trimllm_raw if mo in models and ds in datasets}
    print(f"[Found: {len(trimllm_raw)} entries, {len(found)} (model,dataset) pairs]")
    print(f"[Param levels used: {[lv for lv in PARAM_LEVELS if any((mo,ds,lv) in param_table for mo in models for ds in datasets)]}]\n")

    print_table(full, param_table, trimllm_raw, models, datasets, PARAM_LEVELS)


if __name__ == "__main__":
    main()
