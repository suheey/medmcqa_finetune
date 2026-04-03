"""
show_prune_results_parameters.py — 남은 파라미터 % 기준 결과 비교

각 방법론을 동등하게 비교하기 위해 nominal drop% 대신
남은 파라미터 비율(%)을 x축으로 사용.

MLP-only 방법: 평균 MLP drop% 기준으로 계산 (nominal ≈ 실제 평균)
Joint 방법:    MLP drop% + Attn KV group 제거 기준으로 계산

사용법:
    python viz/show_prune_results_parameters.py --model 1b
    python viz/show_prune_results_parameters.py --model 1b --joint
    python viz/show_prune_results_parameters.py --dataset piqa --joint
    python viz/show_prune_results_parameters.py --model 1b --joint --no-prune
"""

import argparse
import glob
import json
import os
import re

RESULTS_DIR = os.environ.get(
    "RESULTS_DIR",
    "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/output/elastic"
)
JOINT_DIR = os.environ.get(
    "JOINT_DIR",
    "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/output/joint"
)
LOGS_FULL_DIR = os.environ.get(
    "LOGS_FULL_DIR",
    "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/full"
)

ALL_MODELS   = ["1b", "3b", "8b"]
ALL_DATASETS = ["piqa", "medmcqa", "lex_glue"]

# 파라미터 비교 컬럼: 남은 파라미터 % 기준
# 1b 모델 기준 대략적인 대응: drop5%≈97%, drop10%≈93%, drop20%≈87%, drop30%≈81%,
#                              drop50%≈68%, drop60%≈61%, drop70%≈54%, drop80%≈48%, drop90%≈41%
PARAM_LEVELS  = [97, 93, 90, 87, 81, 75, 68, 61, 54, 48, 41]
PARAM_TOL     = 3.5  # ±3.5% 이내면 해당 레벨로 매핑

# ── 모델 아키텍처 상수 ─────────────────────────────────────────────────────────
MODEL_ARCH = {
    "1b": dict(hidden=2048, intermediate=8192, num_layers=16,
               num_q=32, num_kv=8, head_dim=64, vocab=128256),
    "3b": dict(hidden=3072, intermediate=8192, num_layers=28,
               num_q=24, num_kv=8, head_dim=128, vocab=128256),
    "8b": dict(hidden=4096, intermediate=14336, num_layers=32,
               num_q=32, num_kv=8, head_dim=128, vocab=128256),
}

METHOD_ORDER = [
    "heuristic", "median", "top10", "alive",
    "median_rev", "top10_rev", "alive_rev",
    "pos_grad", "sigmoid_mono", "gaussian_end", "gaussian_mid",
    "gaussian_3q", "step_late",
    "joint_A", "joint_B",
]


# ── 파라미터 계산 ─────────────────────────────────────────────────────────────

def _arch_total(arch):
    H, I, L = arch["hidden"], arch["intermediate"], arch["num_layers"]
    num_q, num_kv, hd, V = arch["num_q"], arch["num_kv"], arch["head_dim"], arch["vocab"]
    mlp  = 3 * I * H * L
    attn = (num_q + num_kv * 2 + num_q) * hd * H * L
    emb  = V * H
    return mlp, attn, emb


def total_params_M(model_size):
    if model_size not in MODEL_ARCH:
        return None
    arch = MODEL_ARCH[model_size]
    mlp, attn, emb = _arch_total(arch)
    return (mlp + attn + emb) / 1e6


def remaining_params_pct(model_size, mlp_drop_pct, n_remove_kv=0):
    """남은 파라미터 비율 (%) 계산"""
    if model_size not in MODEL_ARCH:
        return None
    arch = MODEL_ARCH[model_size]
    H, I, L = arch["hidden"], arch["intermediate"], arch["num_layers"]
    num_q, num_kv, hd, V = arch["num_q"], arch["num_kv"], arch["head_dim"], arch["vocab"]

    mlp_keep = 1.0 - mlp_drop_pct / 100.0
    n_keep_kv = max(1, num_kv - n_remove_kv)
    n_keep_q  = n_keep_kv * (num_q // num_kv)

    mlp_rem  = 3 * int(I * mlp_keep) * H * L
    attn_rem = (n_keep_q + n_keep_kv * 2 + n_keep_q) * hd * H * L
    emb      = V * H

    mlp_orig, attn_orig, _ = _arch_total(arch)
    total_orig = mlp_orig + attn_orig + emb
    return (mlp_rem + attn_rem + emb) / total_orig * 100.0


def n_remove_kv_for_joint(model_size, mlp_drop_pct, strategy):
    if model_size not in MODEL_ARCH:
        return 0
    num_kv = MODEL_ARCH[model_size]["num_kv"]
    ratio  = 0.25 if strategy == "A" else 0.50
    return min(round(num_kv * mlp_drop_pct * ratio / 100.0), num_kv - 1)


def drop_to_rem_pct(model_size, drop_pct, method="mlp_only"):
    """method 타입에 따라 남은 파라미터 % 계산"""
    if method == "joint_A":
        n_rm = n_remove_kv_for_joint(model_size, drop_pct, "A")
    elif method == "joint_B":
        n_rm = n_remove_kv_for_joint(model_size, drop_pct, "B")
    else:
        n_rm = 0
    return remaining_params_pct(model_size, drop_pct, n_rm)


def nearest_level(rem_pct, levels=PARAM_LEVELS, tol=PARAM_TOL):
    """가장 가까운 파라미터 레벨 반환 (tol 이내), 없으면 None"""
    if rem_pct is None:
        return None
    best = min(levels, key=lambda l: abs(l - rem_pct))
    return best if abs(best - rem_pct) <= tol else None


# ── 결과 로더 (show_prune_results.py 와 동일 구조) ────────────────────────────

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


def _parse_method_entry(method_dir, rel_path):
    SIZES = {"1b", "3b", "8b"}
    parts = rel_path.lstrip("/").split("/")
    if parts[0] in SIZES:
        model, dataset = parts[0], parts[1]
        drop_dir = parts[2] if len(parts) > 2 else ""
    else:
        model, dataset = "1b", parts[0]
        drop_dir = parts[1] if len(parts) > 1 else ""
    m = re.search(r'(?:drop|actual)(\d+)pct_(\d+)', drop_dir)
    if not m:
        return None
    return dataset, model, int(m.group(1)), m.group(2)


def load_all_adaptive_prune(date_filter=None, model_filter=None):
    results = {}
    method_base = f"{RESULTS_DIR}/method"
    for method_dir in glob.glob(f"{method_base}/*/"):
        method = os.path.basename(os.path.normpath(method_dir))
        for f in glob.glob(f"{method_dir}**/eval_result.json", recursive=True):
            rel = f.replace(method_dir, "")
            parsed = _parse_method_entry(method_dir, rel)
            if parsed is None:
                continue
            dataset, model, drop, date = parsed
            if model_filter and model not in model_filter:
                continue
            if date_filter and date != date_filter:
                continue
            try:
                d = json.load(open(f))
                acc = d.get("accuracy")
                if acc is not None:
                    key = (method, dataset, model, drop)
                    if key not in results or date > results[key][1]:
                        results[key] = (float(acc), date)
            except Exception:
                pass
    return {k: v[0] for k, v in results.items()}


def load_all_adaptive_recover(date_filter=None, model_filter=None):
    results = {}
    method_base = f"{RESULTS_DIR}/method"
    for method_dir in glob.glob(f"{method_base}/*/"):
        method = os.path.basename(os.path.normpath(method_dir))
        for f in glob.glob(f"{method_dir}**/recover_ep*/eval_final.log", recursive=True):
            rel = f.replace(method_dir, "")
            parsed = _parse_method_entry(method_dir, rel)
            if parsed is None:
                continue
            dataset, model, drop, date = parsed
            if model_filter and model not in model_filter:
                continue
            if date_filter and date != date_filter:
                continue
            try:
                acc = None
                for line in open(f):
                    if "Accuracy" in line:
                        val = line.strip().split()[-1].replace("%", "")
                        acc = float(val)
                if acc is not None:
                    key = (method, dataset, model, drop)
                    if key not in results or date > results[key][1]:
                        results[key] = (acc, date)
            except Exception:
                pass
    return {k: v[0] for k, v in results.items()}


def _parse_joint_entry(strat_dir, rel_path):
    SIZES = {"1b", "3b", "8b"}
    parts = rel_path.lstrip("/").split("/")
    if parts[0] in SIZES:
        model, dataset = parts[0], parts[1]
        drop_dir = parts[2] if len(parts) > 2 else ""
    else:
        model, dataset = "1b", parts[0]
        drop_dir = parts[1] if len(parts) > 1 else ""
    m = re.search(r'mlp(\d+)pct_(\d+)', drop_dir)
    if not m:
        return None
    return dataset, model, int(m.group(1)), m.group(2)


def load_joint_prune(date_filter=None, model_filter=None):
    results = {}
    for strat_dir in glob.glob(f"{JOINT_DIR}/strat*/"):
        strat  = os.path.basename(os.path.normpath(strat_dir))
        method = f"joint_{strat[-1]}"
        for f in glob.glob(f"{strat_dir}**/prune_report.json", recursive=True):
            rel = f.replace(strat_dir, "")
            parsed = _parse_joint_entry(strat_dir, rel)
            if parsed is None:
                continue
            dataset, model, drop, date = parsed
            if model_filter and model not in model_filter:
                continue
            if date_filter and date != date_filter:
                continue
            try:
                d = json.load(open(f))
                acc = d.get("pruned_accuracy")
                if acc is not None:
                    key = (method, dataset, model, drop)
                    if key not in results or date > results[key][1]:
                        results[key] = (float(acc), date)
            except Exception:
                pass
    return {k: v[0] for k, v in results.items()}


def load_joint_recover(date_filter=None, model_filter=None):
    results = {}
    for strat_dir in glob.glob(f"{JOINT_DIR}/strat*/"):
        strat  = os.path.basename(os.path.normpath(strat_dir))
        method = f"joint_{strat[-1]}"
        for f in glob.glob(f"{strat_dir}**/recover_ep*/eval_final.log", recursive=True):
            rel = f.replace(strat_dir, "")
            parsed = _parse_joint_entry(strat_dir, rel)
            if parsed is None:
                continue
            dataset, model, drop, date = parsed
            if model_filter and model not in model_filter:
                continue
            if date_filter and date != date_filter:
                continue
            try:
                acc = None
                for line in open(f):
                    if "Accuracy" in line:
                        val = line.strip().split()[-1].replace("%", "")
                        acc = float(val)
                if acc is not None:
                    key = (method, dataset, model, drop)
                    if key not in results or date > results[key][1]:
                        results[key] = (acc, date)
            except Exception:
                pass
    return {k: v[0] for k, v in results.items()}


# ── 남은 파라미터 % 매핑 ──────────────────────────────────────────────────────

def build_param_table(adp_prune, adp_recover, models, datasets,
                      date_filter=None, model_filter=None):
    """
    {(method, dataset, model, level): (prune_acc, recov_acc, actual_rem_pct)}
    level = PARAM_LEVELS 중 하나
    """
    table = {}
    all_keys = set(adp_prune.keys()) | set(adp_recover.keys())

    for (method, dataset, model, drop) in all_keys:
        if model_filter and model not in model_filter:
            continue
        if dataset not in datasets:
            continue

        # 남은 파라미터 % 계산
        mtype = method if method in ("joint_A", "joint_B") else "mlp_only"
        rem_pct = drop_to_rem_pct(model, drop, mtype)
        level   = nearest_level(rem_pct)
        if level is None:
            continue

        key = (method, dataset, model, level)
        p = adp_prune.get((method, dataset, model, drop))
        r = adp_recover.get((method, dataset, model, drop))

        # 같은 레벨에 여러 데이터가 매핑되면 rem_pct 가 더 가까운 것 우선
        if key in table:
            _, _, existing_rem = table[key]
            if abs(existing_rem - level) <= abs(rem_pct - level):
                continue

        table[key] = (p, r, rem_pct)

    return table


# ── 테이블 출력 ───────────────────────────────────────────────────────────────

def fmt_delta(val):
    if val is None:
        return "    -"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.1f}"


def print_table(full, param_table, models, datasets, levels,
                methods_filter, show_prune, show_recover):

    found_methods = sorted(
        {m for (m, ds, mo, _) in param_table if ds in datasets and mo in models},
        key=lambda x: METHOD_ORDER.index(x) if x in METHOD_ORDER else 99,
    )
    if methods_filter:
        found_methods = [m for m in found_methods if m in methods_filter]

    COL   = 16
    LABEL = 13
    MODEL = 22

    # 유효한 레벨만 (결과 있는 것)
    active_levels = [lv for lv in levels
                     if any((m, ds, mo, lv) in param_table
                            for m in found_methods
                            for ds in datasets
                            for mo in models)]
    if not active_levels:
        print("  결과 없음.")
        return

    n_cols  = len(active_levels)
    total_w = MODEL + 3 + LABEL + 3 + n_cols * (COL + 3)
    header  = (f"{'Method [Model]':<{MODEL}} | {'':>{LABEL}} | "
               + " | ".join(f"{'≈'+str(lv)+'% params':^{COL}}" for lv in active_levels))

    for dataset in datasets:
        print()
        print("=" * total_w)
        print(f"  {dataset.upper()}")
        print("=" * total_w)
        # 모델별 total_params 정보 표시
        for model in models:
            tm = total_params_M(model)
            full_acc = full.get((dataset, model))
            if tm:
                full_str = f"{full_acc:.1f}" if full_acc else "-"
                print(f"  {model}: total={tm:.0f}M  full_FT={full_str}%")
        print()
        print(header)
        print("-" * total_w)

        for method in found_methods:
            for model in models:
                full_acc = full.get((dataset, model))
                tag = f"{method} [{model}]"

                has_any = any((method, dataset, model, lv) in param_table
                              for lv in active_levels)
                if not has_any:
                    continue

                if show_prune:
                    cells = []
                    for lv in active_levels:
                        entry = param_table.get((method, dataset, model, lv))
                        if entry is None or entry[0] is None:
                            cells.append(f"{'':^{COL}}")
                        else:
                            p, _, rem = entry
                            rem_str = f"{rem:.0f}%"
                            if full_acc is not None:
                                s = f"{p:.1f} ({fmt_delta(p-full_acc)}) [{rem_str}]"
                            else:
                                s = f"{p:.1f} [{rem_str}]"
                            cells.append(f"{s:^{COL}}")
                    print(f"{tag:<{MODEL}} | {'prune':>{LABEL}} | " + " | ".join(cells))

                if show_recover:
                    cells = []
                    for lv in active_levels:
                        entry = param_table.get((method, dataset, model, lv))
                        if entry is None or entry[1] is None:
                            cells.append(f"{'':^{COL}}")
                        else:
                            p, r, rem = entry
                            dp = (r - p)        if p        is not None else None
                            df = (r - full_acc) if full_acc is not None else None
                            if dp is not None and df is not None:
                                s = f"{r:.1f} ({fmt_delta(dp)}/{fmt_delta(df)})"
                            elif dp is not None:
                                s = f"{r:.1f} ({fmt_delta(dp)})"
                            else:
                                s = f"{r:.1f}"
                            cells.append(f"{s:^{COL}}")
                    label = "" if show_prune else tag
                    print(f"{label:<{MODEL}} | {'+recov':>{LABEL}} | " + " | ".join(cells))

                if show_prune and show_recover:
                    print()

        if not (show_prune and show_recover):
            print()

    print()
    print("* 컬럼: ≈X% params = 원본 모델 대비 남은 파라미터 비율 (허용 오차 ±3.5%)")
    print("* [XX%] : 실제 남은 파라미터 % (nominal drop에서 계산)")
    print("* MLP-only 방법: MLP neurons만 제거, Attn 유지")
    print("* joint_A: MLP drop% + Attn drop = MLP×0.25%")
    print("* joint_B: MLP drop% + Attn drop = MLP×0.50%")
    print("* 같은 ≈X% 컬럼 내에서도 실제 rem%가 다를 수 있음 (괄호 안 [XX%] 확인)")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",    nargs="+", default=None)
    p.add_argument("--model",      nargs="+", default=None)
    p.add_argument("--date",       default=None)
    p.add_argument("--method",     nargs="+", default=None)
    p.add_argument("--joint",      action="store_true",
                   help="joint_A / joint_B 결과 포함")
    p.add_argument("--no-recover", action="store_true")
    p.add_argument("--no-prune",   action="store_true")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--joint-dir",   default=None)
    args = p.parse_args()

    global RESULTS_DIR, JOINT_DIR
    if args.results_dir:
        RESULTS_DIR = args.results_dir
    if args.joint_dir:
        JOINT_DIR = args.joint_dir

    datasets = args.dataset or ALL_DATASETS
    models   = args.model   or ALL_MODELS

    show_prune   = not args.no_prune
    show_recover = not args.no_recover

    print(f"[Loading results from {RESULTS_DIR}]")
    full        = load_full()
    adp_prune   = load_all_adaptive_prune(args.date, model_filter=models)
    adp_recover = load_all_adaptive_recover(args.date, model_filter=models)

    if args.joint:
        print(f"[Loading joint results from {JOINT_DIR}]")
        adp_prune.update(load_joint_prune(args.date, model_filter=models))
        adp_recover.update(load_joint_recover(args.date, model_filter=models))

    param_table = build_param_table(adp_prune, adp_recover, models, datasets)

    found_methods = sorted(
        {m for (m, ds, mo, _) in param_table if ds in datasets and mo in models},
        key=lambda x: METHOD_ORDER.index(x) if x in METHOD_ORDER else 99,
    )
    print(f"[Found methods: {found_methods}]")
    print(f"[Found {len(param_table)} (method,dataset,model,param_level) entries]\n")

    print_table(full, param_table, models, datasets, PARAM_LEVELS,
                args.method, show_prune, show_recover)


if __name__ == "__main__":
    main()
