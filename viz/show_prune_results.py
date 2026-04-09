"""
show_prune_results.py — Activation Pruning 결과 테이블 출력

사용법:
    python viz/show_prune_results.py                          # 전체 출력
    python viz/show_prune_results.py --dataset piqa           # piqa만
    python viz/show_prune_results.py --model 1b               # 1b만
    python viz/show_prune_results.py --dataset piqa --model 8b
    python viz/show_prune_results.py --date 0331              # 특정 date_tag만
    python viz/show_prune_results.py --no-recover             # prune-only 행 숨김
    python viz/show_prune_results.py --no-prune               # +recov 행 숨김
    python viz/show_prune_results.py --no-adaptive            # adaptive 행 전체 숨김
    python viz/show_prune_results.py --method median top10    # 특정 method만
    python viz/show_prune_results.py --joint                  # joint_A / joint_B 결과 포함
"""

import argparse
import csv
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

ALL_DROPS    = [5, 10, 15, 20, 30, 50, 60, 70, 80, 90]
ALL_MODELS   = ["1b", "3b", "8b"]
ALL_DATASETS = ["piqa", "medmcqa", "lex_glue"]

# 표시 순서 (발견된 것만 출력)
METHOD_ORDER = ["heuristic", "median", "top10", "alive", "median_rev", "top10_rev", "alive_rev",
                "joint_A", "joint_B"]


# ── 로더 ─────────────────────────────────────────────────────────────────────

def load_full():
    results = {}
    pattern = f"{LOGS_FULL_DIR}/*/*/*/eval_step*.log"
    for f in glob.glob(pattern):
        parts = f.replace(LOGS_FULL_DIR + "/", "").split("/")
        if len(parts) < 4:
            continue
        model, dataset = parts[0], parts[1]
        try:
            acc = None
            for line in open(f):
                if "Accuracy" in line:
                    val = re.search(r'[\d.]+%', line)
                    if val:
                        acc = float(val.group().replace("%", ""))
            if acc is not None:
                key = (dataset, model)
                if key not in results or acc > results[key]:
                    results[key] = acc
        except Exception:
            pass
    return results


def load_prune(date_filter=None):
    results = {}
    pattern = f"{RESULTS_DIR}/uniform/*/*/*/eval_result.json"
    for f in glob.glob(pattern):
        parts = f.replace(RESULTS_DIR + "/uniform/", "").split("/")
        if len(parts) < 4:
            continue
        dataset, model, drop_dir = parts[0], parts[1], parts[2]
        m = re.search(r'drop(\d+)pct_(\d+)', drop_dir)
        if not m:
            continue
        drop, date = int(m.group(1)), m.group(2)
        if date_filter and date != date_filter:
            continue
        try:
            d = json.load(open(f))
            acc = d.get("accuracy")
            if acc is not None:
                key = (dataset, model, drop)
                if key not in results or date > results[key][1]:
                    results[key] = (float(acc), date)
        except Exception:
            pass
    return {k: v[0] for k, v in results.items()}


def load_recover(date_filter=None):
    results = {}
    pattern = f"{RESULTS_DIR}/uniform/*/*/*/recover_ep*/eval_final.log"
    for f in glob.glob(pattern):
        parts = f.replace(RESULTS_DIR + "/uniform/", "").split("/")
        if len(parts) < 4:
            continue
        dataset, model, drop_dir = parts[0], parts[1], parts[2]
        m = re.search(r'drop(\d+)pct.*_(\d{4})$', drop_dir)
        if not m:
            continue
        drop, date = int(m.group(1)), m.group(2)
        if date_filter and date != date_filter:
            continue
        try:
            acc = None
            for line in open(f):
                if "Accuracy" in line:
                    val = line.strip().split()[-1].replace("%", "")
                    acc = float(val)
            if acc is not None:
                key = (dataset, model, drop)
                if key not in results or date > results[key][1]:
                    results[key] = (acc, date)
        except Exception:
            pass
    return {k: v[0] for k, v in results.items()}


def _dir_to_method(dirname):
    """
    'adaptive_prune'          → 'heuristic'  (구버전, 날짜 없는 구조)
    'adaptive_heuristic_prune'→ 'heuristic'
    'adaptive_median_prune'   → 'median'
    'adaptive_top10_rev_prune'→ 'top10_rev'
    """
    name = os.path.basename(dirname)
    # adaptive_prune (메서드명 없음) → heuristic
    if name == "adaptive_prune":
        return "heuristic"
    m = re.match(r'^adaptive_(.+)_prune$', name)
    return m.group(1) if m else None


def _parse_method_entry(method_dir, rel_path):
    """
    method/{method}/[{model}/]{dataset}/{drop_dir}/... 경로 파싱.
    model 세그먼트(1b/3b/8b)가 있으면 추출, 없으면 "1b" (레거시).
    반환: (dataset, model, drop, date) or None
    """
    SIZES = {"1b", "3b", "8b"}
    parts = rel_path.lstrip("/").split("/")
    # parts[0] 이 model size 이면 신규 구조, 아니면 레거시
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
    """method/ 하위 모든 메서드를 탐색.
    반환: {(method, dataset, model, drop): accuracy}
    신규 경로: method/{method}/{model}/{dataset}/drop.../eval_result.json
    레거시:   method/{method}/{dataset}/drop.../eval_result.json  → model="1b"
    """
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


def _parse_joint_entry(strat_dir, rel_path):
    """
    joint/strat{X}/[{model}/]{dataset}/mlp{drop}pct_{date}/... 경로 파싱.
    반환: (dataset, model, drop, date) or None
    """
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
    """joint/strat{X}/[{model}/]{dataset}/mlp{drop}pct_{date}/prune_report.json 탐색.
    반환: {("joint_A"|"joint_B", dataset, model, drop): accuracy}"""
    results = {}
    for strat_dir in glob.glob(f"{JOINT_DIR}/strat*/"):
        strat = os.path.basename(os.path.normpath(strat_dir))   # "stratA" or "stratB"
        method = f"joint_{strat[-1]}"                            # "joint_A" or "joint_B"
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
    """joint/strat{X}/[{model}/]{dataset}/mlp{drop}pct_{date}/recover_ep*/eval_final.log 탐색.
    반환: {("joint_A"|"joint_B", dataset, model, drop): accuracy}"""
    results = {}
    for strat_dir in glob.glob(f"{JOINT_DIR}/strat*/"):
        strat = os.path.basename(os.path.normpath(strat_dir))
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


def load_all_adaptive_recover(date_filter=None, model_filter=None):
    """method/{method}/[{model}/]{dataset}/{drop}/recover_ep{N}/eval_final.log 탐색.
    반환: {(method, dataset, model, drop): accuracy}"""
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


# ── 포맷 헬퍼 ────────────────────────────────────────────────────────────────

def fmt_delta(val):
    if val is None:
        return "    -"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:4.1f}"


# ── 테이블 출력 ───────────────────────────────────────────────────────────────

def print_table(prune, recover, full, adp_prune, adp_recover,
                datasets, models, drops, methods_filter,
                show_prune, show_recover, show_full, show_adaptive):

    COL   = 17
    LABEL = 13
    MODEL = 20

    n_cols  = len(drops)
    total_w = MODEL + 3 + LABEL + 3 + n_cols * (COL + 3)
    header  = (f"{'Model':<{MODEL}} | {'':>{LABEL}} | "
               + " | ".join(f"{'drop'+str(d)+'%':^{COL}}" for d in drops))

    # 발견된 method 목록 (METHOD_ORDER 순서)
    found_methods = sorted(
        {m for (m, _, _, _) in list(adp_prune.keys()) + list(adp_recover.keys())},
        key=lambda x: METHOD_ORDER.index(x) if x in METHOD_ORDER else 99
    )
    if methods_filter:
        found_methods = [m for m in found_methods if m in methods_filter]

    for dataset in datasets:
        print()
        print(f"{'='*total_w}")
        print(f"  {dataset.upper()}")
        print(f"{'='*total_w}")
        print(header)
        print("-" * total_w)

        # ── uniform (act_prune / act_prune_recover) ──────────────────────────
        for model in models:
            full_acc   = full.get((dataset, model))
            full_label = f"{model} [={full_acc:.1f}]" if full_acc is not None else f"{model} [=  - ]"

            if show_prune:
                cells = []
                for d in drops:
                    p = prune.get((dataset, model, d))
                    if p is None:
                        cells.append(f"{'':^{COL}}")
                    elif full_acc is not None:
                        s = f"{p:.1f} ({fmt_delta(p - full_acc)})"
                        cells.append(f"{s:^{COL}}")
                    else:
                        cells.append(f"{p:^{COL}.1f}")
                print(f"{full_label:<{MODEL}} | {'prune':>{LABEL}} | " + " | ".join(cells))

            if show_recover:
                cells = []
                for d in drops:
                    r = recover.get((dataset, model, d))
                    p = prune.get((dataset, model, d))
                    if r is None:
                        cells.append(f"{'':^{COL}}")
                    else:
                        dp = (r - p)        if p        is not None else None
                        df = (r - full_acc) if full_acc is not None else None
                        if dp is not None and df is not None:
                            s = f"{r:.1f} ({fmt_delta(dp)}/{fmt_delta(df)})"
                        elif dp is not None:
                            s = f"{r:.1f} ({fmt_delta(dp)})"
                        else:
                            s = f"{r:.1f}"
                        cells.append(f"{s:^{COL}}")
                label = "" if show_prune else full_label
                print(f"{label:<{MODEL}} | {'+recov':>{LABEL}} | " + " | ".join(cells))

            print()

        # ── adaptive methods ─────────────────────────────────────────────────
        if show_adaptive and found_methods:
            print("-" * total_w)

            for method in found_methods:
                for model in models:
                    full_acc = full.get((dataset, model))
                    tag = f"{method} [{model}]"

                    has_any = any(
                        adp_prune.get((method, dataset, model, d)) is not None or
                        adp_recover.get((method, dataset, model, d)) is not None
                        for d in drops
                    )
                    if not has_any:
                        continue

                    if show_prune:
                        cells = []
                        for d in drops:
                            p = adp_prune.get((method, dataset, model, d))
                            if p is None:
                                cells.append(f"{'':^{COL}}")
                            elif full_acc is not None:
                                s = f"{p:.1f} ({fmt_delta(p - full_acc)})"
                                cells.append(f"{s:^{COL}}")
                            else:
                                cells.append(f"{p:^{COL}.1f}")
                        print(f"{tag:<{MODEL}} | {'prune':>{LABEL}} | " + " | ".join(cells))

                    if show_recover:
                        cells = []
                        for d in drops:
                            r = adp_recover.get((method, dataset, model, d))
                            p = adp_prune.get((method, dataset, model, d))
                            if r is None:
                                cells.append(f"{'':^{COL}}")
                            else:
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
    print("* 단위: accuracy (%)")
    print("* Model [=XX.X] : full FT 최고 성능 (baseline)")
    print("* prune  'acc (Δfull)'         : pruning 직후 accuracy, (full 대비 증감)")
    print("* +recov 'acc (Δprune/Δfull)'  : recovery 후 accuracy, (prune 대비 증감 / full 대비 증감)")
    print("* adaptive methods: heuristic / median / top10 / alive / *_rev")
    print("* joint_A / joint_B: MLP(gaussian_3q) + Attn head joint pruning (drop% = MLP drop%)")


def collect_rows(full, adp_recover, datasets, models, drops, methods_filter):
    """테이블 데이터를 dict 리스트로 수집 (CSV/plot용)."""
    rows = []
    found_methods = sorted(
        {m for (m, _, _, _) in adp_recover},
        key=lambda x: METHOD_ORDER.index(x) if x in METHOD_ORDER else 99
    )
    if methods_filter:
        found_methods = [m for m in found_methods if m in methods_filter]

    for dataset in datasets:
        for model in models:
            full_acc = full.get((dataset, model))
            for method in found_methods:
                for drop in drops:
                    acc = adp_recover.get((method, dataset, model, drop))
                    if acc is None:
                        continue
                    rows.append({
                        "dataset": dataset,
                        "model":   model,
                        "method":  method,
                        "drop_pct": drop,
                        "accuracy": round(acc, 2),
                        "full_acc": round(full_acc, 2) if full_acc is not None else None,
                        "delta_full": round(acc - full_acc, 2) if full_acc is not None else None,
                    })
    return rows


def save_csv(rows, path):
    if not rows:
        print(f"[CSV] no data to save.")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = ["dataset", "model", "method", "drop_pct",
                  "accuracy", "full_acc", "delta_full"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"[CSV] saved → {path}  ({len(rows)} rows)")


def save_plots(rows, full, path_prefix, datasets, models):
    """데이터셋별 accuracy vs drop% 라인 플롯."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[PLOT] matplotlib not available, skipping.")
        return []

    if not rows:
        print("[PLOT] no data.")
        return []

    # method → color
    all_methods = sorted({r["method"] for r in rows},
                         key=lambda x: METHOD_ORDER.index(x) if x in METHOD_ORDER else 99)
    cmap   = plt.cm.tab10
    colors = {m: cmap(i % 10) for i, m in enumerate(all_methods)}
    styles = {"joint_A": "-", "joint_B": "--",
              "gaussian_3q": "-", "sigmoid_mono": "--", "step_late": "-."}

    saved = []
    for dataset in datasets:
        for model in models:
            ds_rows = [r for r in rows if r["dataset"] == dataset and r["model"] == model]
            if not ds_rows:
                continue

            fig, ax = plt.subplots(figsize=(9, 5.5))
            full_acc = full.get((dataset, model))

            if full_acc is not None:
                ax.axhline(full_acc, color="black", linewidth=1.5,
                           linestyle=":", label=f"Full FT ({full_acc:.1f}%)")

            for method in all_methods:
                m_rows = sorted([r for r in ds_rows if r["method"] == method],
                                key=lambda r: r["drop_pct"])
                if not m_rows:
                    continue
                xs = [r["drop_pct"] for r in m_rows]
                ys = [r["accuracy"] for r in m_rows]
                ls = styles.get(method, "-")
                ax.plot(xs, ys, "o" + ls, color=colors[method],
                        linewidth=2.2, markersize=7, label=method)

            ax.set_xlabel("MLP Drop %", fontsize=12)
            ax.set_ylabel("Accuracy (%)", fontsize=12)
            ax.set_title(f"{dataset.upper()} — {model}  |  Recovery Accuracy vs Drop%",
                         fontsize=12, fontweight="bold")
            ax.legend(fontsize=9, loc="lower left")
            ax.grid(linestyle="--", alpha=0.4)
            ax.set_xlim(left=0)

            # delta subplot (우측 y축)
            ax2 = ax.twinx()
            for method in all_methods:
                m_rows = sorted([r for r in ds_rows
                                 if r["method"] == method and r["delta_full"] is not None],
                                key=lambda r: r["drop_pct"])
                if not m_rows:
                    continue
                xs = [r["drop_pct"] for r in m_rows]
                ys = [r["delta_full"] for r in m_rows]
                ax2.plot(xs, ys, "s:", color=colors[method],
                         linewidth=1.2, markersize=4, alpha=0.5)
            ax2.axhline(0, color="black", linewidth=0.8, linestyle="-", alpha=0.3)
            ax2.set_ylabel("Δ vs Full FT (pp)", fontsize=10, color="gray")
            ax2.tick_params(axis="y", colors="gray")

            fig.tight_layout()
            path = f"{path_prefix}_{dataset}_{model}.png"
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            saved.append(path)
            print(f"[PLOT] saved → {path}")

    # 전체 데이터셋 한눈에 (서브플롯)
    if len(datasets) > 1:
        fig, axes = plt.subplots(1, len(datasets),
                                 figsize=(7 * len(datasets), 5.5), sharey=False)
        if len(datasets) == 1:
            axes = [axes]
        for ax, dataset in zip(axes, datasets):
            full_acc = full.get((dataset, models[0])) if models else None
            if full_acc is not None:
                ax.axhline(full_acc, color="black", linewidth=1.3,
                           linestyle=":", label=f"Full FT ({full_acc:.1f}%)")
            for method in all_methods:
                m_rows = sorted(
                    [r for r in rows
                     if r["dataset"] == dataset and r["method"] == method],
                    key=lambda r: r["drop_pct"])
                if not m_rows:
                    continue
                xs = [r["drop_pct"] for r in m_rows]
                ys = [r["accuracy"] for r in m_rows]
                ax.plot(xs, ys, "o" + styles.get(method, "-"),
                        color=colors[method], linewidth=2.2,
                        markersize=7, label=method)
            ax.set_title(dataset.upper(), fontsize=12, fontweight="bold")
            ax.set_xlabel("MLP Drop %"); ax.set_ylabel("Accuracy (%)")
            ax.legend(fontsize=8, loc="lower left")
            ax.grid(linestyle="--", alpha=0.4)

        fig.suptitle("Recovery Accuracy vs Drop% — All Datasets",
                     fontsize=13, fontweight="bold", y=1.01)
        fig.tight_layout()
        overview = f"{path_prefix}_overview.png"
        fig.savefig(overview, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(overview)
        print(f"[PLOT] saved → {overview}")

    return saved


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",    nargs="+", default=None)
    p.add_argument("--model",      nargs="+", default=None)
    p.add_argument("--drop",       nargs="+", type=int, default=None)
    p.add_argument("--date",       default=None, help="date_tag 필터 (예: 0331)")
    p.add_argument("--method",     nargs="+", default=None,
                   help="adaptive method 필터 (예: median top10 alive_rev)")
    p.add_argument("--no-recover",  action="store_true")
    p.add_argument("--no-prune",    action="store_true")
    p.add_argument("--no-full",     action="store_true")
    p.add_argument("--no-adaptive", action="store_true")
    p.add_argument("--joint",       action="store_true",
                   help="joint_A / joint_B 결과 포함 (MLP+Attn joint pruning)")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--joint-dir",   default=None,
                   help="joint pruning 결과 디렉토리 (기본: JOINT_DIR 환경변수 또는 output/joint)")
    p.add_argument("--save-csv",    default=None, metavar="PATH",
                   help="결과를 CSV로 저장할 경로 (예: results/summary.csv)")
    p.add_argument("--save-plot",   default=None, metavar="PREFIX",
                   help="결과 시각화 저장 prefix (예: results/plots/summary → summary_{dataset}_{model}.png)")
    args = p.parse_args()

    global RESULTS_DIR, JOINT_DIR
    if args.results_dir:
        RESULTS_DIR = args.results_dir
    if args.joint_dir:
        JOINT_DIR = args.joint_dir

    datasets = args.dataset or ALL_DATASETS
    models   = args.model   or ALL_MODELS
    drops    = args.drop    or ALL_DROPS

    show_prune    = not args.no_prune
    show_recover  = not args.no_recover
    show_full     = not args.no_full
    show_adaptive = not args.no_adaptive

    print(f"[Loading results from {RESULTS_DIR}]")
    if args.date:
        print(f"[Filter: date_tag={args.date}]")
    if args.method:
        print(f"[Filter: method={args.method}]")

    prune       = load_prune(args.date)
    recover     = load_recover(args.date)
    full        = load_full()
    adp_prune   = load_all_adaptive_prune(args.date, model_filter=models)
    adp_recover = load_all_adaptive_recover(args.date, model_filter=models)

    if args.joint:
        print(f"[Loading joint results from {JOINT_DIR}]")
        adp_prune.update(load_joint_prune(args.date, model_filter=models))
        adp_recover.update(load_joint_recover(args.date, model_filter=models))

    n_prune     = sum(1 for (ds, mo, _) in prune   if ds in datasets and mo in models)
    n_recover   = sum(1 for (ds, mo, _) in recover if ds in datasets and mo in models)
    n_full      = sum(1 for (ds, mo)    in full    if ds in datasets and mo in models)
    found_methods = sorted(
        {m for (m, ds, mo, _) in list(adp_prune.keys()) + list(adp_recover.keys())
         if ds in datasets and mo in models},
        key=lambda x: METHOD_ORDER.index(x) if x in METHOD_ORDER else 99
    )
    print(f"[Found: {n_prune} prune, {n_recover} recovery, {n_full} full FT results]")
    print(f"[Found adaptive methods: {found_methods}]")
    print(f"[Found: {len(adp_prune)} adaptive prune, {len(adp_recover)} adaptive recovery entries]\n")

    print_table(prune, recover, full, adp_prune, adp_recover,
                datasets, models, drops, args.method,
                show_prune, show_recover, show_full, show_adaptive)

    # CSV / Plot 저장
    if args.save_csv or args.save_plot:
        rows = collect_rows(full, adp_recover, datasets, models, drops, args.method)
        if args.save_csv:
            save_csv(rows, args.save_csv)
        if args.save_plot:
            save_plots(rows, full, args.save_plot, datasets, models)


if __name__ == "__main__":
    main()
