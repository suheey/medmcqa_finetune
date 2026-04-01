"""
analysis/prune_analysis.py
==========================
A1. Pareto Frontier  — accuracy vs actual MLP params kept (%)
A2. Recovery Ratio   — (recover - prune) / (baseline - prune)

Usage:
    python analysis/prune_analysis.py
    python analysis/prune_analysis.py --datasets piqa medmcqa
    python analysis/prune_analysis.py --methods gaussian_3q step_late gaussian_end
    python analysis/prune_analysis.py --out_dir analysis/figures
"""

import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── 경로 설정 ─────────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR  = os.path.join(PROJECT_ROOT,
               "../medmcqa-finetune-results")   # ../medmcqa-finetune-results

METHOD_OUTPUT_DIR = os.path.join(RESULTS_DIR, "output/elastic/method")
FULL_LOG_DIR      = os.path.join(RESULTS_DIR, "logs/full")

# ── 스타일 ────────────────────────────────────────────────────────────────────
BG = "#0d1117"
plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    BG,
    "axes.edgecolor":    "#30363d",
    "axes.labelcolor":   "#e6edf3",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "text.color":        "#e6edf3",
    "grid.color":        "#21262d",
    "grid.linestyle":    "--",
    "grid.alpha":        0.6,
    "legend.facecolor":  "#161b22",
    "legend.edgecolor":  "#30363d",
    "font.size":         11,
})

# position 기반 vs activation 기반 구분
POSITION_METHODS = {
    "gaussian_end", "gaussian_3q", "gaussian_mid",
    "sigmoid_mono", "step_late", "pos_grad",
}

METHOD_COLORS = {
    "step_late":    "#ff7b72",   # red
    "gaussian_3q":  "#ffa657",   # orange
    "gaussian_end": "#f0e68c",   # yellow
    "gaussian_mid": "#d2a8ff",   # purple
    "sigmoid_mono": "#79c0ff",   # blue
    "pos_grad":     "#56d364",   # green
    "heuristic":    "#6e7681",   # gray
    "median":       "#8b949e",
    "top10":        "#484f58",
    "alive":        "#3d444d",
    "median_rev":   "#7d8590",
    "top10_rev":    "#545d68",
    "alive_rev":    "#424a53",
}

METHOD_MARKERS = {
    "step_late":    "D",
    "gaussian_3q":  "o",
    "gaussian_end": "s",
    "gaussian_mid": "^",
    "sigmoid_mono": "p",
    "pos_grad":     "h",
    "heuristic":    "x",
    "median":       "+",
    "top10":        "v",
    "alive":        "<",
    "median_rev":   ">",
    "top10_rev":    "1",
    "alive_rev":    "2",
}

# ── 데이터 로딩 ───────────────────────────────────────────────────────────────

def get_baseline(dataset: str, model: str = "1b") -> float:
    """logs/full/{model}/{dataset}/*/eval_step*.log 에서 최고 accuracy 반환."""
    pattern = os.path.join(FULL_LOG_DIR, model, dataset, "*", "eval_step*.log")
    best = None
    for fpath in glob.glob(pattern):
        for line in open(fpath, errors="ignore"):
            m = re.search(r"Accuracy\s*[:\|]\s*([\d.]+)", line, re.I)
            if m:
                val = float(m.group(1))
                if best is None or val > best:
                    best = val
    return best


def get_actual_kept(drop_dir: str) -> float | None:
    """recover_ep3/config.json 의 mlp_intermediate_sizes 로 실제 MLP keep ratio 계산."""
    cfg_path = os.path.join(drop_dir, "recover_ep3", "config.json")
    if not os.path.exists(cfg_path):
        # eval_result.json 의 compression_pct fallback (100 - compression_pct = kept)
        ej = os.path.join(drop_dir, "eval_result.json")
        if os.path.exists(ej):
            info = json.load(open(ej))
            cp = info.get("compression_pct")
            if cp is not None:
                return 100.0 - cp
        return None
    cfg = json.load(open(cfg_path))
    sizes = cfg.get("mlp_intermediate_sizes")
    orig  = cfg.get("intermediate_size")
    if sizes and orig:
        return sum(sizes) / (orig * len(sizes)) * 100.0
    return None


def load_all_results(methods, datasets, recover_ep=3):
    """
    Returns list of dicts:
      method, dataset, drop_pct, prune_acc, recover_acc, kept_pct
    """
    rows = []
    for method in methods:
        for dataset in datasets:
            pattern = os.path.join(METHOD_OUTPUT_DIR, method, dataset, "drop*pct_*/")
            for drop_dir in sorted(glob.glob(pattern)):
                ej = os.path.join(drop_dir, "eval_result.json")
                if not os.path.exists(ej):
                    continue
                info = json.load(open(ej))
                prune_acc = info.get("accuracy")
                if prune_acc is None:
                    continue

                dirname = os.path.basename(drop_dir.rstrip("/"))
                m = re.match(r"drop(\d+)pct", dirname)
                if not m:
                    continue
                drop_pct = int(m.group(1))

                # recover accuracy
                rec_log = os.path.join(drop_dir, f"recover_ep{recover_ep}", "eval_final.log")
                recover_acc = None
                if os.path.exists(rec_log):
                    for line in open(rec_log, errors="ignore"):
                        rm = re.search(r"Accuracy\s*[:\|]\s*([\d.]+)", line, re.I)
                        if rm:
                            recover_acc = float(rm.group(1))

                kept_pct = get_actual_kept(drop_dir)

                rows.append({
                    "method":      method,
                    "dataset":     dataset,
                    "drop_pct":    drop_pct,
                    "prune_acc":   prune_acc,
                    "recover_acc": recover_acc,
                    "kept_pct":    kept_pct,
                })
    return rows


# ── A2: Recovery Ratio ────────────────────────────────────────────────────────

def compute_recovery_ratio(prune_acc, recover_acc, baseline):
    """
    recovery_ratio = (recover - prune) / (baseline - prune)
    1.0 = 완전 복원, 0.0 = 전혀 복원 안 됨, <0 = 오히려 나빠짐
    None if not computable.
    """
    if recover_acc is None or baseline is None:
        return None
    gap = baseline - prune_acc
    if abs(gap) < 1e-6:
        return 1.0
    return (recover_acc - prune_acc) / gap


def plot_recovery_ratio(rows, baselines, datasets, methods, out_dir):
    """
    데이터셋별 subplot, x=drop_pct, y=recovery_ratio, 방법별 line.
    """
    drop_levels = sorted({r["drop_pct"] for r in rows})
    ncols = len(datasets)
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 6), sharey=False)
    if ncols == 1:
        axes = [axes]

    fig.suptitle("A2 · Recovery Ratio  =  (Recover − Prune) / (Baseline − Prune)\n"
                 "1.0 = full recovery  ·  0.0 = no recovery",
                 fontsize=13, fontweight="bold", y=1.01)

    for ax, dataset in zip(axes, datasets):
        baseline = baselines.get(dataset)
        ax.axhline(1.0, color="#39d353", lw=1.2, ls="--", alpha=0.7, label="perfect recovery")
        ax.axhline(0.0, color="#ff7b72", lw=1.0, ls=":",  alpha=0.5)

        # group by method
        method_data = {}
        for r in rows:
            if r["dataset"] != dataset:
                continue
            rr = compute_recovery_ratio(r["prune_acc"], r["recover_acc"], baseline)
            if rr is None:
                continue
            method_data.setdefault(r["method"], []).append((r["drop_pct"], rr))

        # sort position methods first for visual clarity
        sorted_methods = sorted(
            method_data.keys(),
            key=lambda m: (0 if m in POSITION_METHODS else 1, m)
        )

        for meth in sorted_methods:
            pts = sorted(method_data[meth])
            xs  = [p[0] for p in pts]
            ys  = [p[1] for p in pts]
            col = METHOD_COLORS.get(meth, "#8b949e")
            mk  = METHOD_MARKERS.get(meth, "o")
            lw  = 2.4 if meth in POSITION_METHODS else 1.2
            alpha = 1.0 if meth in POSITION_METHODS else 0.55
            ax.plot(xs, ys, color=col, marker=mk, lw=lw, ms=6,
                    alpha=alpha, label=meth, zorder=3 if meth in POSITION_METHODS else 2)

        ax.set_title(dataset.upper(), fontsize=13, fontweight="bold",
                     color="#e6edf3", pad=8)
        ax.set_xlabel("Drop %", fontsize=11)
        ax.set_ylabel("Recovery Ratio", fontsize=11)
        ax.set_xlim(0, 95)
        ax.set_ylim(-0.1, 1.3)
        ax.set_xticks(drop_levels)
        ax.grid(True)

        if baseline is not None:
            ax.text(0.98, 1.02, f"baseline={baseline:.1f}%",
                    transform=ax.transAxes, ha="right", fontsize=9,
                    color="#8b949e")

        legend = ax.legend(fontsize=8.5, ncol=2, loc="lower left",
                           framealpha=0.85)
        for text in legend.get_texts():
            if text.get_text() in POSITION_METHODS:
                text.set_fontweight("bold")

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "A2_recovery_ratio.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"[saved] {out_path}")
    return out_path


# ── A1: Pareto Frontier ───────────────────────────────────────────────────────

def plot_pareto_frontier(rows, baselines, datasets, methods, out_dir):
    """
    데이터셋별 subplot.
    x = actual MLP kept % (낮을수록 더 많이 압축)
    y = recover accuracy
    Pareto frontier: 같은 kept%에서 가장 높은 accuracy를 이은 선
    """
    ncols = len(datasets)
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 6), sharey=False)
    if ncols == 1:
        axes = [axes]

    fig.suptitle("A1 · Pareto Frontier  —  Accuracy vs Compression\n"
                 "x = MLP params kept (%)  ·  y = accuracy after recovery  ·  right & up = better",
                 fontsize=13, fontweight="bold", y=1.01)

    for ax, dataset in zip(axes, datasets):
        baseline = baselines.get(dataset)

        # baseline line
        if baseline:
            ax.axhline(baseline, color="#39d353", lw=1.5, ls="--",
                       alpha=0.7, label=f"baseline ({baseline:.1f}%)")

        # scatter per method
        all_points = []  # (kept_pct, acc) for global pareto
        for meth in methods:
            pts = []
            for r in rows:
                if r["dataset"] != dataset or r["method"] != meth:
                    continue
                if r["recover_acc"] is None or r["kept_pct"] is None:
                    continue
                pts.append((r["kept_pct"], r["recover_acc"]))
            if not pts:
                continue

            pts.sort()
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            col = METHOD_COLORS.get(meth, "#8b949e")
            mk  = METHOD_MARKERS.get(meth, "o")
            lw  = 2.2 if meth in POSITION_METHODS else 1.0
            alpha = 1.0 if meth in POSITION_METHODS else 0.5
            ms  = 8 if meth in POSITION_METHODS else 5
            ax.plot(xs, ys, color=col, marker=mk, lw=lw, ms=ms,
                    alpha=alpha, label=meth,
                    zorder=3 if meth in POSITION_METHODS else 2)
            all_points.extend(pts)

        # Pareto frontier overlay
        if all_points:
            all_points.sort()
            pareto_x, pareto_y = [], []
            best = -np.inf
            for x, y in all_points:
                if y > best:
                    best = y
                    pareto_x.append(x)
                    pareto_y.append(y)
            ax.plot(pareto_x, pareto_y, color="#ffffff", lw=2.5, ls="-",
                    alpha=0.35, zorder=1, label="pareto frontier")
            ax.fill_between(pareto_x, pareto_y,
                            min(pareto_y) - 2,
                            color="#ffffff", alpha=0.04)

        ax.set_title(dataset.upper(), fontsize=13, fontweight="bold",
                     color="#e6edf3", pad=8)
        ax.set_xlabel("MLP Params Kept (%)", fontsize=11)
        ax.set_ylabel("Recovery Accuracy (%)", fontsize=11)
        ax.invert_xaxis()   # 왼쪽=more compressed
        ax.grid(True)

        ax.text(0.02, 0.98, "← more compressed",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=8.5, color="#484f58", style="italic")
        ax.text(0.98, 0.98, "less compressed →",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=8.5, color="#484f58", style="italic")

        legend = ax.legend(fontsize=8.5, ncol=2, loc="lower right",
                           framealpha=0.85)
        for text in legend.get_texts():
            if text.get_text() in POSITION_METHODS:
                text.set_fontweight("bold")

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "A1_pareto_frontier.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"[saved] {out_path}")
    return out_path


# ── A2 summary table ──────────────────────────────────────────────────────────

def print_recovery_table(rows, baselines, datasets, methods):
    """Recovery ratio를 terminal에 정리."""
    TARGET_DROPS = [30, 50, 90]
    print()
    for dataset in datasets:
        baseline = baselines.get(dataset, None)
        print(f"\n{'='*80}")
        print(f"  {dataset.upper()}  (baseline={baseline:.2f}%)")
        print(f"{'='*80}")
        header = f"{'method':<16}" + "".join(f"  drop{d}%(rr)" for d in TARGET_DROPS)
        print(header)
        print("-" * len(header))
        sorted_methods = sorted(
            methods,
            key=lambda m: (0 if m in POSITION_METHODS else 1, m)
        )
        for meth in sorted_methods:
            row_str = f"{meth:<16}"
            for drop in TARGET_DROPS:
                match = [r for r in rows
                         if r["method"] == meth and r["dataset"] == dataset
                         and r["drop_pct"] == drop]
                if not match or match[0]["recover_acc"] is None:
                    row_str += f"   {'N/A':>8}  "
                    continue
                r  = match[0]
                rr = compute_recovery_ratio(r["prune_acc"], r["recover_acc"], baseline)
                rec = r["recover_acc"]
                tag = "✦" if meth in POSITION_METHODS else " "
                row_str += f"   {rec:4.1f}({rr:+.2f}){tag} "
            print(row_str)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=["piqa", "medmcqa", "lex_glue"])
    parser.add_argument("--methods",  nargs="+",
                        default=[
                            "step_late", "gaussian_3q", "gaussian_end",
                            "gaussian_mid", "sigmoid_mono", "pos_grad",
                            "heuristic", "median", "top10", "alive",
                            "median_rev", "top10_rev", "alive_rev",
                        ])
    parser.add_argument("--model",      default="1b")
    parser.add_argument("--recover_ep", type=int, default=3)
    parser.add_argument("--out_dir",    default=os.path.join(SCRIPT_DIR, "figures"))
    args = parser.parse_args()

    # baselines
    baselines = {}
    for ds in args.datasets:
        b = get_baseline(ds, args.model)
        baselines[ds] = b
        print(f"[baseline] {ds}: {b}")

    # load data
    rows = load_all_results(args.methods, args.datasets, args.recover_ep)
    print(f"[loaded] {len(rows)} rows")

    # filter to methods with any data
    active_methods = sorted({r["method"] for r in rows})
    print(f"[methods] {active_methods}")

    # A2: recovery ratio
    plot_recovery_ratio(rows, baselines, args.datasets, active_methods, args.out_dir)

    # A1: pareto frontier
    plot_pareto_frontier(rows, baselines, args.datasets, active_methods, args.out_dir)

    # terminal summary
    print_recovery_table(rows, baselines, args.datasets, active_methods)


if __name__ == "__main__":
    main()
