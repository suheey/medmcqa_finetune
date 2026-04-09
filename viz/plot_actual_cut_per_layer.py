"""
plot_actual_cut_per_layer.py

실제 gaussian_3q drop70% 기준으로 각 레이어에서
실제로 어떤 뉴런이 잘리고 남는지를 보여줌.

레이어마다 drop%가 다름:
  L0~L4  : 25% drop  (대부분 유지)
  L5     : 35% drop
  L6     : 65% drop
  L7~L15 : 99% drop  (거의 전부 제거)

사용법:
    python viz/plot_actual_cut_per_layer.py
    python viz/plot_actual_cut_per_layer.py --dataset medmcqa --method gaussian_3q --drop 70
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

RESULTS_BASE = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/output/elastic"
DEFAULT_OUT  = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/plots/neuron_dist_per_layer"


def find_mav_path(dataset, method="step_late"):
    for m in [method, "step_late", "gaussian_3q"]:
        files = sorted(glob.glob(
            f"{RESULTS_BASE}/method/{m}/{dataset}/drop5pct*/activation_scores/layer_mav.json"))
        if files:
            return files[0]
    return None


def find_report(method, dataset, drop_pct):
    files = sorted(glob.glob(
        f"{RESULTS_BASE}/method/{method}/{dataset}/drop{drop_pct}pct*/pruning_report.json"))
    if files:
        d = json.load(open(files[0]))
        if "layers" in d:
            return d
    return None


def load_mav(path):
    d = json.load(open(path))
    return {int(k): np.array(v, dtype=np.float32) for k, v in d.items()}


def plot_actual_cut(mav, report, method, dataset, drop_pct, out_dir):
    layers   = sorted(mav.keys())
    n        = len(layers)
    ncols    = 4
    nrows    = (n + ncols - 1) // ncols

    # 레이어별 실제 keep 수
    layer_keep = {int(li): report["layers"][str(li)]["n_keep"] for li in range(n)}
    layer_drop_pct = {int(li): 100 - report["layers"][str(li)]["keep_ratio_pct"]
                      for li in range(n)}

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 3.8))
    axes_flat = axes.flatten()

    fig.suptitle(
        f"Actual Neuron Cut per Layer — {dataset.upper()}  |  {method}, global drop={drop_pct}%\n"
        f"Orange = KEPT  |  Blue = DROPPED  |  Red dashed = actual cut threshold\n"
        f"(Each layer has a DIFFERENT drop budget — early: ~25%, late: ~99%)",
        fontsize=12, fontweight="bold", y=1.01
    )

    for idx, li in enumerate(layers):
        ax  = axes_flat[idx]
        arr = mav[li]

        n_keep   = layer_keep[li]
        n_drop   = len(arr) - n_keep
        dp       = layer_drop_pct[li]

        # MAV 낮은 순으로 정렬 → 하위 n_drop개가 제거 대상
        sorted_idx = np.argsort(arr)
        dropped_vals = arr[sorted_idx[:n_drop]]
        kept_vals    = arr[sorted_idx[n_drop:]]
        cut_thresh   = arr[sorted_idx[n_drop - 1]] if n_drop > 0 else 0.0

        # log-x bins
        all_log = np.log10(np.clip(arr, 1e-6, None))
        bins    = np.linspace(all_log.min(), all_log.max(), 60)

        ax.hist(np.log10(np.clip(dropped_vals, 1e-6, None)),
                bins=bins, color="#1E88E5", alpha=0.85, label=f"dropped ({n_drop:,})")
        ax.hist(np.log10(np.clip(kept_vals, 1e-6, None)),
                bins=bins, color="#FB8C00", alpha=0.85, label=f"kept ({n_keep:,})")

        if n_drop > 0:
            ax.axvline(np.log10(max(cut_thresh, 1e-6)),
                       color="red", linewidth=2.2, linestyle="--")

        # 배경색으로 drop 강도 표시
        bg_alpha = dp / 100 * 0.12
        ax.set_facecolor((*[c for c in [0.1, 0.1, 0.8]], bg_alpha))

        # 제목: drop%를 크고 명확하게
        title_color = "#B71C1C" if dp >= 90 else ("#E65100" if dp >= 60 else "#1B5E20")
        ax.set_title(
            f"L{li}  —  drop {dp:.0f}%\n"
            f"cut @ {cut_thresh:.4f}  |  kept {n_keep:,} / {len(arr):,}",
            fontsize=9.5, fontweight="bold", color=title_color
        )
        ax.set_xlabel("log₁₀(MAV)", fontsize=8)
        ax.set_ylabel("Count", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.grid(linestyle="--", alpha=0.25)

        # dropped 중 near-zero 비율
        if len(dropped_vals) > 0:
            pct_nz = (dropped_vals < 0.01).mean() * 100
            ax.text(0.03, 0.96,
                    f"dropped 중\nnear-zero: {pct_nz:.0f}%",
                    transform=ax.transAxes, fontsize=7.5,
                    va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.85))

        ax.legend(fontsize=7.5, loc="upper right")

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    # 공통 legend
    handles = [
        mpatches.Patch(color="#1E88E5", alpha=0.85, label="Dropped neurons (low MAV)"),
        mpatches.Patch(color="#FB8C00", alpha=0.85, label="Kept neurons (high MAV)"),
        plt.Line2D([0], [0], color="red", lw=2, linestyle="--", label="Actual cut threshold"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               fontsize=10, bbox_to_anchor=(0.5, -0.025))

    fig.tight_layout(h_pad=3.0, w_pad=2.0)
    path = os.path.join(out_dir, f"04b_actual_cut_{method}_drop{drop_pct}_{dataset}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_summary_bar(report, method, dataset, drop_pct, out_dir):
    """
    레이어별 drop%를 한눈에 보는 요약 막대 + 실제 cut threshold 값.
    """
    n = len(report["layers"])
    layers = list(range(n))
    drops  = [100 - report["layers"][str(li)]["keep_ratio_pct"] for li in layers]
    cuts   = []

    # MAV에서 실제 cut threshold 계산은 mav 필요 — 여기선 drop%만 표시
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    # 막대: drop%
    ax = axes[0]
    colors = ["#B71C1C" if d >= 90 else
              "#E65100" if d >= 60 else
              "#F57F17" if d >= 30 else
              "#1B5E20"
              for d in drops]
    bars = ax.bar(layers, drops, color=colors, alpha=0.85, edgecolor="white", linewidth=0.8)
    for bar, d in zip(bars, drops):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{d:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.axhline(drop_pct, color="black", linestyle=":", linewidth=1.5,
               label=f"global target {drop_pct}%")
    ax.set_title(f"Actual Drop% per Layer — {method}, global={drop_pct}%\n"
                 f"(same global drop% → very different per-layer budgets)",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Layer Index"); ax.set_ylabel("Drop %")
    ax.set_xticks(layers); ax.set_xticklabels([f"L{li}" for li in layers], fontsize=9)
    ax.set_ylim(0, 110); ax.legend(fontsize=9); ax.grid(axis="y", linestyle="--", alpha=0.4)

    # kept neurons 수
    ax2 = axes[1]
    keeps = [report["layers"][str(li)]["n_keep"] for li in layers]
    orig  = report["layers"]["0"]["n_original"]
    ax2.bar(layers, keeps, color=colors, alpha=0.85, edgecolor="white")
    for li, k in zip(layers, keeps):
        ax2.text(li, k + 30, f"{k:,}", ha="center", va="bottom",
                 fontsize=7.5, fontweight="bold", rotation=40)
    ax2.axhline(orig, color="gray", linestyle="--", linewidth=1, label=f"original ({orig:,})")
    ax2.set_title(f"Kept Neuron Count per Layer\n(orange=light drop, red=heavy drop)",
                  fontsize=11, fontweight="bold")
    ax2.set_xlabel("Layer Index"); ax2.set_ylabel("# Kept neurons")
    ax2.set_xticks(layers); ax2.set_xticklabels([f"L{li}" for li in layers], fontsize=9)
    ax2.legend(fontsize=9); ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(f"{dataset.upper()} — {method} drop{drop_pct}%: Per-Layer Budget Summary",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = os.path.join(out_dir, f"04c_layer_budget_summary_{method}_drop{drop_pct}_{dataset}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="medmcqa",
                   choices=["medmcqa", "piqa", "lex_glue"])
    p.add_argument("--method",  default="gaussian_3q")
    p.add_argument("--drop",    type=int, default=70)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    out_dir = args.out_dir or DEFAULT_OUT
    os.makedirs(out_dir, exist_ok=True)

    mav_path = find_mav_path(args.dataset)
    report   = find_report(args.method, args.dataset, args.drop)

    if mav_path is None:
        print("layer_mav.json not found."); return
    if report is None:
        print(f"pruning_report not found for {args.method} drop{args.drop}%"); return

    mav = load_mav(mav_path)
    print(f"[MAV]    {mav_path}")
    print(f"[Report] {args.method} drop{args.drop}%  ({args.dataset})")
    print(f"[Output] {out_dir}\n")

    # 레이어별 실제 drop% 출력
    print(f"{'Layer':>6}  {'actual_drop%':>13}  {'n_keep':>8}  {'cut_thresh':>12}")
    for li in sorted(mav.keys()):
        arr    = mav[li]
        n_keep = report["layers"][str(li)]["n_keep"]
        n_drop = len(arr) - n_keep
        dp     = 100 - report["layers"][str(li)]["keep_ratio_pct"]
        sorted_arr = np.sort(arr)
        thresh = sorted_arr[n_drop - 1] if n_drop > 0 else 0.0
        print(f"  L{li:2d}   {dp:12.1f}%  {n_keep:8,}  {thresh:12.5f}")

    saved = []

    p1 = plot_actual_cut(mav, report, args.method, args.dataset, args.drop, out_dir)
    saved.append(p1); print(f"\n[1/2] {p1}")

    p2 = plot_summary_bar(report, args.method, args.dataset, args.drop, out_dir)
    saved.append(p2); print(f"[2/2] {p2}")

    print(f"\nDone. {len(saved)} plot(s) → {out_dir}/")


if __name__ == "__main__":
    main()
