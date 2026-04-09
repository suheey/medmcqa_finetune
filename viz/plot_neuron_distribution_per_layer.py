"""
plot_neuron_distribution_per_layer.py — 레이어별 뉴런 MAV 분포 상세 시각화

각 레이어 내 8,192개 뉴런의 실제 MAV 분포를 보고
어디서 잘라야 하는지(threshold)를 파악하기 위한 분석.

그림:
  1. 레이어별 히스토그램 grid (16개) — linear/log scale
  2. 레이어별 정렬된 MAV 곡선 (sorted neuron index vs MAV)
     → "elbow" 위치가 natural threshold
  3. 여러 drop% 기준선을 각 레이어 분포 위에 오버레이
     → 실제로 어떤 뉴런들이 잘리는지 확인
  4. 레이어 × drop% heatmap — 잘린 뉴런들의 평균 MAV

사용법:
    python viz/plot_neuron_distribution_per_layer.py
    python viz/plot_neuron_distribution_per_layer.py --dataset piqa
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

RESULTS_BASE = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/output/elastic"
DEFAULT_OUT  = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/plots/neuron_dist_per_layer"

LAYER_COLORS = plt.cm.coolwarm(np.linspace(0, 1, 16))


def find_mav_path(dataset, method="step_late"):
    for m in [method, "step_late", "gaussian_3q"]:
        files = sorted(glob.glob(
            f"{RESULTS_BASE}/method/{m}/{dataset}/drop5pct*/activation_scores/layer_mav.json"))
        if files:
            return files[0]
    return None


def load_mav(path):
    d = json.load(open(path))
    return {int(k): np.array(v, dtype=np.float32) for k, v in d.items()}


# ── Plot 1: 레이어별 히스토그램 grid ──────────────────────────────────────────

def plot_histogram_grid(mav, dataset, out_dir):
    """
    16개 레이어 각각의 뉴런 MAV 분포 히스토그램.
    위: linear scale  /  아래: log-x scale
    각 히스토그램에 주요 percentile 선 표시.
    """
    layers = sorted(mav.keys())
    n = len(layers)
    ncols = 8
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows * 2, ncols,
                             figsize=(ncols * 2.8, nrows * 2 * 3.2))
    fig.suptitle(f"Neuron MAV Distribution per Layer — {dataset.upper()}\n"
                 f"Top rows: linear scale  |  Bottom rows: log scale  "
                 f"(red=p10, orange=p50, green=p90)",
                 fontsize=13, fontweight="bold", y=1.01)

    drop_pcts  = [10, 30, 50, 70, 90]
    pct_colors = ["#E53935", "#FB8C00", "#FDD835", "#43A047", "#1E88E5"]

    for idx, li in enumerate(layers):
        arr   = mav[li]
        color = LAYER_COLORS[li]
        row, col = divmod(idx, ncols)

        # ── Linear scale (상단)
        ax_lin = axes[row][col]
        ax_lin.hist(arr, bins=80, color=color, alpha=0.8, edgecolor="none")

        for dp, pc in zip(drop_pcts, pct_colors):
            thresh = np.percentile(arr, dp)
            ax_lin.axvline(thresh, color=pc, linewidth=1.2, linestyle="--", alpha=0.9)

        ax_lin.set_title(f"L{li}", fontsize=10, fontweight="bold",
                         color="black", pad=3)
        ax_lin.set_xlabel("MAV", fontsize=7.5)
        ax_lin.set_ylabel("Count", fontsize=7.5)
        ax_lin.tick_params(labelsize=7)
        ax_lin.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"{int(x/1000)}k" if x >= 1000 else str(int(x))))

        # 통계 텍스트
        p50 = np.percentile(arr, 50)
        pct_near_zero = (arr < 0.01).mean() * 100
        ax_lin.text(0.97, 0.96,
                    f"med={p50:.4f}\n<0.01: {pct_near_zero:.0f}%",
                    transform=ax_lin.transAxes,
                    fontsize=6.5, ha="right", va="top",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

        # ── Log-x scale (하단)
        ax_log = axes[row + nrows][col]
        log_arr = np.log10(np.clip(arr, 1e-6, None))
        ax_log.hist(log_arr, bins=80, color=color, alpha=0.8, edgecolor="none")

        for dp, pc in zip(drop_pcts, pct_colors):
            thresh_log = np.log10(max(np.percentile(arr, dp), 1e-6))
            ax_log.axvline(thresh_log, color=pc, linewidth=1.2, linestyle="--", alpha=0.9)

        ax_log.set_title(f"L{li} (log)", fontsize=9, pad=3)
        ax_log.set_xlabel("log₁₀(MAV)", fontsize=7.5)
        ax_log.set_ylabel("Count", fontsize=7.5)
        ax_log.tick_params(labelsize=7)

    # 빈 axes 숨김
    total_slots = nrows * ncols
    for idx in range(n, total_slots):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)
        axes[row + nrows][col].set_visible(False)

    # legend
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=pc, linestyle="--", linewidth=1.5,
                      label=f"p{dp} (drop {dp}%)")
               for dp, pc in zip(drop_pcts, pct_colors)]
    fig.legend(handles=handles, loc="lower center", ncol=len(drop_pcts),
               fontsize=9, bbox_to_anchor=(0.5, -0.015))

    fig.tight_layout(h_pad=2.5, w_pad=1.0)
    path = os.path.join(out_dir, f"01_histogram_grid_{dataset}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 2: Sorted MAV 곡선 — elbow 찾기 ──────────────────────────────────────

def plot_sorted_mav_curves(mav, dataset, out_dir):
    """
    뉴런을 MAV 낮은 순으로 정렬한 후 index vs MAV 곡선.
    "elbow" = 급격히 올라가는 지점 → natural threshold.
    레이어마다 elbow 위치가 다름 → 동일 drop%가 의미하는 바가 다름.
    """
    layers = sorted(mav.keys())

    fig, axes = plt.subplots(2, 1, figsize=(15, 11))

    # 상단: absolute MAV
    ax = axes[0]
    for li in layers:
        arr    = np.sort(mav[li])
        xs     = np.linspace(0, 100, len(arr))
        ax.plot(xs, arr, color=LAYER_COLORS[li], linewidth=1.5, alpha=0.85,
                label=f"L{li}")

    ax.set_xlabel("Neuron percentile (sorted by MAV, low→high)", fontsize=12)
    ax.set_ylabel("MAV value", fontsize=12)
    ax.set_title(f"Sorted Neuron MAV Curves — {dataset.upper()}\n"
                 f"Elbow = natural threshold (sharp rise point)",
                 fontsize=12, fontweight="bold")
    ax.grid(linestyle="--", alpha=0.3)

    # drop% 수직선
    for dp, lc in [(50, "gray"), (70, "salmon"), (90, "red")]:
        ax.axvline(dp, color=lc, linestyle=":", linewidth=1.5, alpha=0.7,
                   label=f"drop {dp}%")

    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 15))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Layer index", fraction=0.02, pad=0.01)
    ax.legend(fontsize=7.5, ncol=4, loc="upper left")

    # 하단: log-y scale (elbow 더 잘 보임)
    ax2 = axes[1]
    for li in layers:
        arr = np.sort(mav[li])
        xs  = np.linspace(0, 100, len(arr))
        ax2.semilogy(xs, arr, color=LAYER_COLORS[li], linewidth=1.5, alpha=0.85)

    ax2.set_xlabel("Neuron percentile (sorted by MAV, low→high)", fontsize=12)
    ax2.set_ylabel("MAV value (log scale)", fontsize=12)
    ax2.set_title("Same curves — log-y scale (elbow structure clearer)",
                  fontsize=12, fontweight="bold")
    ax2.grid(which="both", linestyle="--", alpha=0.3)

    for dp, lc in [(50, "gray"), (70, "salmon"), (90, "red")]:
        ax2.axvline(dp, color=lc, linestyle=":", linewidth=1.5, alpha=0.7,
                    label=f"drop {dp}%")

    plt.colorbar(sm, ax=ax2, label="Layer index", fraction=0.02, pad=0.01)
    ax2.legend(fontsize=8, loc="upper left")

    fig.tight_layout(h_pad=3)
    path = os.path.join(out_dir, f"02_sorted_mav_curves_{dataset}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 3: 레이어별 drop%에 따른 실제 threshold 값 ───────────────────────────

def plot_threshold_by_drop(mav, dataset, out_dir):
    """
    drop X%를 적용했을 때 각 레이어에서 실제 잘리는 MAV threshold 값.
    → 레이어마다 threshold 절댓값이 달라도 괜찮은가?
    → 같은 %를 쓰면 레이어마다 어떤 뉴런까지 잘리는가?
    """
    layers   = sorted(mav.keys())
    drop_pcts = [10, 20, 30, 50, 70, 90]
    colors    = plt.cm.plasma(np.linspace(0.1, 0.9, len(drop_pcts)))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # 왼쪽: 레이어별 threshold 값 (drop% 별로)
    ax = axes[0]
    for dp, c in zip(drop_pcts, colors):
        thresholds = [np.percentile(mav[li], dp) for li in layers]
        ax.plot(layers, thresholds, "o-", color=c, linewidth=2,
                markersize=7, label=f"drop {dp}%")

    ax.set_xlabel("Layer Index", fontsize=12)
    ax.set_ylabel("MAV threshold (absolute value cut at drop X%)", fontsize=11)
    ax.set_title(f"Actual Cut Threshold per Layer at Various Drop%\n"
                 f"→ Same drop% means very different absolute MAV values across layers",
                 fontsize=11, fontweight="bold")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{li}" for li in layers], fontsize=8.5)
    ax.legend(fontsize=9)
    ax.grid(linestyle="--", alpha=0.4)

    # 오른쪽: normalized threshold (레이어 내 상대적 위치)
    ax2 = axes[1]
    for dp, c in zip(drop_pcts, colors):
        # 각 레이어에서 threshold가 그 레이어 max 대비 몇 %인지
        rel_thresholds = [
            np.percentile(mav[li], dp) / mav[li].max() * 100
            for li in layers]
        ax2.plot(layers, rel_thresholds, "o-", color=c, linewidth=2,
                 markersize=7, label=f"drop {dp}%")

    ax2.set_xlabel("Layer Index", fontsize=12)
    ax2.set_ylabel("Threshold / layer_max × 100 (%)", fontsize=11)
    ax2.set_title("Relative Threshold (vs layer max)\n"
                  "→ Shows how 'deep into the distribution' each cut goes",
                  fontsize=11, fontweight="bold")
    ax2.set_xticks(layers)
    ax2.set_xticklabels([f"L{li}" for li in layers], fontsize=8.5)
    ax2.legend(fontsize=9)
    ax2.grid(linestyle="--", alpha=0.4)

    fig.suptitle(f"Cut Threshold Analysis — {dataset.upper()}", fontsize=13,
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    path = os.path.join(out_dir, f"03_threshold_by_drop_{dataset}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 4: 각 레이어 분포를 drop% 기준으로 잘랐을 때 시각화 ─────────────────

def plot_cut_overlay_per_layer(mav, dataset, out_dir, target_drop=70):
    """
    drop=target_drop% 기준으로 각 레이어에서 어디까지 잘리는지
    분포 위에 색으로 표시. 레이어별 1개씩, 4×4 grid.
    파란색=제거, 주황색=유지.
    """
    layers = sorted(mav.keys())
    n = len(layers)
    ncols = 4
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.5, nrows * 3.5))
    axes_flat = axes.flatten()

    fig.suptitle(f"Neurons Cut at drop={target_drop}% per Layer — {dataset.upper()}\n"
                 f"Blue = dropped (bottom {target_drop}% MAV)  |  Orange = kept (top {100-target_drop}% MAV)",
                 fontsize=13, fontweight="bold", y=1.01)

    for idx, li in enumerate(layers):
        ax  = axes_flat[idx]
        arr = mav[li]

        thresh = np.percentile(arr, target_drop)
        dropped = arr[arr <= thresh]
        kept    = arr[arr >  thresh]

        # log scale bins
        all_log  = np.log10(np.clip(arr, 1e-6, None))
        bins     = np.linspace(all_log.min(), all_log.max(), 60)

        ax.hist(np.log10(np.clip(dropped, 1e-6, None)),
                bins=bins, color="#1E88E5", alpha=0.8, label=f"dropped ({len(dropped):,})")
        ax.hist(np.log10(np.clip(kept, 1e-6, None)),
                bins=bins, color="#FB8C00", alpha=0.8, label=f"kept ({len(kept):,})")

        ax.axvline(np.log10(max(thresh, 1e-6)), color="red",
                   linewidth=2, linestyle="--", label=f"cut={thresh:.4f}")

        # 분포 통계
        pct_zero = (arr < 0.01).mean() * 100
        ax.set_title(
            f"L{li}  |  cut@{thresh:.4f}  |  {pct_zero:.0f}% near-zero",
            fontsize=9, fontweight="bold")
        ax.set_xlabel("log₁₀(MAV)", fontsize=8)
        ax.set_ylabel("Count", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(linestyle="--", alpha=0.3)

        # dropped 뉴런 중 near-zero 비율
        if len(dropped) > 0:
            pct_nz_dropped = (dropped < 0.01).mean() * 100
            ax.text(0.02, 0.96,
                    f"dropped 중\n<0.01: {pct_nz_dropped:.0f}%",
                    transform=ax.transAxes, fontsize=7,
                    va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#E3F2FD", alpha=0.85))

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.tight_layout(h_pad=2.5, w_pad=2.0)
    path = os.path.join(out_dir, f"04_cut_overlay_drop{target_drop}_{dataset}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 5: 여러 drop% 기준을 한 레이어에서 비교 (representative layers) ───────

def plot_representative_layers(mav, dataset, out_dir):
    """
    대표 레이어(L0, L4, L8, L12, L15)에서 여러 drop% 기준을
    한눈에 비교. 어디서 자르는게 자연스러운지 보여줌.
    """
    layers  = sorted(mav.keys())
    n       = len(layers)
    rep_lys = [0, n//4, n//2, n*3//4, n-1]
    rep_lys = sorted(set(rep_lys) & set(layers))

    drop_pcts  = [30, 50, 70, 90]
    dp_colors  = ["#43A047", "#FDD835", "#FB8C00", "#E53935"]

    fig, axes = plt.subplots(len(rep_lys), 2,
                             figsize=(13, len(rep_lys) * 3.5))

    for row, li in enumerate(rep_lys):
        arr = mav[li]

        # 왼쪽: linear histogram with cut lines
        ax1 = axes[row][0]
        ax1.hist(arr, bins=100, color=LAYER_COLORS[li], alpha=0.75, edgecolor="none")
        for dp, c in zip(drop_pcts, dp_colors):
            t = np.percentile(arr, dp)
            ax1.axvline(t, color=c, linewidth=2, linestyle="--",
                        label=f"drop{dp}% → cut={t:.4f}")
        ax1.set_title(f"L{li} — Linear scale", fontsize=11, fontweight="bold")
        ax1.set_xlabel("MAV"); ax1.set_ylabel("Count")
        ax1.legend(fontsize=8); ax1.grid(linestyle="--", alpha=0.3)

        # 오른쪽: sorted curve (elbow)
        ax2 = axes[row][1]
        sorted_arr = np.sort(arr)
        xs = np.linspace(0, 100, len(sorted_arr))
        ax2.plot(xs, sorted_arr, color=LAYER_COLORS[li], linewidth=2.5)
        ax2.fill_between(xs, sorted_arr, alpha=0.15, color=LAYER_COLORS[li])

        for dp, c in zip(drop_pcts, dp_colors):
            t = np.percentile(arr, dp)
            ax2.axhline(t,  color=c, linewidth=1.5, linestyle=":",  alpha=0.8)
            ax2.axvline(dp, color=c, linewidth=1.5, linestyle="--", alpha=0.8,
                        label=f"drop{dp}%: cut={t:.4f}")

        ax2.set_title(f"L{li} — Sorted neuron curve (elbow)", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Neuron percentile (low MAV → high MAV)")
        ax2.set_ylabel("MAV")
        ax2.legend(fontsize=8); ax2.grid(linestyle="--", alpha=0.3)

        # 레이어 통계 annotation
        stats = (f"n={len(arr):,}  mean={arr.mean():.4f}  "
                 f"p50={np.percentile(arr,50):.4f}  "
                 f"max={arr.max():.3f}\n"
                 f"<0.01: {(arr<0.01).mean()*100:.1f}%  "
                 f"<0.1: {(arr<0.1).mean()*100:.1f}%")
        ax1.text(0.98, 0.98, stats, transform=ax1.transAxes,
                 fontsize=7.5, ha="right", va="top",
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    fig.suptitle(f"Representative Layer Deep-Dive — {dataset.upper()}\n"
                 f"Left: histogram with cut lines  |  Right: sorted curve (elbow = natural threshold)",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout(h_pad=3)
    path = os.path.join(out_dir, f"05_representative_layers_{dataset}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",    default="medmcqa",
                   choices=["medmcqa", "piqa", "lex_glue"])
    p.add_argument("--drop",       type=int, default=70,
                   help="cut overlay용 drop%% (기본 70)")
    p.add_argument("--out-dir",    default=None)
    args = p.parse_args()

    out_dir = args.out_dir or DEFAULT_OUT
    os.makedirs(out_dir, exist_ok=True)

    mav_path = find_mav_path(args.dataset)
    if mav_path is None:
        print("layer_mav.json not found.")
        return
    mav = load_mav(mav_path)
    print(f"[MAV] {args.dataset} ← {mav_path}")
    print(f"[Output] {out_dir}\n")

    saved = []

    p1 = plot_histogram_grid(mav, args.dataset, out_dir)
    saved.append(p1); print(f"  [1/5] {p1}")

    p2 = plot_sorted_mav_curves(mav, args.dataset, out_dir)
    saved.append(p2); print(f"  [2/5] {p2}")

    p3 = plot_threshold_by_drop(mav, args.dataset, out_dir)
    saved.append(p3); print(f"  [3/5] {p3}")

    p4 = plot_cut_overlay_per_layer(mav, args.dataset, out_dir, args.drop)
    saved.append(p4); print(f"  [4/5] {p4}")

    p5 = plot_representative_layers(mav, args.dataset, out_dir)
    saved.append(p5); print(f"  [5/5] {p5}")

    print(f"\nDone. {len(saved)} plot(s) → {out_dir}/")

    # 수치 요약
    print(f"\n=== 레이어별 주요 threshold 값 ({args.dataset}) ===")
    print(f"{'Layer':>6}  {'p30':>9}  {'p50':>9}  {'p70':>9}  {'p90':>9}  "
          f"{'max':>9}  {'p90/p10':>9}")
    for li in sorted(mav.keys()):
        arr = mav[li]
        p10, p30, p50, p70, p90 = [np.percentile(arr, q) for q in [10,30,50,70,90]]
        print(f"  L{li:2d}   {p30:9.5f}  {p50:9.5f}  {p70:9.5f}  {p90:9.5f}  "
              f"{arr.max():9.4f}  {p90/max(p10,1e-8):9.1f}x")


if __name__ == "__main__":
    main()
