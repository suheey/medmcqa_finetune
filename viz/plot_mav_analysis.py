"""
plot_mav_analysis.py — MLP MAV 분포 분석 시각화

저장된 layer_mav.json을 읽어 다음을 시각화:
  1. 레이어별 near-zero 뉴런 비율 (막대그래프)
  2. 레이어별 평균 MAV 추이 (선그래프)
  3. 대표 레이어들의 MAV 분포 (히스토그램)
  4. MAV 히트맵 (레이어 × 뉴런 분위수)
  5. 도메인 간 비교 (piqa vs medmcqa vs lex_glue)

사용법:
    python viz/plot_mav_analysis.py
    python viz/plot_mav_analysis.py --out-dir /tmp/mav_plots
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

RESULTS_BASE = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/output/elastic"
DEFAULT_OUT  = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/plots/mav_analysis"

DATASET_COLORS = {
    "medmcqa": "#E53935",
    "piqa":    "#1E88E5",
    "lex_glue":"#43A047",
}
DATASET_LABELS = {
    "medmcqa": "MedMCQA",
    "piqa":    "PIQA",
    "lex_glue":"LexGLUE",
}


# ── 데이터 로드 ────────────────────────────────────────────────────────────────

def find_mav_path(dataset, method="step_late", drop="drop5pct"):
    """가장 오래된 실험의 layer_mav.json을 반환 (어느 drop이든 MAV는 동일)"""
    pattern = f"{RESULTS_BASE}/method/{method}/{dataset}/{drop}*/activation_scores/layer_mav.json"
    files = sorted(glob.glob(pattern))
    if files:
        return files[0]
    # fallback: 다른 method
    for m in ["gaussian_3q", "median", "heuristic"]:
        pattern = f"{RESULTS_BASE}/method/{m}/{dataset}/*/activation_scores/layer_mav.json"
        files = sorted(glob.glob(pattern))
        if files:
            return files[0]
    return None


def load_mav(path):
    """layer_mav.json → {layer_idx(int): np.array}"""
    d = json.load(open(path))
    return {int(k): np.array(v, dtype=np.float32) for k, v in d.items()}


# ── Plot 1: 레이어별 near-zero 뉴런 비율 ─────────────────────────────────────

def plot_near_zero_ratio(mav_by_dataset, out_dir, threshold=0.01):
    fig, axes = plt.subplots(1, len(mav_by_dataset), figsize=(5.5 * len(mav_by_dataset), 4.5),
                             sharey=True)
    if len(mav_by_dataset) == 1:
        axes = [axes]

    for ax, (dataset, mav) in zip(axes, mav_by_dataset.items()):
        layers = sorted(mav.keys())
        ratios = [(mav[li] < threshold).mean() * 100 for li in layers]
        color  = DATASET_COLORS.get(dataset, "gray")

        bars = ax.bar(layers, ratios, color=color, alpha=0.85, edgecolor="white", linewidth=0.5)

        # 값 레이블 (>1%만)
        for bar, r in zip(bars, ratios):
            if r > 1:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                        f"{r:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

        ax.set_title(DATASET_LABELS.get(dataset, dataset), fontsize=13, fontweight="bold")
        ax.set_xlabel("Layer Index", fontsize=11)
        ax.set_ylabel("Near-zero neurons (%)", fontsize=11)
        ax.set_xticks(layers)
        ax.set_ylim(0, 100)
        ax.axhline(50, color="gray", linestyle="--", linewidth=1, alpha=0.5, label="50%")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(f"Proportion of Near-Zero MLP Neurons (MAV < {threshold})\nper Layer after Domain Fine-Tuning",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = os.path.join(out_dir, "01_near_zero_ratio_per_layer.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 2: 레이어별 평균 MAV 추이 ────────────────────────────────────────────

def plot_mean_mav_trend(mav_by_dataset, out_dir):
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for dataset, mav in mav_by_dataset.items():
        layers   = sorted(mav.keys())
        means    = [mav[li].mean() for li in layers]
        medians  = [np.median(mav[li]) for li in layers]
        color    = DATASET_COLORS.get(dataset, "gray")
        label    = DATASET_LABELS.get(dataset, dataset)

        ax.plot(layers, means,   "o-",  color=color, linewidth=2.5,
                markersize=7, label=f"{label} (mean)")
        ax.plot(layers, medians, "s--", color=color, linewidth=1.5,
                markersize=5, alpha=0.6, label=f"{label} (median)")

    ax.set_xlabel("Layer Index", fontsize=12)
    ax.set_ylabel("MAV Score", fontsize=12)
    ax.set_title("Mean & Median MLP Activation (MAV) per Layer\n"
                 "→ Later layers are more active (domain knowledge)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(linestyle="--", alpha=0.4)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # 화살표: early → late 증가 추세 표시
    ax.annotate("", xy=(14, 0.085), xytext=(1, 0.015),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.5))
    ax.text(7, 0.055, "Activation increases\nwith depth", fontsize=9,
            ha="center", color="black", style="italic")

    fig.tight_layout()
    path = os.path.join(out_dir, "02_mean_mav_per_layer.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 3: 대표 레이어 MAV 분포 히스토그램 ────────────────────────────────────

def plot_mav_histograms(mav_by_dataset, out_dir):
    # medmcqa 기준으로 early/mid/late 대표 레이어 선택
    ref_ds  = "medmcqa" if "medmcqa" in mav_by_dataset else list(mav_by_dataset.keys())[0]
    mav_ref = mav_by_dataset[ref_ds]
    n_layers = max(mav_ref.keys()) + 1
    rep_layers = [0, n_layers // 4, n_layers // 2, n_layers * 3 // 4, n_layers - 1]
    rep_layers = [li for li in rep_layers if li in mav_ref]

    fig, axes = plt.subplots(1, len(rep_layers), figsize=(3.5 * len(rep_layers), 4), sharey=False)
    if len(rep_layers) == 1:
        axes = [axes]

    for ax, li in zip(axes, rep_layers):
        for dataset, mav in mav_by_dataset.items():
            if li not in mav:
                continue
            arr   = mav[li]
            color = DATASET_COLORS.get(dataset, "gray")
            label = DATASET_LABELS.get(dataset, dataset)
            # log scale로 분포 보기 (0 근처에 매우 많음)
            clipped = np.clip(arr, 1e-6, None)
            ax.hist(np.log10(clipped), bins=50, alpha=0.6, color=color, label=label, density=True)

        pct_zero = (mav_ref[li] < 0.01).mean() * 100
        position_tag = "Early" if li < n_layers * 0.3 else ("Late" if li >= n_layers * 0.7 else "Mid")
        ax.set_title(f"L{li} ({position_tag})\n{pct_zero:.0f}% < 0.01", fontsize=11, fontweight="bold")
        ax.set_xlabel("log₁₀(MAV)", fontsize=10)
        ax.axvline(np.log10(0.01), color="red", linestyle="--", linewidth=1.5,
                   label="threshold\n(0.01)")
        ax.legend(fontsize=8)
        ax.grid(linestyle="--", alpha=0.3)

    axes[0].set_ylabel("Density", fontsize=11)
    fig.suptitle("MAV Distribution per Layer (log scale)\n"
                 "Red dashed = near-zero threshold (0.01)",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = os.path.join(out_dir, "03_mav_histogram_by_layer.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 4: MAV 히트맵 (레이어 × 분위수 구간) ─────────────────────────────────

def plot_mav_heatmap(mav_by_dataset, out_dir):
    """
    rows = layer, cols = neuron percentile buckets (0-10%, 10-20%, ...)
    cell = mean MAV in that bucket
    """
    n_buckets = 10
    paths = []

    for dataset, mav in mav_by_dataset.items():
        layers  = sorted(mav.keys())
        heatmap = np.zeros((len(layers), n_buckets))

        for row, li in enumerate(layers):
            arr    = mav[li]
            sorted_arr = np.sort(arr)
            bucket_size = len(sorted_arr) // n_buckets
            for b in range(n_buckets):
                start = b * bucket_size
                end   = (b + 1) * bucket_size if b < n_buckets - 1 else len(sorted_arr)
                heatmap[row, b] = sorted_arr[start:end].mean()

        fig, ax = plt.subplots(figsize=(10, 5))
        im = ax.imshow(heatmap, aspect="auto", cmap="YlOrRd")
        plt.colorbar(im, ax=ax, label="Mean MAV")

        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels([f"L{li}" for li in layers], fontsize=9)
        ax.set_xticks(range(n_buckets))
        ax.set_xticklabels([f"{b*10}–{(b+1)*10}%" for b in range(n_buckets)],
                           rotation=35, ha="right", fontsize=9)
        ax.set_xlabel("Neuron Percentile Bucket (sorted by MAV)", fontsize=11)
        ax.set_ylabel("Layer", fontsize=11)
        ax.set_title(f"{DATASET_LABELS.get(dataset, dataset)} — MAV Heatmap\n"
                     f"(rows=layers, cols=neuron percentile buckets, color=mean MAV)\n"
                     f"Bottom-left corner = low MAV neurons in early layers → safe to prune",
                     fontsize=11, fontweight="bold")

        # 각 셀에 값 표시 (작은 폰트)
        for row in range(len(layers)):
            for col in range(n_buckets):
                v = heatmap[row, col]
                ax.text(col, row, f"{v:.3f}", ha="center", va="center",
                        fontsize=6.5, color="black" if v < heatmap.max() * 0.6 else "white")

        fig.tight_layout()
        path = os.path.join(out_dir, f"04_mav_heatmap_{dataset}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    return paths


# ── Plot 5: 도메인 간 레이어별 near-zero 비율 비교 (단일 그래프) ──────────────

def plot_domain_comparison(mav_by_dataset, out_dir, threshold=0.01):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: near-zero ratio
    ax = axes[0]
    for dataset, mav in mav_by_dataset.items():
        layers = sorted(mav.keys())
        ratios = [(mav[li] < threshold).mean() * 100 for li in layers]
        color  = DATASET_COLORS.get(dataset, "gray")
        ax.plot(layers, ratios, "o-", color=color, linewidth=2.5, markersize=7,
                label=DATASET_LABELS.get(dataset, dataset))

    ax.set_xlabel("Layer Index", fontsize=12)
    ax.set_ylabel(f"Neurons with MAV < {threshold} (%)", fontsize=12)
    ax.set_title("Near-Zero Neuron Ratio by Layer & Domain\n"
                 "→ Early layers have many dormant neurons regardless of domain",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(linestyle="--", alpha=0.4)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.set_ylim(-5, 100)

    # 주요 포인트 annotation
    ax.annotate("L0: 85% near-zero\n(safe to prune heavily)",
                xy=(0, 85), xytext=(3, 75),
                fontsize=8.5, color="#E53935",
                arrowprops=dict(arrowstyle="->", color="#E53935", lw=1.2))

    # Right: mean MAV (domain 비교)
    ax = axes[1]
    for dataset, mav in mav_by_dataset.items():
        layers = sorted(mav.keys())
        means  = [mav[li].mean() for li in layers]
        color  = DATASET_COLORS.get(dataset, "gray")
        ax.plot(layers, means, "o-", color=color, linewidth=2.5, markersize=7,
                label=DATASET_LABELS.get(dataset, dataset))

    ax.set_xlabel("Layer Index", fontsize=12)
    ax.set_ylabel("Mean MAV Score", fontsize=12)
    ax.set_title("Mean Layer Activation by Domain\n"
                 "→ Later layers consistently more active (domain knowledge stored here)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(linestyle="--", alpha=0.4)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    ax.annotate("~10× increase\nearly → late",
                xy=(14.5, 0.085), xytext=(8, 0.075),
                fontsize=9,
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2))

    fig.suptitle("MLP Neuron Activation Analysis after Domain Fine-Tuning\n"
                 "(Llama-3.2-1B, measured on domain calibration data)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = os.path.join(out_dir, "05_domain_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir",  default=None)
    p.add_argument("--datasets", nargs="+", default=["medmcqa", "piqa", "lex_glue"])
    p.add_argument("--method",   default="step_late")
    p.add_argument("--threshold", type=float, default=0.01,
                   help="near-zero 판단 임계값 (기본 0.01)")
    args = p.parse_args()

    out_dir = args.out_dir or DEFAULT_OUT
    os.makedirs(out_dir, exist_ok=True)

    # 데이터 로드
    mav_by_dataset = {}
    for ds in args.datasets:
        path = find_mav_path(ds, method=args.method)
        if path is None:
            print(f"  [SKIP] {ds}: layer_mav.json not found")
            continue
        mav_by_dataset[ds] = load_mav(path)
        layers = sorted(mav_by_dataset[ds].keys())
        print(f"  [OK] {ds}: {len(layers)} layers, path={path}")

    if not mav_by_dataset:
        print("No data found.")
        return

    print(f"\n[Output] {out_dir}\n")

    saved = []

    p1 = plot_near_zero_ratio(mav_by_dataset, out_dir, args.threshold)
    saved.append(p1); print(f"  [1/5] {p1}")

    p2 = plot_mean_mav_trend(mav_by_dataset, out_dir)
    saved.append(p2); print(f"  [2/5] {p2}")

    p3 = plot_mav_histograms(mav_by_dataset, out_dir)
    saved.append(p3); print(f"  [3/5] {p3}")

    p4s = plot_mav_heatmap(mav_by_dataset, out_dir)
    saved.extend(p4s)
    for p in p4s:
        print(f"  [4/5] {p}")

    p5 = plot_domain_comparison(mav_by_dataset, out_dir, args.threshold)
    saved.append(p5); print(f"  [5/5] {p5}")

    print(f"\nDone. {len(saved)} plot(s) → {out_dir}/")

    # 간단한 수치 요약 출력
    print("\n=== 수치 요약 (medmcqa 기준) ===")
    if "medmcqa" in mav_by_dataset:
        mav = mav_by_dataset["medmcqa"]
        layers = sorted(mav.keys())
        print(f"{'Layer':>6}  {'mean MAV':>10}  {'median MAV':>11}  {'<0.01(%)':>9}")
        for li in layers:
            arr = mav[li]
            print(f"  L{li:2d}   {arr.mean():10.5f}  {np.median(arr):11.5f}  {(arr<0.01).mean()*100:8.1f}%")


if __name__ == "__main__":
    main()
