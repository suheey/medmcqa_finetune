"""
plot_mav_normalized.py — Layer-normalized MAV 분포 분석

Raw MAV의 cross-layer scale 편향을 제거하고
각 레이어 내부에서의 상대적 뉴런 중요도 분포를 시각화.

정규화 방법:
  1. Min-Max (within-layer): [0, 1] 스케일
  2. Z-score (within-layer): mean=0, std=1
  3. Rank (within-layer): [0, 1] percentile rank

비교:
  - Raw vs Normalized 분포가 얼마나 다른가
  - Normalized 후에도 레이어 간 분포 형태(skewness)가 다른가
  - D1 결정에 normalized layer-level 통계를 쓰면 어떻게 달라지는가

사용법:
    python viz/plot_mav_normalized.py
    python viz/plot_mav_normalized.py --dataset medmcqa --drop 70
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
from scipy import stats as scipy_stats

RESULTS_BASE = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/output/elastic"
DEFAULT_OUT  = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/plots/mav_normalized"

LAYER_COLORS = plt.cm.coolwarm(np.linspace(0, 1, 16))
DATASET_COLORS = {"medmcqa": "#E53935", "piqa": "#1E88E5", "lex_glue": "#43A047"}


# ── 로드 ──────────────────────────────────────────────────────────────────────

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


def normalize(mav, method="minmax"):
    """
    method:
      raw     : 그대로
      minmax  : (x - min) / (max - min)  → [0, 1]
      zscore  : (x - mean) / std         → mean=0, std=1
      rank    : percentile rank           → [0, 1]
      log     : log10(x) (raw log scale)
    """
    out = {}
    for li, arr in mav.items():
        if method == "raw":
            out[li] = arr.copy()
        elif method == "minmax":
            lo, hi = arr.min(), arr.max()
            out[li] = (arr - lo) / (hi - lo + 1e-10)
        elif method == "zscore":
            out[li] = (arr - arr.mean()) / (arr.std() + 1e-10)
        elif method == "rank":
            out[li] = scipy_stats.rankdata(arr) / len(arr)
        elif method == "log":
            out[li] = np.log10(np.clip(arr, 1e-6, None))
    return out


# ── Plot 1: Raw vs Normalized violin 나란히 ────────────────────────────────────

def plot_raw_vs_normalized(mav, dataset, out_dir):
    methods = [
        ("raw",    "Raw MAV",              "레이어 간 scale 편향 있음"),
        ("minmax", "Min-Max Normalized",   "각 레이어 [0,1] → within-layer 상대 위치"),
        ("zscore", "Z-score Normalized",   "각 레이어 mean=0,std=1 → 분포 형태 비교"),
        ("rank",   "Rank (Percentile)",    "각 레이어 내 순위 → 가장 공정한 비교"),
    ]

    fig, axes = plt.subplots(4, 1, figsize=(15, 18))
    layers = sorted(mav.keys())

    for ax, (norm_method, title, subtitle) in zip(axes, methods):
        normed = normalize(mav, norm_method)
        data   = [normed[li] for li in layers]

        parts = ax.violinplot(data, positions=layers, widths=0.7,
                              showmedians=True, showextrema=False)
        for pc, li in zip(parts["bodies"], layers):
            pc.set_facecolor(LAYER_COLORS[li])
            pc.set_alpha(0.75)
        parts["cmedians"].set_color("white")
        parts["cmedians"].set_linewidth(2)

        ax.set_xticks(layers)
        ax.set_xticklabels([f"L{li}" for li in layers], fontsize=9)
        ax.set_title(f"{title}  —  {subtitle}", fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        # 방법별 추가 표시
        if norm_method == "raw":
            ax.set_ylabel("MAV (absolute)", fontsize=10)
            ax.annotate("← scale bias: early layers\nlook uniformly low",
                        xy=(1, normed[1].mean()), xytext=(4, normed[1].mean() * 3),
                        fontsize=8.5, color="blue",
                        arrowprops=dict(arrowstyle="->", color="blue", lw=1))
        elif norm_method == "minmax":
            ax.set_ylabel("[0, 1]", fontsize=10)
            ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.5)
        elif norm_method == "zscore":
            ax.set_ylabel("z-score", fontsize=10)
            ax.axhline(0, color="gray", linestyle="--", linewidth=1, alpha=0.5, label="mean")
            ax.axhline(1, color="orange", linestyle=":", linewidth=1, alpha=0.5, label="+1σ")
            ax.axhline(-1, color="orange", linestyle=":", linewidth=1, alpha=0.5, label="-1σ")
            ax.legend(fontsize=8, loc="upper left")
        elif norm_method == "rank":
            ax.set_ylabel("Percentile rank", fontsize=10)
            ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.5, label="median")
            ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(f"Raw vs Normalized MAV Distribution per Layer — {dataset.upper()}\n"
                 f"(each violin = 8,192 neurons; colormap: blue=early, red=late)",
                 fontsize=13, fontweight="bold", y=1.005)
    fig.tight_layout(h_pad=3)
    path = os.path.join(out_dir, f"01_raw_vs_normalized_{dataset}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 2: Normalized 후 레이어별 분포 형태 비교 (skewness, tail) ─────────────

def plot_distribution_shape(mav, dataset, out_dir):
    """
    정규화 후에도 레이어마다 분포 형태(skewness)가 다른가?
    → 형태가 다르다 = 레이어마다 뉴런의 역할 다양성이 다름
    """
    layers = sorted(mav.keys())
    normed = normalize(mav, "minmax")

    skewness  = [scipy_stats.skew(normed[li]) for li in layers]
    kurtosis  = [scipy_stats.kurtosis(normed[li]) for li in layers]
    pct_low   = [(normed[li] < 0.2).mean() * 100 for li in layers]   # 하위 20% 비율
    pct_high  = [(normed[li] > 0.8).mean() * 100 for li in layers]   # 상위 20% 비율

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Skewness
    ax = axes[0][0]
    bars = ax.bar(layers, skewness, color=LAYER_COLORS, alpha=0.85, edgecolor="white")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Skewness (min-max normalized)\n>0: right-skewed (many low, few high)\n<0: left-skewed",
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("Layer"); ax.set_ylabel("Skewness")
    ax.set_xticks(layers); ax.set_xticklabels([f"L{li}" for li in layers], fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # Kurtosis
    ax = axes[0][1]
    ax.bar(layers, kurtosis, color=LAYER_COLORS, alpha=0.85, edgecolor="white")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Kurtosis (excess)\n>0: heavy tails / peaked\n<0: light tails / flat",
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("Layer"); ax.set_ylabel("Excess Kurtosis")
    ax.set_xticks(layers); ax.set_xticklabels([f"L{li}" for li in layers], fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # 하위 20% vs 상위 20% 비율
    ax = axes[1][0]
    w = 0.35
    xs = np.array(layers)
    ax.bar(xs - w/2, pct_low,  width=w, color="#1E88E5", alpha=0.8, label="Bottom 20% (low MAV)")
    ax.bar(xs + w/2, pct_high, width=w, color="#E53935", alpha=0.8, label="Top 20% (high MAV)")
    ax.axhline(20, color="gray", linestyle="--", linewidth=1, alpha=0.6, label="Uniform baseline (20%)")
    ax.set_title("Proportion of neurons in bottom/top 20% (normalized)\n"
                 "If uniform → both bars at 20%",
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("Layer"); ax.set_ylabel("% of neurons")
    ax.set_xticks(layers); ax.set_xticklabels([f"L{li}" for li in layers], fontsize=8)
    ax.legend(fontsize=9); ax.grid(axis="y", linestyle="--", alpha=0.3)

    # p90/p10 ratio (within-layer 뉴런 간 격차)
    ax = axes[1][1]
    raw_layers = sorted(mav.keys())
    ratios = []
    for li in raw_layers:
        arr = mav[li]
        p10 = np.percentile(arr, 10)
        p90 = np.percentile(arr, 90)
        ratios.append(p90 / (p10 + 1e-8))
    ax.plot(layers, ratios, "o-", color="#7B1FA2", linewidth=2.5, markersize=7)
    ax.fill_between(layers, ratios, alpha=0.15, color="#7B1FA2")
    ax.set_title("p90/p10 ratio (raw MAV, within-layer)\n"
                 "= how spread out neurons are inside each layer",
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("Layer"); ax.set_ylabel("p90 / p10")
    ax.set_xticks(layers); ax.set_xticklabels([f"L{li}" for li in layers], fontsize=8)
    ax.grid(linestyle="--", alpha=0.3)
    for li, r in zip(layers, ratios):
        ax.text(li, r + 0.05, f"{r:.1f}x", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle(f"Distribution Shape per Layer after Normalization — {dataset.upper()}\n"
                 f"(min-max normalized within each layer independently)",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = os.path.join(out_dir, f"02_distribution_shape_{dataset}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 3: Normalized layer-level 통계로 D1 예산 재계산 ──────────────────────

def plot_normalized_d1_budget(mav, dataset, drop_pct, out_dir):
    """
    Raw MAV 기반 D1 vs Normalized 기반 D1 비교.

    Normalized 지표들:
      - skewness: right-skewed(양수) 레이어 = 대부분 낮고 소수만 높음 → 더 잘라도 됨
      - p90/p10:  격차 클수록 상위-하위 구분 명확 → pruning 여지 있음
      - CV(std/mean): 변동 계수 높을수록 뉴런 간 불균형 → 선택적 pruning 효과 큼
    """
    layers = sorted(mav.keys())

    # --- 각 지표 계산 ---
    raw_mean   = np.array([mav[li].mean() for li in layers])
    skewness   = np.array([scipy_stats.skew(mav[li]) for li in layers])
    p90p10     = np.array([np.percentile(mav[li], 90) / (np.percentile(mav[li], 10) + 1e-8)
                           for li in layers])
    cv         = np.array([mav[li].std() / (mav[li].mean() + 1e-8) for li in layers])

    def to_drop_budget(signal, drop_pct, invert=False):
        """signal → [0.01, 0.99] drop budget. invert=True: 높을수록 많이 자름."""
        s = signal.copy().astype(float)
        s_min, s_max = s.min(), s.max()
        norm = (s - s_min) / (s_max - s_min + 1e-10)  # [0, 1]
        if not invert:
            norm = 1.0 - norm  # 낮을수록 더 자름
        weight = 0.3 + 2.7 * norm   # [0.3, 3.0]
        weight /= weight.mean()      # mean=1 정규화
        drops = np.clip(drop_pct * weight, 0, 99)
        return drops

    # raw mean MAV → 낮을수록 많이 자름 (naive 방법)
    raw_drops      = to_drop_budget(raw_mean,  drop_pct, invert=False)
    # skewness → 높을수록(right-skewed) 많이 잘라도 됨
    skew_drops     = to_drop_budget(skewness,  drop_pct, invert=True)
    # p90/p10 → 높을수록 격차 명확 → 더 잘라도 됨
    ratio_drops    = to_drop_budget(p90p10,    drop_pct, invert=True)
    # CV → 높을수록 불균형 → 더 잘라도 됨
    cv_drops       = to_drop_budget(cv,        drop_pct, invert=True)

    # gaussian_3q 실제 결과 (비교용)
    import re
    g3q_drops = None
    for ds in [dataset, "piqa", "medmcqa"]:
        pat = f"{RESULTS_BASE}/method/gaussian_3q/{ds}/drop{drop_pct}pct*/pruning_report.json"
        files = sorted(glob.glob(pat))
        if files:
            d = json.load(open(files[0]))
            if "layers" in d:
                g3q_drops = np.array([
                    100 - d["layers"][str(li)]["keep_ratio_pct"]
                    for li in layers])
                break

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    configs = [
        (axes[0][0], raw_drops,   "#43A047", "Naive: Raw mean MAV\n(낮을수록 더 자름 → scale bias)"),
        (axes[0][1], skew_drops,  "#1E88E5", "Skewness-based\n(right-skewed layer 더 자름)"),
        (axes[0][2], ratio_drops, "#FB8C00", "p90/p10 ratio-based\n(격차 클수록 더 자름)"),
        (axes[1][0], cv_drops,    "#8E24AA", "CV(std/mean)-based\n(변동 클수록 더 자름)"),
    ]

    for ax, drops, color, title in configs:
        ax.bar(layers, drops, color=color, alpha=0.8, edgecolor="white")
        if g3q_drops is not None:
            ax.plot(layers, g3q_drops, "o--", color="red", linewidth=1.8,
                    markersize=5, alpha=0.7, label="gaussian_3q (best)")
        ax.axhline(drop_pct, color="black", linestyle=":", linewidth=1.2, alpha=0.5)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, 105)
        ax.set_xticks(layers); ax.set_xticklabels([f"L{li}" for li in layers], fontsize=7.5)
        ax.set_ylabel("Drop %"); ax.grid(axis="y", linestyle="--", alpha=0.3)
        if g3q_drops is not None:
            ax.legend(fontsize=8)

    # 오른쪽 하단: 4개 지표 한눈에 비교 (line plot)
    ax = axes[1][1]
    ax.plot(layers, raw_drops,   "o-",  color="#43A047", linewidth=2, markersize=5,
            label="raw MAV (naive)")
    ax.plot(layers, skew_drops,  "s--", color="#1E88E5", linewidth=1.8, markersize=5,
            label="skewness")
    ax.plot(layers, ratio_drops, "^-.", color="#FB8C00", linewidth=1.8, markersize=5,
            label="p90/p10")
    ax.plot(layers, cv_drops,    "D:",  color="#8E24AA", linewidth=1.8, markersize=5,
            label="CV")
    if g3q_drops is not None:
        ax.plot(layers, g3q_drops, "o-", color="red", linewidth=2.5, markersize=6,
                label="gaussian_3q (best)", zorder=5)
    ax.axhline(drop_pct, color="black", linestyle=":", linewidth=1, alpha=0.4)
    ax.set_title("All Normalized Metrics vs gaussian_3q\n(비교 overlay)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_xticks(layers); ax.set_xticklabels([f"L{li}" for li in layers], fontsize=7.5)
    ax.set_ylabel("Drop %"); ax.legend(fontsize=7.5); ax.grid(linestyle="--", alpha=0.3)

    # 오른쪽 하단: 수치 표 (heatmap)
    ax = axes[1][2]
    table_data = np.array([raw_drops, skew_drops, ratio_drops, cv_drops,
                           g3q_drops if g3q_drops is not None else np.zeros(len(layers))])
    im = ax.imshow(table_data, aspect="auto", cmap="YlOrRd", vmin=0, vmax=100)
    ax.set_yticks(range(5))
    ax.set_yticklabels(["Raw MAV", "Skewness", "p90/p10", "CV", "gaussian_3q"], fontsize=9)
    ax.set_xticks(layers); ax.set_xticklabels([f"L{li}" for li in layers], fontsize=7.5)
    for i in range(5):
        for j in range(len(layers)):
            ax.text(j, i, f"{table_data[i,j]:.0f}", ha="center", va="center",
                    fontsize=6.5, color="black" if table_data[i,j] < 60 else "white")
    plt.colorbar(im, ax=ax, label="Drop %", fraction=0.04)
    ax.set_title("Drop Budget Heatmap\n(row=method, col=layer)", fontsize=9.5, fontweight="bold")

    fig.suptitle(
        f"D1 Layer Budget: Normalized Metrics vs Raw MAV — {dataset.upper()}, drop={drop_pct}%\n"
        f"Key question: which normalized metric best predicts the 'right' layer budget (≈ gaussian_3q)?",
        fontsize=11, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    path = os.path.join(out_dir, f"03_normalized_d1_budget_{dataset}_drop{drop_pct}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 4: 3개 도메인 normalized 분포 비교 ────────────────────────────────────

def plot_domain_normalized_compare(datasets_mav, out_dir):
    """
    정규화 후 도메인 간 비교:
    → 도메인이 달라도 레이어별 normalized 분포 형태가 비슷한가?
    → 비슷하다면 pruning 전략을 도메인 무관하게 공유할 수 있음
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    metrics = ["skewness", "p90/p10", "CV"]

    for ax, metric in zip(axes, metrics):
        for dataset, mav in datasets_mav.items():
            layers = sorted(mav.keys())
            color  = DATASET_COLORS.get(dataset, "gray")
            label  = dataset.upper()

            if metric == "skewness":
                vals = [scipy_stats.skew(mav[li]) for li in layers]
            elif metric == "p90/p10":
                vals = [np.percentile(mav[li], 90) / (np.percentile(mav[li], 10) + 1e-8)
                        for li in layers]
            elif metric == "CV":
                vals = [mav[li].std() / (mav[li].mean() + 1e-8) for li in layers]

            ax.plot(layers, vals, "o-", color=color, linewidth=2.5,
                    markersize=7, label=label)

        ax.set_title(f"{metric} per Layer\n(within-layer normalized metric)",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("Layer Index"); ax.set_ylabel(metric)
        ax.set_xticks(sorted(list(datasets_mav.values())[0].keys()))
        ax.legend(fontsize=10); ax.grid(linestyle="--", alpha=0.4)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    fig.suptitle("Normalized Metrics Across Domains\n"
                 "→ If curves overlap: domain-agnostic pruning strategy is valid",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = os.path.join(out_dir, "04_domain_normalized_compare.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",  default="medmcqa")
    p.add_argument("--drop",     type=int, default=70)
    p.add_argument("--out-dir",  default=None)
    p.add_argument("--datasets", nargs="+", default=["medmcqa", "piqa", "lex_glue"])
    args = p.parse_args()

    out_dir = args.out_dir or DEFAULT_OUT
    os.makedirs(out_dir, exist_ok=True)

    # 단일 dataset 분석
    mav_path = find_mav_path(args.dataset)
    if mav_path is None:
        print("layer_mav.json not found.")
        return
    mav = load_mav(mav_path)
    print(f"[MAV] {args.dataset} ← {mav_path}")
    print(f"[Output] {out_dir}\n")

    saved = []

    p1 = plot_raw_vs_normalized(mav, args.dataset, out_dir)
    saved.append(p1); print(f"  [1/4] {p1}")

    p2 = plot_distribution_shape(mav, args.dataset, out_dir)
    saved.append(p2); print(f"  [2/4] {p2}")

    p3 = plot_normalized_d1_budget(mav, args.dataset, args.drop, out_dir)
    saved.append(p3); print(f"  [3/4] {p3}")

    # 도메인 비교
    datasets_mav = {}
    for ds in args.datasets:
        path = find_mav_path(ds)
        if path:
            datasets_mav[ds] = load_mav(path)
            print(f"  [domain] {ds} ← {path}")

    p4 = plot_domain_normalized_compare(datasets_mav, out_dir)
    saved.append(p4); print(f"  [4/4] {p4}")

    print(f"\nDone. {len(saved)} plot(s) → {out_dir}/")

    # 수치 요약
    print(f"\n=== Normalized 통계 요약 ({args.dataset}) ===")
    print(f"{'Layer':>6}  {'skewness':>10}  {'p90/p10':>9}  {'CV':>8}  해석")
    for li in sorted(mav.keys()):
        arr  = mav[li]
        sk   = scipy_stats.skew(arr)
        rat  = np.percentile(arr, 90) / (np.percentile(arr, 10) + 1e-8)
        cv   = arr.std() / arr.mean()
        note = ""
        if sk > 5:   note += "heavily right-skewed "
        if rat > 3:  note += "high spread "
        if cv > 1.0: note += "high variability"
        print(f"  L{li:2d}   {sk:10.2f}  {rat:9.1f}x  {cv:8.3f}  {note}")


if __name__ == "__main__":
    main()
