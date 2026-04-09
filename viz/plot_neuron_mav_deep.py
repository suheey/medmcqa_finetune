"""
plot_neuron_mav_deep.py — 레이어 내 뉴런 단위 MAV 분포 분석

핵심 질문:
  "MAV가 낮은 뉴런을 제거하는 것이 맞다면,
   왜 MAV가 낮은 early layer를 많이 제거하는 게 아니라
   MAV가 높은 mid-late layer를 많이 제거하는 게 실험적으로 더 나을까?"

시각화:
  1. 레이어별 뉴런 MAV 분포 (violin + box) — 각 레이어 내 heterogeneity
  2. 레이어별 "MAV 하위 X% 뉴런" 누적 분포 — 실제 제거 대상 분포
  3. Naive(MAV-layer-budget) vs 실제 방법 비교 — drop budget 차이
  4. 각 레이어에서 실제 제거된 뉴런의 MAV 분포 — 무엇을 잘랐는가
  5. 핵심 contradiction plot — "early low-MAV ≠ safe to prune more"

사용법:
    python viz/plot_neuron_mav_deep.py
    python viz/plot_neuron_mav_deep.py --dataset medmcqa --drop 70
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

RESULTS_BASE = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/output/elastic"
DEFAULT_OUT  = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/plots/neuron_mav_deep"

LAYER_COLORS = plt.cm.coolwarm(np.linspace(0, 1, 16))  # early=blue, late=red

METHOD_STYLES = {
    "gaussian_3q": dict(color="#E53935", lw=2.5, ls="-",  label="gaussian_3q (best)"),
    "step_late":   dict(color="#FB8C00", lw=2.0, ls="--", label="step_late"),
    "gaussian_end":dict(color="#8E24AA", lw=1.8, ls="-.", label="gaussian_end"),
    "sigmoid_mono":dict(color="#1E88E5", lw=1.8, ls=":",  label="sigmoid_mono"),
    "naive_mav":   dict(color="#43A047", lw=2.0, ls="--", label="naive (follow MAV ranking)"),
}


# ── 데이터 로드 ────────────────────────────────────────────────────────────────

def find_mav_path(dataset, method="step_late", drop_hint="drop5pct"):
    for m in [method, "step_late", "gaussian_3q"]:
        pattern = f"{RESULTS_BASE}/method/{m}/{dataset}/{drop_hint}*/activation_scores/layer_mav.json"
        files = sorted(glob.glob(pattern))
        if files:
            return files[0]
    return None


def load_mav(path):
    d = json.load(open(path))
    return {int(k): np.array(v, dtype=np.float32) for k, v in d.items()}


def find_report(method, dataset, drop_pct):
    for dp in [f"drop{drop_pct}pct", f"drop{drop_pct-10}pct", f"drop{drop_pct+10}pct"]:
        pattern = f"{RESULTS_BASE}/method/{method}/{dataset}/{dp}*/pruning_report.json"
        files = sorted(glob.glob(pattern))
        if files:
            d = json.load(open(files[0]))
            if "layers" in d and len(d["layers"]) > 0:
                return d
    return None


def get_layer_keeps(report):
    layers = report["layers"]
    n = len(layers)
    return [layers[str(li)]["keep_ratio_pct"] / 100.0 for li in range(n)]


# ── 나이브 MAV 기반 레이어 예산 계산 ──────────────────────────────────────────

def naive_mav_layer_budget(mav, global_drop_pct):
    """
    "naive" 접근: 레이어 평균 MAV가 낮을수록 더 많이 제거.
    (= MAV만 보면 early layer를 더 많이 잘라야 한다는 결론)
    """
    layers = sorted(mav.keys())
    means  = np.array([mav[li].mean() for li in layers])

    # 평균 MAV 낮을수록 더 많이 drop → weight ∝ 1/mean
    inv = 1.0 / (means + 1e-8)
    norm_inv = inv / inv.mean()  # mean=1로 정규화

    keeps = []
    for w in norm_inv:
        layer_drop = min(global_drop_pct * w, 99.0)
        keeps.append(max(1.0 - layer_drop / 100.0, 0.01))
    return keeps


# ── Plot 1: 레이어별 뉴런 MAV 분포 (violin) ───────────────────────────────────

def plot_violin_per_layer(mav, dataset, out_dir):
    layers = sorted(mav.keys())
    data   = [mav[li] for li in layers]

    fig, axes = plt.subplots(2, 1, figsize=(14, 10),
                             gridspec_kw={"height_ratios": [3, 1.5]})

    # --- Top: violin plot (log scale) ---
    ax = axes[0]
    log_data = [np.log10(np.clip(mav[li], 1e-6, None)) for li in layers]

    parts = ax.violinplot(log_data, positions=layers, widths=0.7,
                          showmedians=True, showextrema=False)
    for i, (pc, li) in enumerate(zip(parts["bodies"], layers)):
        pc.set_facecolor(LAYER_COLORS[li])
        pc.set_alpha(0.75)
    parts["cmedians"].set_color("white")
    parts["cmedians"].set_linewidth(2)

    # threshold line
    ax.axhline(np.log10(0.01), color="red", linestyle="--", linewidth=1.8,
               label="Near-zero threshold (0.01)")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{li}" for li in layers], fontsize=9)
    ax.set_ylabel("log₁₀(MAV)", fontsize=12)
    ax.set_title(f"Per-Layer Neuron MAV Distribution — {dataset.upper()}\n"
                 f"(each violin = 8,192 neurons in that layer)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # 각 레이어 near-zero % 표시
    for li in layers:
        pz = (mav[li] < 0.01).mean() * 100
        if pz > 0.5:
            ax.text(li, np.log10(0.01) - 0.25, f"{pz:.0f}%",
                    ha="center", va="top", fontsize=7.5, color="red", fontweight="bold")

    # colorbar (early → late)
    sm = plt.cm.ScalarMappable(cmap="coolwarm",
                                norm=plt.Normalize(vmin=0, vmax=15))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation="vertical", pad=0.01, fraction=0.02)
    cbar.set_label("Layer index", fontsize=9)

    # --- Bottom: mean MAV bar ---
    ax2 = axes[1]
    means = [mav[li].mean() for li in layers]
    bars  = ax2.bar(layers, means, color=LAYER_COLORS, alpha=0.85, edgecolor="white")
    ax2.set_xticks(layers)
    ax2.set_xticklabels([f"L{li}" for li in layers], fontsize=9)
    ax2.set_ylabel("Mean MAV", fontsize=11)
    ax2.set_title("Mean MAV per Layer → later layers are more active",
                  fontsize=11)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    # 값 레이블
    for bar, m in zip(bars, means):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0005,
                 f"{m:.3f}", ha="center", va="bottom", fontsize=7, rotation=45)

    fig.tight_layout(h_pad=2.5)
    path = os.path.join(out_dir, f"01_violin_per_layer_{dataset}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 2: MAV 하위 X% 뉴런 누적 분포 per layer ──────────────────────────────

def plot_cumulative_low_mav(mav, dataset, out_dir):
    """각 레이어에서 MAV 하위 X% 뉴런이 전체 MAV 합에서 차지하는 비중"""
    layers  = sorted(mav.keys())
    thresholds = np.linspace(0, 100, 101)  # percentile

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: cumulative % of neurons below threshold
    ax = axes[0]
    for li in layers:
        arr   = np.sort(mav[li])
        percs = np.percentile(arr, thresholds)
        ax.plot(thresholds, percs, color=LAYER_COLORS[li], linewidth=1.5, alpha=0.8)

    ax.axhline(0.01, color="red", linestyle="--", linewidth=1.5, label="0.01 threshold")
    ax.set_xlabel("Neuron percentile (sorted by MAV)", fontsize=11)
    ax.set_ylabel("MAV value", fontsize=11)
    ax.set_title("MAV Percentile Curve per Layer\n"
                 "→ Early layers: most neurons below 0.01 (flat at bottom)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(linestyle="--", alpha=0.3)

    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 15))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Layer index", fraction=0.03, pad=0.02)

    # Right: % of total layer MAV-sum carried by bottom X% neurons
    ax = axes[1]
    for li in layers:
        arr        = np.sort(mav[li])
        total_sum  = arr.sum()
        cum_sum    = np.cumsum(arr)
        cum_pct    = cum_sum / total_sum * 100
        # x: percentile, y: % of total activation covered
        pct_points = np.linspace(0, 100, len(arr))
        ax.plot(pct_points, cum_pct, color=LAYER_COLORS[li], linewidth=1.5, alpha=0.8)

    # diagonal = uniform distribution
    ax.plot([0, 100], [0, 100], "k--", linewidth=1, alpha=0.4, label="Uniform")
    ax.set_xlabel("Bottom X% neurons (lowest MAV)", fontsize=11)
    ax.set_ylabel("Cumulative % of total activation", fontsize=11)
    ax.set_title("Cumulative Activation Share — Bottom Neurons\n"
                 "→ Bowed curve = low-MAV neurons truly contribute little",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(linestyle="--", alpha=0.3)

    sm2 = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 15))
    sm2.set_array([])
    plt.colorbar(sm2, ax=ax, label="Layer index", fraction=0.03, pad=0.02)

    fig.suptitle(f"Neuron MAV Cumulative Analysis — {dataset.upper()}",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = os.path.join(out_dir, f"02_cumulative_low_mav_{dataset}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 3: Contradiction — naive vs 실제 방법 drop budget ────────────────────

def plot_budget_contradiction(mav, dataset, drop_pct, out_dir):
    """
    핵심 Plot:
    Left  : 레이어 평균 MAV (bar) — naive 해석: early layer를 더 잘라야
    Right : 각 방법의 실제 drop budget — 실험 결과: mid-late를 더 잘라야
    → 이 두 그래프의 불일치가 "MAV만으로 layer budget을 결정하면 안 된다"는 근거
    """
    layers = sorted(mav.keys())
    n      = len(layers)
    means  = np.array([mav[li].mean() for li in layers])

    naive_keeps = naive_mav_layer_budget(mav, drop_pct)

    # 실제 방법들 로드
    method_keeps = {"naive_mav": naive_keeps}
    for m in ["gaussian_3q", "step_late", "gaussian_end", "sigmoid_mono"]:
        report = find_report(m, dataset, drop_pct)
        if report:
            method_keeps[m] = get_layer_keeps(report)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

    # ── Left: 레이어 평균 MAV (bar + 해석 화살표)
    ax = axes[0]
    bars = ax.bar(layers, means, color=LAYER_COLORS, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.set_title("① Layer Mean MAV\n(what MAV alone tells us)",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Layer Index"); ax.set_ylabel("Mean MAV")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{li}" for li in layers], fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.annotate("Low MAV\n→ naive says:\nprune more here",
                xy=(0, means[0]), xytext=(3, means[0] * 1.5),
                fontsize=8.5, color="blue",
                arrowprops=dict(arrowstyle="->", color="blue", lw=1.2))
    ax.annotate("High MAV\n→ naive says:\nprotect here",
                xy=(15, means[15]), xytext=(10, means[15] * 0.8),
                fontsize=8.5, color="red",
                arrowprops=dict(arrowstyle="->", color="red", lw=1.2))

    # ── Mid: naive drop budget
    ax = axes[1]
    naive_drops = [(1 - k) * 100 for k in naive_keeps]
    ax.bar(layers, naive_drops, color="#43A047", alpha=0.8, edgecolor="white", label="naive (follow MAV)")
    ax.set_title("② Naive Layer Drop Budget\n(if we follow MAV ranking literally)",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Layer Index"); ax.set_ylabel("Drop %")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{li}" for li in layers], fontsize=8)
    ax.axhline(drop_pct, color="black", linestyle=":", linewidth=1.2, label=f"global target={drop_pct}%")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.text(7.5, 95, "Early layers get\nheavy drop budget", ha="center",
            fontsize=9, color="#43A047", fontweight="bold")

    # ── Right: 실제 방법들
    ax = axes[2]
    width  = 0.18
    n_meth = sum(1 for m in METHOD_STYLES if m in method_keeps)
    offsets = np.linspace(-width * (n_meth - 1) / 2, width * (n_meth - 1) / 2, n_meth)

    for offset, (m, keeps) in zip(offsets, {k: v for k, v in method_keeps.items()
                                              if k in METHOD_STYLES}.items()):
        drops = [(1 - k) * 100 for k in keeps]
        style = METHOD_STYLES[m]
        ax.plot(layers, drops, "o-", color=style["color"], linewidth=style["lw"],
                label=style["label"], markersize=5)

    ax.set_title("③ Actual Method Drop Budgets\n(what works experimentally)",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Layer Index"); ax.set_ylabel("Drop %")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{li}" for li in layers], fontsize=8)
    ax.axhline(drop_pct, color="black", linestyle=":", linewidth=1.2, alpha=0.5)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8.5)
    ax.grid(linestyle="--", alpha=0.3)
    ax.text(11, 95, "Mid-late layers get\nheavy drop budget", ha="center",
            fontsize=9, color="#E53935", fontweight="bold")

    fig.suptitle(
        f"The Contradiction — {dataset.upper()}, global drop={drop_pct}%\n"
        f"MAV score → early layers look easiest to prune,  "
        f"but experiments show mid-late pruning works better",
        fontsize=12, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    path = os.path.join(out_dir, f"03_contradiction_budget_{dataset}_drop{drop_pct}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 4: 실제 제거된 뉴런의 MAV 분포 (kept vs dropped) ────────────────────

def plot_kept_vs_dropped_mav(mav, dataset, drop_pct, out_dir):
    """
    gaussian_3q vs naive 각각에서 "실제로 제거한 뉴런들"의 MAV 분포 비교.
    같은 global drop%인데, 어떤 뉴런을 버렸는지가 다름.
    """
    layers = sorted(mav.keys())

    report_g3q  = find_report("gaussian_3q", dataset, drop_pct)
    keeps_g3q   = get_layer_keeps(report_g3q) if report_g3q else None
    keeps_naive = naive_mav_layer_budget(mav, drop_pct)

    if keeps_g3q is None:
        return None

    fig, axes = plt.subplots(2, 8, figsize=(20, 7), sharey=False)

    for idx, li in enumerate(layers):
        row, col = divmod(idx, 8)
        ax = axes[row][col]

        arr = mav[li]
        n   = len(arr)
        sorted_idx = np.argsort(arr)  # 낮은 MAV → 높은 MAV 순

        # gaussian_3q: keep ratio에 따라 상위 K개 유지
        k_g3q   = max(1, int(n * keeps_g3q[li]))
        k_naive = max(1, int(n * keeps_naive[li]))

        # kept: top-K MAV, dropped: bottom-(N-K) MAV
        dropped_g3q   = arr[sorted_idx[: n - k_g3q]]
        dropped_naive = arr[sorted_idx[: n - k_naive]]

        bins = np.logspace(np.log10(max(arr.min(), 1e-5)), np.log10(arr.max() + 1e-5), 30)
        ax.hist(arr, bins=bins, alpha=0.3, color="gray", label="all", density=True)
        ax.hist(dropped_g3q,   bins=bins, alpha=0.6, color="#E53935", label=f"g3q drop", density=True)
        ax.hist(dropped_naive, bins=bins, alpha=0.5, color="#43A047", label=f"naive drop",
                density=True, histtype="step", linewidth=1.8)

        ax.set_xscale("log")
        drop_g3q_pct   = (n - k_g3q) / n * 100
        drop_naive_pct = (n - k_naive) / n * 100
        ax.set_title(f"L{li}\ng3q={drop_g3q_pct:.0f}% | naive={drop_naive_pct:.0f}%",
                     fontsize=7.5)
        ax.tick_params(labelsize=6)
        ax.set_yticks([])

    handles = [
        mpatches.Patch(color="gray",    alpha=0.4, label="All neurons"),
        mpatches.Patch(color="#E53935", alpha=0.7, label="Dropped (gaussian_3q)"),
        mpatches.Patch(color="#43A047", alpha=0.7, label="Dropped (naive MAV)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(
        f"Dropped Neuron MAV Distribution: gaussian_3q vs Naive — {dataset.upper()}, drop={drop_pct}%\n"
        f"gaussian_3q: early layers drop less (keeps more neurons) → drops neurons that are truly low-MAV in mid-late\n"
        f"naive: early layers drop more (many neurons removed from already-low-MAV layers)",
        fontsize=10, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    path = os.path.join(out_dir, f"04_kept_vs_dropped_mav_{dataset}_drop{drop_pct}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="medmcqa",
                   choices=["medmcqa", "piqa", "lex_glue"])
    p.add_argument("--drop",    type=int, default=70, help="global drop %% (기본 70)")
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    out_dir = args.out_dir or DEFAULT_OUT
    os.makedirs(out_dir, exist_ok=True)

    print(f"[Dataset] {args.dataset}  [Drop] {args.drop}%")

    mav_path = find_mav_path(args.dataset)
    if mav_path is None:
        print("layer_mav.json not found.")
        return
    mav = load_mav(mav_path)
    print(f"[MAV] loaded from {mav_path}")
    print(f"[Output] {out_dir}\n")

    saved = []

    p1 = plot_violin_per_layer(mav, args.dataset, out_dir)
    saved.append(p1); print(f"  [1/4] {p1}")

    p2 = plot_cumulative_low_mav(mav, args.dataset, out_dir)
    saved.append(p2); print(f"  [2/4] {p2}")

    p3 = plot_budget_contradiction(mav, args.dataset, args.drop, out_dir)
    saved.append(p3); print(f"  [3/4] {p3}")

    p4 = plot_kept_vs_dropped_mav(mav, args.dataset, args.drop, out_dir)
    if p4:
        saved.append(p4); print(f"  [4/4] {p4}")

    print(f"\nDone. {len(saved)} plot(s) → {out_dir}/")

    # 핵심 수치 요약
    print(f"\n=== Contradiction 수치 요약 ({args.dataset}) ===")
    layers = sorted(mav.keys())
    means  = [mav[li].mean() for li in layers]
    naive  = naive_mav_layer_budget(mav, args.drop)
    print(f"{'Layer':>6}  {'mean MAV':>10}  {'naive drop':>11}  {'g3q drop (approx)':>18}")
    for li in layers:
        nd = (1 - naive[li]) * 100
        # gaussian_3q 실제값
        r = find_report("gaussian_3q", args.dataset, args.drop)
        g3q_drop = (1 - r["layers"][str(li)]["keep_ratio_pct"] / 100) * 100 if r else -1
        flag = " ← contradiction" if (nd > 50 and g3q_drop < 50) or (nd < 20 and g3q_drop > 50) else ""
        print(f"  L{li:2d}   {means[li]:10.5f}  {nd:10.1f}%  {g3q_drop:17.1f}%{flag}")


if __name__ == "__main__":
    main()
