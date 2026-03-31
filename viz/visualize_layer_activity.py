"""
visualize_layer_activity.py — 레이어별 3가지 activity measure 시각화

각 measure가 레이어별로 어떤 패턴을 보이는지 확인하고,
실제 global 20% drop 시 각 measure가 레이어별로 얼마나 자를지 보여줌.

사용법:
    python viz/visualize_layer_activity.py
    python viz/visualize_layer_activity.py --dataset piqa
    python viz/visualize_layer_activity.py --drop 5  # 특정 drop% 실험의 scores 사용
"""

import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

RESULTS_DIR = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/output/elastic"
OUT_DIR     = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/output/elastic/plots"


# ── measure 계산 ─────────────────────────────────────────────────────────────

def compute_measures(scores: dict) -> dict:
    """scores: {layer_idx: np.array of MAV}"""
    # alive% 는 global threshold (전체 레이어 통합 MAV의 20th percentile)
    all_vals = np.concatenate(list(scores.values()))
    global_threshold = float(np.percentile(all_vals, 20))

    result = {"median": {}, "top10": {}, "alive": {}}
    for li, s in scores.items():
        result["median"][li] = float(np.median(s))

        k = max(1, int(len(s) * 0.10))
        result["top10"][li] = float(np.sort(s)[::-1][:k].mean())

        result["alive"][li] = float((s > global_threshold).mean())
    return result


def normalize(d: dict) -> dict:
    vals = list(d.values())
    mn, mx = min(vals), max(vals)
    rng = mx - mn if mx > mn else 1.0
    return {li: (v - mn) / rng for li, v in d.items()}


def activity_to_drop_budget(measures_raw: dict, method: str,
                             global_drop_pct: float, min_keep: float = 0.10) -> dict:
    """
    rank-weighted global pruning에서 레이어별 실제 drop%를 계산.
    scores 대신 per-layer activity를 사용해 weight 산출.
    """
    activity = measures_raw[method]
    a_vals = list(activity.values())
    a_min, a_max = min(a_vals), max(a_vals)
    a_range = a_max - a_min if a_max > a_min else 1.0
    # activity 낮은 레이어 = weight 낮음 = 더 많이 잘림
    w = {li: 0.3 + 2.7 * (activity[li] - a_min) / a_range for li in activity}

    # 각 레이어의 rank_score 분포가 [0,1] uniform이라 가정하면,
    # effective_score = rank * w → 레이어 i의 하위 portion이 global cut에 걸림
    # 근사: 레이어 i에서 잘리는 비율 ∝ (1 - w_i/w_max)
    # 더 정확히: global threshold를 찾아서 레이어별 drop%를 역산
    #
    # 단순 근사: drop[i] = global_drop_pct * (avg_w / w[i])  (inverse weight)
    avg_w = sum(w.values()) / len(w)
    drop = {}
    for li in w:
        d = global_drop_pct * (avg_w / w[li])
        drop[li] = min(max(d, 0.0), (1 - min_keep) * 100)
    return drop


def heuristic_drop_budget(n_layers: int, global_drop_pct: float,
                           min_keep: float = 0.10) -> dict:
    """기존 heuristic (Early 3x, Mid 1.5x, Late 0.35x) drop%"""
    raw = []
    for li in range(n_layers):
        frac = li / max(n_layers - 1, 1)
        if frac < 0.25:   w = 3.0
        elif frac < 0.60: w = 1.5
        else:             w = 0.35
        raw.append(w)
    avg = sum(raw) / len(raw)
    norm = [w / avg for w in raw]
    drop = {}
    for li, w in enumerate(norm):
        d = global_drop_pct * w
        drop[li] = min(max(d, 0.0), (1 - min_keep) * 100)
    return drop


# ── 데이터 로드 ───────────────────────────────────────────────────────────────

def load_scores(dataset: str, drop_pct: int) -> dict | None:
    # 날짜 무관하게 가장 최근 것 사용
    patterns = [
        f"{RESULTS_DIR}/adaptive_prune/{dataset}/drop{drop_pct}pct_*/activation_scores/layer_mav.json",
        f"{RESULTS_DIR}/act_prune/{dataset}/1b/drop{drop_pct}pct_*/activation_scores/layer_mav.json",
    ]
    for pat in patterns:
        files = sorted(glob.glob(pat))
        if files:
            with open(files[-1]) as f:
                raw = json.load(f)
            return {int(li): np.array(v) for li, v in raw.items()}
    return None


# ── 플롯 ─────────────────────────────────────────────────────────────────────

COLORS = {
    "median":    "#2196F3",   # blue
    "top10":     "#FF9800",   # orange
    "alive":     "#4CAF50",   # green
    "heuristic": "#9E9E9E",   # gray (dashed)
}
METHOD_LABELS = {
    "median":    "median MAV",
    "top10":     "top-10% mean",
    "alive":     "alive ratio",
    "heuristic": "heuristic (3x/1.5x/0.35x)",
}


def plot_dataset(ax_measure, ax_drop, ax_heatmap,
                 scores: dict, dataset: str,
                 global_drop_pct: float = 20.0):
    n_layers = len(scores)
    layers   = list(range(n_layers))

    measures_raw = compute_measures(scores)

    # ── (1) 히트맵: 레이어별 MAV 분포 ────────────────────────────────────────
    # 각 레이어 MAV를 percentile로 정규화해서 시각화
    heat = np.zeros((n_layers, 100))
    for li, s in scores.items():
        hist, _ = np.histogram(s, bins=100,
                               range=(0, np.percentile(s, 99) + 1e-9))
        heat[li] = hist / (hist.max() + 1e-9)
    ax_heatmap.imshow(heat.T, aspect="auto", origin="lower",
                      cmap="YlOrRd", interpolation="nearest")
    ax_heatmap.set_xlabel("Layer")
    ax_heatmap.set_ylabel("MAV bin\n(low→high)")
    ax_heatmap.set_title(f"{dataset.upper()} — Neuron MAV Distribution per Layer",
                         fontsize=10)
    ax_heatmap.set_xticks(layers)

    # ── (2) 3 measure 값 (normalized) ────────────────────────────────────────
    for method in ("median", "top10", "alive"):
        norm_vals = normalize(measures_raw[method])
        y = [norm_vals[li] for li in layers]
        ax_measure.plot(layers, y,
                        color=COLORS[method], marker="o", markersize=4,
                        linewidth=2, label=METHOD_LABELS[method])

    ax_measure.set_ylabel("Normalized activity\n(0=least, 1=most)")
    ax_measure.set_title(f"{dataset.upper()} — Layer Activity by Measure", fontsize=10)
    ax_measure.legend(fontsize=8, loc="lower left")
    ax_measure.set_xticks(layers)
    ax_measure.set_ylim(-0.05, 1.15)
    ax_measure.axhline(0.5, color="black", linewidth=0.5, linestyle=":")
    ax_measure.grid(axis="y", alpha=0.3)

    # ── (3) 각 method별 레이어 drop% (global=20%) ─────────────────────────────
    for method in ("median", "top10", "alive"):
        drop = activity_to_drop_budget(measures_raw, method, global_drop_pct)
        y = [drop[li] for li in layers]
        ax_drop.plot(layers, y,
                     color=COLORS[method], marker="o", markersize=4,
                     linewidth=2, label=METHOD_LABELS[method])

    # heuristic 비교
    heur = heuristic_drop_budget(n_layers, global_drop_pct)
    y_h  = [heur[li] for li in layers]
    ax_drop.plot(layers, y_h,
                 color=COLORS["heuristic"], linestyle="--", linewidth=2,
                 marker="x", markersize=5, label=METHOD_LABELS["heuristic"])

    ax_drop.axhline(global_drop_pct, color="black", linewidth=0.8,
                    linestyle=":", label=f"uniform {global_drop_pct:.0f}%")
    ax_drop.set_ylabel(f"Drop % per layer\n(global target={global_drop_pct:.0f}%)")
    ax_drop.set_title(f"{dataset.upper()} — Implied Drop Budget per Layer", fontsize=10)
    ax_drop.legend(fontsize=8, loc="upper left")
    ax_drop.set_xticks(layers)
    ax_drop.set_ylim(0, min(90, global_drop_pct * 5))
    ax_drop.grid(axis="y", alpha=0.3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", nargs="+",
                   default=["piqa", "medmcqa", "lex_glue"])
    p.add_argument("--drop", type=int, default=5,
                   help="어떤 drop%% 실험의 activation scores를 사용할지 (기본: 5)")
    p.add_argument("--global_drop", type=float, default=20.0,
                   help="drop budget 시각화 시 가정할 global drop%% (기본: 20)")
    p.add_argument("--out", default=None, help="저장 경로 (기본: plots/layer_activity.png)")
    args = p.parse_args()

    datasets = args.dataset
    n_ds = len(datasets)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = args.out or os.path.join(OUT_DIR, "layer_activity.png")

    fig = plt.figure(figsize=(6 * n_ds, 12))
    fig.suptitle(
        f"Layer Activity Measures  |  drop={args.drop}%  |  budget@global={args.global_drop:.0f}%",
        fontsize=13, fontweight="bold", y=0.98,
    )

    gs = gridspec.GridSpec(3, n_ds, figure=fig, hspace=0.55, wspace=0.35)

    for col, dataset in enumerate(datasets):
        scores = load_scores(dataset, args.drop)
        if scores is None:
            print(f"[SKIP] No layer_mav.json found for {dataset} drop{args.drop}pct")
            continue
        print(f"[{dataset}] Loaded {len(scores)} layers")

        ax_heatmap = fig.add_subplot(gs[0, col])
        ax_measure  = fig.add_subplot(gs[1, col])
        ax_drop     = fig.add_subplot(gs[2, col])

        plot_dataset(ax_measure, ax_drop, ax_heatmap,
                     scores, dataset, global_drop_pct=args.global_drop)

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved → {out_path}")

    # 숫자도 출력
    print("\n" + "=" * 70)
    for dataset in datasets:
        scores = load_scores(dataset, args.drop)
        if scores is None:
            continue
        measures_raw = compute_measures(scores)
        print(f"\n[{dataset.upper()}] Normalized activity per layer")
        print(f"  {'Layer':>5}  {'median':>8}  {'top10%':>8}  {'alive%':>8}")
        norm_m = normalize(measures_raw["median"])
        norm_t = normalize(measures_raw["top10"])
        norm_a = normalize(measures_raw["alive"])
        for li in sorted(norm_m):
            print(f"  L{li:>4d}  {norm_m[li]:>8.3f}  {norm_t[li]:>8.3f}  {norm_a[li]:>8.3f}")


if __name__ == "__main__":
    main()
