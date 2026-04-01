"""
visualize_adaptive_prune.py — Adaptive Pruning 결과 시각화

생성 그림:
  01_layer_drop_pct.png      : 레이어별 실제 drop % (vs 균등 목표선)
  02_mav_heatmap.png         : 레이어별 MAV 히트맵 (absolute + per-layer norm)
  03_dropped_positions.png   : drop된 dim 위치 이진 맵 + 대표 레이어 scatter

사용법:
  python viz/visualize_adaptive_prune.py \\
      --prune_dir  results/output/elastic/adaptive_median_prune/piqa/drop20pct_0401 \\
      --global_drop 20 \\
      --method median
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# ── args ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prune_dir",   required=True,
                   help="activation_prune.py 출력 디렉토리")
    p.add_argument("--global_drop", type=float, default=None,
                   help="목표 global drop%% (기본: mask_final.json 에서 자동 추출)")
    p.add_argument("--method",      default=None,
                   help="pruning method 이름 (그림 제목용, 기본: 디렉토리명에서 추론)")
    p.add_argument("--dataset",     default=None,
                   help="데이터셋 이름 (그림 제목용)")
    return p.parse_args()


# ── 데이터 로드 ───────────────────────────────────────────────────────────────

def load_data(prune_dir):
    mask_path = os.path.join(prune_dir, "mask_final.json")
    mav_path  = os.path.join(prune_dir, "activation_scores", "layer_mav.json")

    with open(mask_path) as f:
        mask_data = json.load(f)

    scores = None
    if os.path.exists(mav_path):
        with open(mav_path) as f:
            raw = json.load(f)
        scores = {int(li): np.array(v) for li, v in raw.items()}

    layers = mask_data["layers"]
    n_layers = len(layers)
    n_total  = layers["0"]["n_total"]

    mav_arr  = np.zeros((n_layers, n_total))
    kept_arr = np.zeros((n_layers, n_total), dtype=bool)

    for li in range(n_layers):
        ldata = layers[str(li)]
        mav_arr[li] = np.array(ldata["mask_values"])
        keep_idx = ldata["keep_indices"]
        kept_arr[li, keep_idx] = True

    # global drop from mask
    keep_ratio = mask_data.get("keep_ratio", None)
    global_drop_from_mask = (1.0 - keep_ratio) * 100.0 if keep_ratio else None

    return mav_arr, kept_arr, scores, global_drop_from_mask


# ── Plot 01: Layer-wise drop % bar chart ─────────────────────────────────────

def plot_layer_drop_pct(kept_arr, global_drop_pct, title_tag, output_dir):
    n_layers, n_dims = kept_arr.shape

    drop_pcts  = [(~kept_arr[li]).sum() / n_dims * 100 for li in range(n_layers)]
    keep_pcts  = [kept_arr[li].sum() / n_dims * 100 for li in range(n_layers)]
    layer_idxs = list(range(n_layers))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Layer-wise Drop Budget  |  {title_tag}", fontsize=12, fontweight="bold")

    # ── (A) Drop % per layer ──────────────────────────────────────────────────
    ax = axes[0]
    colors = ["#F44336" if d > global_drop_pct * 1.5 else
              "#FF9800" if d > global_drop_pct else
              "#4CAF50" for d in drop_pcts]
    bars = ax.bar(layer_idxs, drop_pcts, color=colors, alpha=0.85, width=0.7)

    ax.axhline(global_drop_pct, color="black", linewidth=1.5, linestyle="--",
               label=f"uniform target ({global_drop_pct:.0f}%)")
    ax.axhline(np.mean(drop_pcts), color="#2196F3", linewidth=1.2, linestyle=":",
               label=f"actual mean ({np.mean(drop_pcts):.1f}%)")

    # 값 레이블
    for bar, d in zip(bars, drop_pcts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{d:.0f}", ha="center", va="bottom", fontsize=7)

    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Drop %")
    ax.set_title("Actual Drop % per Layer")
    ax.set_xticks(layer_idxs)
    ax.set_ylim(0, min(100, max(drop_pcts) * 1.2 + 5))
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # ── (B) Keep % stacked visualization ─────────────────────────────────────
    ax2 = axes[1]
    ax2.bar(layer_idxs, keep_pcts,  color="#2196F3", alpha=0.8, width=0.7, label="Kept")
    ax2.bar(layer_idxs, drop_pcts,  bottom=keep_pcts,
            color="#F44336", alpha=0.6, width=0.7, label="Dropped")
    ax2.axhline(global_drop_pct, color="black", linewidth=1.5, linestyle="--",
                label=f"target drop ({global_drop_pct:.0f}%)")

    ax2.set_xlabel("Layer Index")
    ax2.set_ylabel("Percentage")
    ax2.set_title("Kept vs Dropped per Layer (stacked)")
    ax2.set_xticks(layer_idxs)
    ax2.set_ylim(0, 105)
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "01_layer_drop_pct.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Plot 02: MAV Heatmap ──────────────────────────────────────────────────────

def plot_mav_heatmap(mav_arr, title_tag, output_dir):
    n_layers, n_dims = mav_arr.shape
    block = max(1, n_dims // 128)
    n_blocks = n_dims // block
    mav_blocked = mav_arr[:, :n_blocks * block].reshape(n_layers, n_blocks, block).mean(axis=2)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"MLP Intermediate MAV Heatmap  |  {title_tag}", fontsize=12)

    im0 = axes[0].imshow(mav_blocked, aspect="auto", cmap="hot_r", origin="upper")
    axes[0].set_title("MAV (absolute)")
    axes[0].set_xlabel(f"Dimension Block (x{block})")
    axes[0].set_ylabel("Layer Index")
    plt.colorbar(im0, ax=axes[0], label="MAV")

    mav_norm = mav_blocked / (mav_blocked.max(axis=1, keepdims=True) + 1e-12)
    im1 = axes[1].imshow(mav_norm, aspect="auto", cmap="hot_r", origin="upper")
    axes[1].set_title("MAV (per-layer normalized)")
    axes[1].set_xlabel(f"Dimension Block (x{block})")
    axes[1].set_ylabel("Layer Index")
    plt.colorbar(im1, ax=axes[1], label="Normalized MAV")

    plt.tight_layout()
    path = os.path.join(output_dir, "02_mav_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Plot 03: Dropped Dim Positions ───────────────────────────────────────────

def plot_dropped_positions(mav_arr, kept_arr, title_tag, output_dir):
    n_layers, n_dims = mav_arr.shape
    dropped = ~kept_arr

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle(f"Dropped Dim Positions  |  {title_tag}", fontsize=12)

    # binary map
    cmap = matplotlib.colors.ListedColormap(["#2196F3", "#F44336"])
    axes[0].imshow(dropped.astype(float), aspect="auto", cmap=cmap,
                   origin="upper", interpolation="nearest")
    axes[0].set_title("Dropped dims  (red=dropped, blue=kept)")
    axes[0].set_xlabel("Dim Index")
    axes[0].set_ylabel("Layer Index")
    handles = [
        mpatches.Patch(color="#2196F3", label="Kept"),
        mpatches.Patch(color="#F44336", label="Dropped"),
    ]
    axes[0].legend(handles=handles, loc="upper right", fontsize=8)

    # MAV scatter for representative layers
    rep_layers = [0, n_layers // 4, n_layers // 2, 3 * n_layers // 4]
    rep_layers = sorted(set(min(li, n_layers - 1) for li in rep_layers))
    palette = ["#1565C0", "#2E7D32", "#E65100", "#6A1B9A"]
    x = np.arange(n_dims)
    for color, li in zip(palette, rep_layers):
        vals = mav_arr[li]
        km = kept_arr[li]
        axes[1].scatter(x[~km], vals[~km], s=1.5, color="#F44336", alpha=0.3, zorder=2)
        axes[1].scatter(x[km],  vals[km],  s=1.0, color=color, alpha=0.15, zorder=1,
                        label=f"L{li} kept")

    axes[1].set_title("MAV vs Dim Index (representative layers)")
    axes[1].set_xlabel("Dim Index")
    axes[1].set_ylabel("MAV")
    axes[1].legend(fontsize=7, markerscale=4)

    plt.tight_layout()
    path = os.path.join(output_dir, "03_dropped_positions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Plot 04: Layer MAV summary (mean/max/near-zero %) ────────────────────────

def plot_layer_mav_summary(mav_arr, kept_arr, global_drop_pct, title_tag, output_dir):
    n_layers = mav_arr.shape[0]
    layers   = list(range(n_layers))

    mean_mav = mav_arr.mean(axis=1)
    max_mav  = mav_arr.max(axis=1)
    near_zero_pct = [(mav_arr[li] < mav_arr[li].max() * 0.05).mean() * 100
                     for li in layers]
    drop_pct = [(~kept_arr[li]).mean() * 100 for li in layers]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"Layer Activity & Drop Summary  |  {title_tag}", fontsize=12, fontweight="bold")

    # (A) Mean MAV per layer
    ax = axes[0, 0]
    ax.plot(layers, mean_mav, marker="o", color="#2196F3", linewidth=2, markersize=5)
    ax.fill_between(layers, mean_mav, alpha=0.15, color="#2196F3")
    ax.set_title("Mean MAV per Layer")
    ax.set_xlabel("Layer"); ax.set_ylabel("Mean MAV")
    ax.set_xticks(layers); ax.grid(alpha=0.3)

    # (B) Max MAV per layer
    ax = axes[0, 1]
    ax.plot(layers, max_mav, marker="s", color="#FF9800", linewidth=2, markersize=5)
    ax.fill_between(layers, max_mav, alpha=0.15, color="#FF9800")
    ax.set_title("Max MAV per Layer")
    ax.set_xlabel("Layer"); ax.set_ylabel("Max MAV")
    ax.set_xticks(layers); ax.grid(alpha=0.3)

    # (C) Near-zero % per layer
    ax = axes[1, 0]
    ax.bar(layers, near_zero_pct, color="#9C27B0", alpha=0.75)
    ax.set_title("Near-zero (<5% of max) Neuron % per Layer")
    ax.set_xlabel("Layer"); ax.set_ylabel("Near-zero %")
    ax.set_xticks(layers); ax.grid(axis="y", alpha=0.3)

    # (D) Actual drop % per layer vs target
    ax = axes[1, 1]
    bar_colors = ["#F44336" if d > global_drop_pct * 1.5 else
                  "#FF9800" if d > global_drop_pct else
                  "#4CAF50" for d in drop_pct]
    ax.bar(layers, drop_pct, color=bar_colors, alpha=0.85)
    ax.axhline(global_drop_pct, color="black", linewidth=1.5, linestyle="--",
               label=f"target {global_drop_pct:.0f}%")
    ax.axhline(np.mean(drop_pct), color="#2196F3", linewidth=1.2, linestyle=":",
               label=f"mean {np.mean(drop_pct):.1f}%")
    ax.set_title("Actual Drop % per Layer")
    ax.set_xlabel("Layer"); ax.set_ylabel("Drop %")
    ax.set_xticks(layers); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "04_layer_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # 디렉토리에서 method/dataset 추론
    parts = args.prune_dir.rstrip("/").split("/")
    method_tag  = args.method  or parts[-3] if len(parts) >= 3 else "unknown"
    dataset_tag = args.dataset or parts[-2] if len(parts) >= 2 else "unknown"
    drop_tag    = parts[-1] if parts else ""
    title_tag   = f"{method_tag} | {dataset_tag} | {drop_tag}"

    output_dir = os.path.join(args.prune_dir, "plots")
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Adaptive Pruning Visualization")
    print(f"  prune_dir  : {args.prune_dir}")
    print(f"  output_dir : {output_dir}")
    print(f"  title      : {title_tag}")
    print(f"{'='*60}\n")

    mav_arr, kept_arr, scores, global_drop_from_mask = load_data(args.prune_dir)

    global_drop_pct = args.global_drop if args.global_drop is not None else global_drop_from_mask
    if global_drop_pct is None:
        # 실제 평균 drop에서 추론
        global_drop_pct = float((~kept_arr).mean() * 100)
        print(f"  [INFO] global_drop inferred from actual mean: {global_drop_pct:.1f}%")
    else:
        print(f"  [INFO] global_drop = {global_drop_pct:.1f}%")

    print(f"\n  Layer-wise drop summary:")
    for li in range(mav_arr.shape[0]):
        n_keep = kept_arr[li].sum()
        n_tot  = mav_arr.shape[1]
        drop   = (n_tot - n_keep) / n_tot * 100
        print(f"    L{li:2d}: {n_tot} → {n_keep} kept ({drop:.1f}% drop)")

    plot_layer_drop_pct(kept_arr, global_drop_pct, title_tag, output_dir)
    plot_mav_heatmap(mav_arr, title_tag, output_dir)
    plot_dropped_positions(mav_arr, kept_arr, title_tag, output_dir)
    plot_layer_mav_summary(mav_arr, kept_arr, global_drop_pct, title_tag, output_dir)

    print(f"\nAll plots saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
