"""
visualize_act_prune.py — Activation Pruning 결과 시각화

생성 그림:
  01_mav_heatmap.png         : 레이어별 MAV 히트맵 (drop ratio 하나 기준)
  02_mav_histogram.png       : 레이어별 MAV 분포 히스토그램 (16개 서브플롯)
  03_dropped_dim_positions.png : drop된 dim 위치 (레이어별, 어느 번호가 잘렸는지)
  04_drop_ratio_comparison.png : drop 1% / 5% / 10% 비교

사용법:
  python viz/visualize_act_prune.py \
    --base_dir   results/output/elastic/act_prune/piqa \
    --drop_dirs  drop1pct_0327 drop5pct_0327 drop10pct_0327 \
    --output_dir results/output/elastic/act_prune/piqa/plots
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
    p.add_argument("--base_dir",   required=True,
                   help="act_prune 결과 루트 디렉토리 (dataset 별)")
    p.add_argument("--drop_dirs",  nargs="+", required=True,
                   help="비교할 drop 디렉토리 이름들 (e.g. drop1pct_0327 drop5pct_0327 drop10pct_0327)")
    p.add_argument("--output_dir", required=True,
                   help="그림 저장 경로")
    return p.parse_args()


# ── 데이터 로드 ───────────────────────────────────────────────────────────────

def load_mask(base_dir, drop_dir):
    path = os.path.join(base_dir, drop_dir, "mask_final.json")
    with open(path) as f:
        return json.load(f)


def get_arrays(mask_data):
    """레이어별 MAV 배열, keep mask 반환"""
    layers = mask_data["layers"]
    n_layers = len(layers)
    n_total  = layers["0"]["n_total"]

    mav    = np.zeros((n_layers, n_total))
    kept   = np.zeros((n_layers, n_total), dtype=bool)

    for li in range(n_layers):
        ldata = layers[str(li)]
        mav[li]  = np.array(ldata["mask_values"])
        keep_idx = ldata["keep_indices"]
        kept[li, keep_idx] = True

    return mav, kept


def label_from_dir(d):
    """drop1pct_0327 → Drop 1%"""
    name = d.split("_")[0]          # drop1pct
    pct  = name.replace("drop", "").replace("pct", "")
    return f"Drop {pct}%"


# ── Plot 01: MAV Heatmap ──────────────────────────────────────────────────────

def plot_mav_heatmap(mav, drop_label, output_dir):
    n_layers, n_dims = mav.shape
    block = 64
    n_blocks = n_dims // block
    mav_blocked = mav.reshape(n_layers, n_blocks, block).mean(axis=2)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"MLP Intermediate MAV Heatmap  ({drop_label})", fontsize=13)

    # absolute
    im0 = axes[0].imshow(mav_blocked, aspect="auto", cmap="hot_r", origin="upper")
    axes[0].set_title("MAV (absolute)")
    axes[0].set_xlabel("Dimension Block (x64)")
    axes[0].set_ylabel("Layer Index")
    plt.colorbar(im0, ax=axes[0], label="MAV")

    # per-layer normalized
    mav_norm = mav_blocked / (mav_blocked.max(axis=1, keepdims=True) + 1e-12)
    im1 = axes[1].imshow(mav_norm, aspect="auto", cmap="hot_r", origin="upper")
    axes[1].set_title("MAV (per-layer normalized)")
    axes[1].set_xlabel("Dimension Block (x64)")
    axes[1].set_ylabel("Layer Index")
    plt.colorbar(im1, ax=axes[1], label="Normalized MAV")

    plt.tight_layout()
    path = os.path.join(output_dir, "01_mav_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Plot 02: MAV Histogram (16 subplots) ─────────────────────────────────────

def plot_mav_histogram(mav, kept, drop_label, output_dir):
    n_layers = mav.shape[0]
    cols = 4
    rows = (n_layers + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 2.8))
    fig.suptitle(f"MAV Distribution per Layer  ({drop_label})", fontsize=13)
    axes = axes.flatten()

    for li in range(n_layers):
        ax   = axes[li]
        vals = mav[li]
        keep_mask = kept[li]

        # kept: blue, dropped: red
        ax.hist(vals[keep_mask],  bins=80, color="#2196F3", alpha=0.7, label="Kept")
        ax.hist(vals[~keep_mask], bins=80, color="#F44336", alpha=0.8, label="Dropped")

        # threshold line (min kept MAV)
        if keep_mask.any() and (~keep_mask).any():
            thr = vals[keep_mask].min()
            ax.axvline(thr, color="black", linewidth=1.0, linestyle="--", label=f"thr={thr:.4f}")

        ax.set_title(f"Layer {li}", fontsize=9)
        ax.set_xlabel("MAV", fontsize=7)
        ax.set_ylabel("Count", fontsize=7)
        ax.tick_params(labelsize=6)
        n_drop = (~keep_mask).sum()
        ax.text(0.97, 0.95, f"drop={n_drop}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7, color="#F44336")

    # 빈 서브플롯 숨김
    for i in range(n_layers, len(axes)):
        axes[i].set_visible(False)

    # 공통 범례
    handles = [
        mpatches.Patch(color="#2196F3", alpha=0.7, label="Kept"),
        mpatches.Patch(color="#F44336", alpha=0.8, label="Dropped"),
    ]
    fig.legend(handles=handles, loc="lower right", fontsize=9)

    plt.tight_layout()
    path = os.path.join(output_dir, "02_mav_histogram.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Plot 03: Dropped Dim Positions ───────────────────────────────────────────

def plot_dropped_positions(mav, kept, drop_label, output_dir):
    n_layers, n_dims = mav.shape
    dropped = ~kept   # True = 제거된 dim

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle(f"Dropped Dim Positions  ({drop_label})", fontsize=13)

    # 왼쪽: binary map (dropped = red)
    cmap = matplotlib.colors.ListedColormap(["#2196F3", "#F44336"])
    axes[0].imshow(dropped.astype(float), aspect="auto", cmap=cmap,
                   origin="upper", interpolation="nearest")
    axes[0].set_title("Dropped dims (red=dropped, blue=kept)")
    axes[0].set_xlabel("Dim Index")
    axes[0].set_ylabel("Layer Index")
    handles = [
        mpatches.Patch(color="#2196F3", label="Kept"),
        mpatches.Patch(color="#F44336", label="Dropped"),
    ]
    axes[0].legend(handles=handles, loc="upper right", fontsize=8)

    # 오른쪽: MAV scatter (kept=blue, dropped=red) for 4 representative layers
    rep_layers = [0, 4, 8, 12] if n_layers >= 13 else list(range(min(4, n_layers)))
    colors_rep = ["#1565C0", "#2E7D32", "#E65100", "#6A1B9A"]
    for color, li in zip(colors_rep, rep_layers):
        vals = mav[li]
        keep_mask = kept[li]
        x = np.arange(n_dims)
        axes[1].scatter(x[~keep_mask], vals[~keep_mask],
                        s=1.5, color="#F44336", alpha=0.3, zorder=2)
        axes[1].scatter(x[keep_mask], vals[keep_mask],
                        s=1.0, color=color, alpha=0.15, zorder=1,
                        label=f"L{li} kept")

    axes[1].set_title("MAV vs Dim Index (4 representative layers)")
    axes[1].set_xlabel("Dim Index")
    axes[1].set_ylabel("MAV")
    axes[1].legend(fontsize=7, markerscale=4)

    plt.tight_layout()
    path = os.path.join(output_dir, "03_dropped_dim_positions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Plot 04: Drop Ratio Comparison ───────────────────────────────────────────

def plot_drop_ratio_comparison(all_data, output_dir):
    """
    all_data: list of (label, mav [n_layers, n_dims], kept [n_layers, n_dims])
    """
    n_layers = all_data[0][1].shape[0]
    colors   = ["#43A047", "#FB8C00", "#E53935", "#8E24AA", "#00ACC1"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Drop Ratio Comparison", fontsize=14)

    # ── (A) Layer-wise mean MAV ───────────────────────────────────────────────
    ax = axes[0]
    for (label, mav, _), col in zip(all_data, colors):
        mean_per_layer = mav.mean(axis=1)
        ax.plot(range(n_layers), mean_per_layer, marker="o", color=col,
                linewidth=1.8, markersize=4, label=label)
    ax.set_title("Mean MAV per Layer")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Mean MAV")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ── (B) Threshold per layer (min kept MAV) ────────────────────────────────
    ax = axes[1]
    for (label, mav, kept), col in zip(all_data, colors):
        thresholds = []
        for li in range(n_layers):
            keep_mask = kept[li]
            if keep_mask.any() and (~keep_mask).any():
                thresholds.append(mav[li][keep_mask].min())
            else:
                thresholds.append(0.0)
        ax.plot(range(n_layers), thresholds, marker="s", color=col,
                linewidth=1.8, markersize=4, label=label)
    ax.set_title("Pruning Threshold per Layer\n(min MAV of kept dims)")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Threshold MAV")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ── (C) % of near-zero dims per layer ────────────────────────────────────
    ax = axes[2]
    for (label, mav, kept), col in zip(all_data, colors):
        drop_pct = []
        for li in range(n_layers):
            n_drop = (~kept[li]).sum()
            drop_pct.append(n_drop / mav.shape[1] * 100)
        ax.bar(
            [li + list(colors).index(col) * 0.18 for li in range(n_layers)],
            drop_pct,
            width=0.18, color=col, alpha=0.85, label=label
        )
    ax.set_title("Actual Drop % per Layer")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Drop %")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    ax.set_xticks(range(n_layers))

    plt.tight_layout()
    path = os.path.join(output_dir, "04_drop_ratio_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Plot 05: MAV Distribution Overlap (all drop ratios) ──────────────────────

def plot_mav_overlap(all_data, output_dir):
    """전체 MAV 분포 + 각 drop ratio의 threshold를 겹쳐서 보여줌"""
    colors = ["#43A047", "#FB8C00", "#E53935", "#8E24AA", "#00ACC1"]
    n_layers = all_data[0][1].shape[0]

    cols = 4
    rows = (n_layers + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 2.8))
    fig.suptitle("MAV Distribution + Pruning Thresholds per Layer", fontsize=13)
    axes = axes.flatten()

    for li in range(n_layers):
        ax = axes[li]
        # MAV distribution (same across all drop ratios — use first)
        mav_vals = all_data[0][1][li]
        ax.hist(mav_vals, bins=80, color="#90A4AE", alpha=0.6, label="MAV dist")

        # threshold line per drop ratio
        for (label, mav, kept), col in zip(all_data, colors):
            keep_mask = kept[li]
            if keep_mask.any() and (~keep_mask).any():
                thr = mav[li][keep_mask].min()
                ax.axvline(thr, color=col, linewidth=1.5, label=f"{label} thr")

        ax.set_title(f"Layer {li}", fontsize=9)
        ax.set_xlabel("MAV", fontsize=7)
        ax.tick_params(labelsize=6)

    for i in range(n_layers, len(axes)):
        axes[i].set_visible(False)

    # 공통 범례
    handles = [mpatches.Patch(color="#90A4AE", alpha=0.6, label="MAV dist")]
    for (label, _, _), col in zip(all_data, colors):
        handles.append(mpatches.Patch(color=col, label=f"{label} threshold"))
    fig.legend(handles=handles, loc="lower right", fontsize=8)

    plt.tight_layout()
    path = os.path.join(output_dir, "05_mav_threshold_overlap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{'='*55}")
    print(f"  Activation Pruning Visualization")
    print(f"  base_dir  : {args.base_dir}")
    print(f"  drop_dirs : {args.drop_dirs}")
    print(f"  output    : {args.output_dir}")
    print(f"{'='*55}\n")

    # ── 데이터 로드 ───────────────────────────────────────────────────────────
    all_data = []
    for dd in args.drop_dirs:
        mask  = load_mask(args.base_dir, dd)
        mav, kept = get_arrays(mask)
        label = label_from_dir(dd)
        all_data.append((label, mav, kept))
        print(f"  Loaded: {dd}  →  {label}  "
              f"(layers={mav.shape[0]}, dims={mav.shape[1]})")

    # ── Plot 01-03: drop ratio별 저장 ────────────────────────────────────────
    # single drop → output_dir 바로 아래 저장
    # multi drop  → output_dir/{drop10pct}/ 서브폴더에 저장
    single = len(all_data) == 1
    for dd, (label, mav, kept) in zip(args.drop_dirs, all_data):
        if single:
            sub_dir = args.output_dir
        else:
            sub_name = dd.split("_")[0]   # "drop10pct", "drop20pct", ...
            sub_dir  = os.path.join(args.output_dir, sub_name)
        os.makedirs(sub_dir, exist_ok=True)
        print(f"\n[{label}] Per-drop plots → {sub_dir}")
        plot_mav_heatmap(mav, label, sub_dir)
        plot_mav_histogram(mav, kept, label, sub_dir)
        plot_dropped_positions(mav, kept, label, sub_dir)

    # ── Plot 04-05: 전체 drop ratio 비교 (2개 이상일 때) ─────────────────────
    if len(all_data) >= 2:
        print("\n[Plot 04] Drop Ratio Comparison...")
        plot_drop_ratio_comparison(all_data, args.output_dir)
        print("[Plot 05] MAV Threshold Overlap per Layer...")
        plot_mav_overlap(all_data, args.output_dir)

    print(f"\nAll plots saved to: {args.output_dir}")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
