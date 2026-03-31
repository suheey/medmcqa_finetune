"""
visualize_elastic.py — Elastic Block-Pruning 결과 종합 시각화
────────────────────────────────────────────────────────────────────────────────
생성 그림 (모두 {output_dir}/elastic_plots/ 저장):

  Phase 1 분석:
    01_mlp_dim_heatmap.png       레이어 × dim 블록별 MAV 히트맵
    02_mlp_layer_bar.png         레이어별 near-zero 차원 비율
    03_attn_head_heatmap.png     레이어 × head norm 히트맵
    04_mlp_vs_attn_comparison.png MLP vs Attention 도메인 민감도 비교

  Phase 2-4 학습 곡선:
    05_loss_curves.png           CE loss / Sparsity loss / Total loss 시계열
    06_active_dims_trajectory.png 학습 중 active dim 수 변화
    07_mask_distribution.png     최종 epoch mask 값 분포 (레이어별)
    08_mask_heatmap_final.png    최종 mask 값 히트맵 (레이어 × dim 블록)

  Epoch-별 mask 스냅샷:
    09_mask_sparsity_per_epoch.png 에폭별 레이어당 active 비율 변화

  평가 결과:
    10_eval_metrics.png          eval_loss / eval_acc 에폭별 변화

  Phase 5 Pruning:
    11_pruning_report.png        레이어별 압축률 시각화

사용법:
  python viz/visualize_elastic.py \\
    --phase1_dir   elastic_results/phase1_medmcqa \\
    --phase24_dir  elastic_results/phase2_medmcqa_l0.01 \\
    --phase5_dir   elastic_results/phase5_pruned \\
    --output_dir   elastic_results/plots
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec

# Use a font that is guaranteed to exist on Linux servers (no Korean)
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = False

# CSV 읽기 헬퍼
import csv


def read_csv(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--phase1_dir",  default=None, help="Phase 1 결과 디렉토리")
    p.add_argument("--phase24_dir", default=None, help="Phase 2-4 학습 결과 디렉토리")
    p.add_argument("--phase5_dir",  default=None, help="Phase 5 pruning 결과 디렉토리")
    p.add_argument("--output_dir",  required=True)
    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 1 그림
# ═══════════════════════════════════════════════════════════════════════════════

def plot_mlp_dim_heatmap(phase1_dir: str, out_dir: str):
    """01: MLP intermediate dim 블록 MAV 히트맵 (레이어 × dim 블록)."""
    json_path = os.path.join(phase1_dir, "mlp_dim_mav.json")
    if not os.path.exists(json_path):
        return
    with open(json_path) as f:
        data = json.load(f)

    num_layers = max(int(k) for k in data.keys()) + 1
    sample_layer = data[next(iter(data))]
    n_dims = len(sample_layer["mav"])
    block  = 64   # 64차원씩 블록화
    n_blocks = n_dims // block

    mat = np.zeros((num_layers, n_blocks))
    for li_str, info in data.items():
        li = int(li_str)
        mav = np.array(info["mav"])
        for b in range(n_blocks):
            mat[li, b] = mav[b * block:(b + 1) * block].mean()

    # 정규화 (레이어별)
    mat_norm = mat / (mat.max(axis=1, keepdims=True) + 1e-8)

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    im0 = axes[0].imshow(mat, aspect="auto", cmap="hot_r", origin="upper")
    axes[0].set_title("MLP Intermediate MAV (absolute)", fontsize=13)
    axes[0].set_xlabel(f"Dimension Block (x{block})")
    axes[0].set_ylabel("Layer Index")
    plt.colorbar(im0, ax=axes[0], label="Mean Absolute Value")

    im1 = axes[1].imshow(mat_norm, aspect="auto", cmap="YlOrRd", origin="upper",
                          vmin=0, vmax=1)
    axes[1].set_title("MLP Intermediate MAV (per-layer normalized)", fontsize=13)
    axes[1].set_xlabel(f"Dimension Block (x{block})")
    axes[1].set_ylabel("Layer Index")
    plt.colorbar(im1, ax=axes[1], label="Normalized MAV")

    plt.suptitle("Phase 1: MLP Intermediate Activation — Which dims are domain-irrelevant?",
                 fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "01_mlp_dim_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  01_mlp_dim_heatmap.png saved")


def plot_mlp_layer_bar(phase1_dir: str, out_dir: str):
    """02: 레이어별 near-zero 차원 비율 막대 그래프."""
    rows = read_csv(os.path.join(phase1_dir, "mlp_layer_summary.csv"))
    if not rows:
        return

    layers = [int(r["layer_idx"]) for r in rows]
    p5  = [float(r["pct_below_5pct"])  for r in rows]
    p10 = [float(r["pct_below_10pct"]) for r in rows]

    x = np.arange(len(layers))
    width = 0.4

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width / 2, p5,  width, label="< 5% max MAV",  color="steelblue", alpha=0.85)
    ax.bar(x + width / 2, p10, width, label="< 10% max MAV", color="salmon",    alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels([f"L{l}" for l in layers], rotation=45)
    ax.set_ylabel("Fraction of dims (%)")
    ax.set_title("Phase 1: Near-zero MLP dims per layer\n"
                 "(higher = more dims can be pruned in that layer)", fontsize=12)
    ax.legend(); ax.set_ylim(0, 100)
    ax.axhline(50, color="gray", linestyle="--", alpha=0.5, label="50%")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "02_mlp_layer_bar.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  02_mlp_layer_bar.png saved")


def plot_attn_head_heatmap(phase1_dir: str, out_dir: str):
    """03: Attention head norm 히트맵."""
    rows = read_csv(os.path.join(phase1_dir, "attn_head_stats.csv"))
    if not rows:
        return

    layers = sorted(set(int(r["layer_idx"]) for r in rows))
    heads  = sorted(set(int(r["head_idx"])  for r in rows))

    mat = np.zeros((len(layers), len(heads)))
    for r in rows:
        li = layers.index(int(r["layer_idx"]))
        hi = heads.index(int(r["head_idx"]))
        mat[li, hi] = float(r["norm_mean"])

    mat_norm = mat / (mat.max(axis=1, keepdims=True) + 1e-8)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    im0 = axes[0].imshow(mat,      aspect="auto", cmap="Blues",  origin="upper")
    im1 = axes[1].imshow(mat_norm, aspect="auto", cmap="YlGnBu", origin="upper", vmin=0, vmax=1)
    for ax, im, title in zip(axes, [im0, im1],
                             ["Head Output Norm (absolute)", "Head Output Norm (per-layer normalized)"]):
        ax.set_xlabel("Head Index"); ax.set_ylabel("Layer Index")
        ax.set_title(title, fontsize=12)
        plt.colorbar(im, ax=ax)
    plt.suptitle("Phase 1: Attention Head Output Norm", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "03_attn_head_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  03_attn_head_heatmap.png saved")


def plot_mlp_vs_attn(phase1_dir: str, out_dir: str):
    """04: MLP vs Attention 도메인 민감도 비교."""
    mlp_rows  = read_csv(os.path.join(phase1_dir, "mlp_layer_summary.csv"))
    attn_rows = read_csv(os.path.join(phase1_dir, "attn_layer_summary.csv"))
    if not mlp_rows or not attn_rows:
        return

    layers   = [int(r["layer_idx"]) for r in mlp_rows]
    mlp_pct  = [float(r["pct_below_10pct"]) for r in mlp_rows]
    attn_pct = [float(r["pct_low_10pct"])   for r in attn_rows]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(layers, mlp_pct,  "o-", color="tomato",     label="MLP dim (< 10% max MAV)", lw=2)
    ax.plot(layers, attn_pct, "s-", color="dodgerblue", label="Attn head (< 10% max norm)", lw=2)
    ax.fill_between(layers, mlp_pct,  alpha=0.15, color="tomato")
    ax.fill_between(layers, attn_pct, alpha=0.15, color="dodgerblue")
    ax.set_xlabel("Layer Index"); ax.set_ylabel("Near-zero fraction (%)")
    ax.set_title("Phase 1: MLP vs Attention — which is less domain-relevant?\n"
                 "(higher = that component is less important for the domain)", fontsize=12)
    ax.legend(); ax.set_ylim(0, 100)
    ax.axhline(50, color="gray", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "04_mlp_vs_attn_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  04_mlp_vs_attn_comparison.png saved")


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 2-4 학습 곡선
# ═══════════════════════════════════════════════════════════════════════════════

def plot_loss_curves(phase24_dir: str, out_dir: str):
    """05: CE / Sparsity / Total loss 시계열."""
    rows = read_csv(os.path.join(phase24_dir, "elastic_metrics", "step_metrics.csv"))
    if not rows:
        return

    steps   = [int(r["step"])           for r in rows]
    ce      = [float(r["ce_loss"])      for r in rows]
    sparse  = [float(r["sparsity_loss"]) for r in rows]
    total   = [float(r["total_loss"])   for r in rows]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    axes[0].plot(steps, total,  color="purple",  lw=1.5, label="Total Loss")
    axes[1].plot(steps, ce,     color="steelblue", lw=1.5, label="CE Loss")
    axes[2].plot(steps, sparse, color="salmon",  lw=1.5, label="Sparsity (Σ mask)")

    for ax, label in zip(axes, ["Total Loss", "CE Loss", "Sparsity Loss (Σ|mask|)"]):
        ax.set_ylabel(label, fontsize=10)
        ax.legend(loc="upper right"); ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Step")
    plt.suptitle("Phase 2-4: Training Loss Curves\n(Sparsity Loss decreasing = more dims converging to 0)",
                 fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "05_loss_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  05_loss_curves.png saved")


def plot_active_dims_trajectory(phase24_dir: str, out_dir: str):
    """06: Active dim 수 변화 (step 별)."""
    rows = read_csv(os.path.join(phase24_dir, "elastic_metrics", "step_metrics.csv"))
    if not rows:
        return

    steps  = []
    active = []
    for r in rows:
        a = r.get("n_active_dims_total", "").strip()
        if a:
            steps.append(int(r["step"]))
            active.append(int(a))
    if not steps:
        return

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(steps, active, color="darkorange", lw=2)
    ax.fill_between(steps, active, alpha=0.2, color="darkorange")
    ax.set_xlabel("Step"); ax.set_ylabel("Active Dims")
    ax.set_title("Phase 2-4: MLP Active Dimension Count Over Training\n"
                 "(decreasing = unnecessary dims being eliminated)", fontsize=12)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "06_active_dims_trajectory.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  06_active_dims_trajectory.png saved")


def plot_mask_distribution(phase24_dir: str, out_dir: str):
    """07: 최종 epoch mask 값 분포 (레이어별 violin/histogram)."""
    import glob
    mask_dir = os.path.join(phase24_dir, "elastic_metrics", "epoch_masks")
    files = sorted(glob.glob(os.path.join(mask_dir, "epoch_*.json")))
    if not files:
        return

    # 마지막 epoch (mask_final.json 우선)
    final_path = os.path.join(phase24_dir, "elastic_metrics", "mask_final.json")
    if os.path.exists(final_path):
        with open(final_path) as f:
            data = json.load(f)
        layer_data = data["layers"]
    else:
        with open(files[-1]) as f:
            data = json.load(f)
        layer_data = data.get("layers", data)

    layers = sorted(layer_data.keys(), key=int)
    vals   = [np.clip(layer_data[li]["mask_values"], 0, None) for li in layers]

    fig, ax = plt.subplots(figsize=(16, 6))
    pos = list(range(1, len(layers) + 1))
    parts = ax.violinplot(vals, positions=pos, showmedians=True, showextrema=True)
    for pc in parts["bodies"]:
        pc.set_facecolor("steelblue"); pc.set_alpha(0.7)

    ax.axhline(0, color="red", linestyle="--", lw=1.5, label="threshold=0 (dead)")
    ax.set_xticks(pos)
    ax.set_xticklabels([f"L{li}" for li in layers], rotation=45)
    ax.set_ylabel("Mask value (clamp >= 0)")
    ax.set_title("Phase 2-4: Final MLP Mask Distribution (per layer)\n"
                 "(near 0 = eliminated by training, near 1 = important dim)", fontsize=12)
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "07_mask_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  07_mask_distribution.png saved")


def plot_mask_heatmap_final(phase24_dir: str, out_dir: str):
    """08: 최종 mask 값 히트맵 (레이어 × dim 블록)."""
    final_path = os.path.join(phase24_dir, "elastic_metrics", "mask_final.json")
    if not os.path.exists(final_path):
        return
    with open(final_path) as f:
        data = json.load(f)
    layer_data = data["layers"]
    layers = sorted(layer_data.keys(), key=int)

    n_layers = len(layers)
    sample = layer_data[layers[0]]["mask_values"]
    n_dims = len(sample)
    block  = max(1, n_dims // 128)   # 최대 128 블록
    n_blocks = n_dims // block

    mat = np.zeros((n_layers, n_blocks))
    for li_idx, li in enumerate(layers):
        mv = np.clip(layer_data[li]["mask_values"], 0, None)
        for b in range(n_blocks):
            mat[li_idx, b] = mv[b * block:(b + 1) * block].mean()

    fig, ax = plt.subplots(figsize=(18, 6))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", origin="upper", vmin=0, vmax=1)
    ax.set_yticks(range(n_layers))
    ax.set_yticklabels([f"L{li}" for li in layers])
    ax.set_xlabel(f"Dimension Block (× {block} dims)")
    ax.set_title("Phase 2-4: Final MLP Mask Heatmap\n"
                 "(red=0 pruned, green=1 kept)", fontsize=13)
    plt.colorbar(im, ax=ax, label="Mask value")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "08_mask_heatmap_final.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  08_mask_heatmap_final.png saved")


def plot_mask_sparsity_per_epoch(phase24_dir: str, out_dir: str):
    """09: 에폭별 레이어당 active 비율 변화."""
    import glob
    mask_dir = os.path.join(phase24_dir, "elastic_metrics", "epoch_masks")
    files = sorted(glob.glob(os.path.join(mask_dir, "epoch_*.json")))
    if len(files) < 2:
        return

    epoch_records = []
    for fpath in files:
        with open(fpath) as f:
            d = json.load(f)
        epoch = d.get("epoch", -1)
        if epoch < 0:
            continue
        layer_pct = {}
        for li, info in d.get("layers", {}).items():
            layer_pct[int(li)] = info.get("pct_active", 100.0)
        epoch_records.append((epoch, layer_pct))
    epoch_records.sort(key=lambda x: x[0])

    if not epoch_records:
        return

    epochs = [r[0] for r in epoch_records]
    all_layers = sorted({li for _, lp in epoch_records for li in lp.keys()})
    cmap = plt.cm.tab20

    fig, ax = plt.subplots(figsize=(13, 6))
    for idx, li in enumerate(all_layers):
        pcts = [lp.get(li, 100.0) for _, lp in epoch_records]
        color = cmap(idx % 20)
        ax.plot(epochs, pcts, "o-", color=color, lw=1.5,
                label=f"L{li}", markersize=4)

    ax.set_xlabel("Epoch"); ax.set_ylabel("Active Dim Ratio (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Phase 2-4: MLP Active Dimension Ratio per Layer per Epoch\n"
                 "(lower = more dims pruned in that layer)", fontsize=12)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left",
              ncol=1, fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "09_mask_sparsity_per_epoch.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  09_mask_sparsity_per_epoch.png saved")


def plot_eval_metrics(phase24_dir: str, out_dir: str):
    """10: eval_loss / eval_acc 에폭별 변화."""
    rows = read_csv(os.path.join(phase24_dir, "elastic_metrics", "eval_metrics.csv"))
    if not rows:
        return

    epochs = [float(r["epoch"])  for r in rows]
    losses = [float(r["eval_loss"]) for r in rows]
    accs   = []
    for r in rows:
        a = r.get("eval_acc", "").strip()
        accs.append(float(a) if a else None)
    has_acc = any(a is not None for a in accs)

    n_plots = 2 if has_acc else 1
    fig, axes = plt.subplots(n_plots, 1, figsize=(11, 4 * n_plots), sharex=True)
    if n_plots == 1:
        axes = [axes]

    axes[0].plot(epochs, losses, "o-", color="steelblue", lw=2, label="Eval Loss")
    axes[0].set_ylabel("Eval Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

    if has_acc:
        ep_acc = [e for e, a in zip(epochs, accs) if a is not None]
        ac_acc = [a for a in accs if a is not None]
        axes[1].plot(ep_acc, ac_acc, "s-", color="darkorange", lw=2, label="MC Accuracy (%)")
        axes[1].set_ylabel("Accuracy (%)")
        axes[1].set_xlabel("Epoch")
        axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.suptitle("Phase 2-4: Eval Loss / MC Accuracy over Epochs\n"
                 "(check whether accuracy is preserved despite sparsity penalty)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "10_eval_metrics.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  10_eval_metrics.png saved")


def plot_pruning_report(phase5_dir: str, out_dir: str):
    """11: Phase 5 레이어별 압축률."""
    report_path = os.path.join(phase5_dir, "pruning_report.json")
    if not os.path.exists(report_path):
        return
    with open(report_path) as f:
        report = json.load(f)

    layers = sorted(report["layers"].keys(), key=int)
    orig   = [report["layers"][li]["n_original"] for li in layers]
    keep   = [report["layers"][li]["n_keep"]     for li in layers]
    pruned = [o - k for o, k in zip(orig, keep)]
    ratio  = [report["layers"][li]["keep_ratio_pct"] for li in layers]

    x = np.arange(len(layers))
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    # stacked bar
    axes[0].bar(x, keep,   label="kept dims",   color="steelblue")
    axes[0].bar(x, pruned, bottom=keep, label="pruned dims", color="salmon", alpha=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"L{li}" for li in layers], rotation=45)
    axes[0].set_ylabel("Intermediate Dimensions")
    axes[0].set_title("Phase 5: MLP Pruning Result per Layer")
    axes[0].legend(); axes[0].grid(alpha=0.3, axis="y")

    # keep ratio
    axes[1].bar(x, ratio, color="mediumseagreen", alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"L{li}" for li in layers], rotation=45)
    axes[1].set_ylabel("Keep Ratio (%)")
    axes[1].set_ylim(0, 105)
    axes[1].axhline(
        report.get("summary", {}).get("overall_keep_ratio_pct", 100),
        color="red", linestyle="--", lw=1.5,
        label=f"avg {report.get('summary', {}).get('overall_keep_ratio_pct', 0):.1f}%"
    )
    axes[1].legend(); axes[1].grid(alpha=0.3, axis="y")
    plt.suptitle(
        f"Phase 5: Elastic Pruning Summary\n"
        f"Overall MLP keep ratio: "
        f"{report.get('summary', {}).get('overall_keep_ratio_pct', 0):.1f}%  "
        f"(compression {report.get('summary', {}).get('overall_compression', 0):.1f}%)",
        fontsize=13
    )
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "11_pruning_report.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  11_pruning_report.png saved")


# ═══════════════════════════════════════════════════════════════════════════════
# main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    print(f"[Viz] Output directory: {out_dir}")

    if args.phase1_dir and os.path.isdir(args.phase1_dir):
        print("[Viz] Generating Phase 1 plots...")
        plot_mlp_dim_heatmap(args.phase1_dir,  out_dir)
        plot_mlp_layer_bar(args.phase1_dir,    out_dir)
        plot_attn_head_heatmap(args.phase1_dir, out_dir)
        plot_mlp_vs_attn(args.phase1_dir,       out_dir)
    else:
        print("[Viz] phase1_dir not found -> skipping Phase 1 plots")

    if args.phase24_dir and os.path.isdir(args.phase24_dir):
        print("[Viz] Generating Phase 2-4 plots...")
        plot_loss_curves(args.phase24_dir,             out_dir)
        plot_active_dims_trajectory(args.phase24_dir,  out_dir)
        plot_mask_distribution(args.phase24_dir,       out_dir)
        plot_mask_heatmap_final(args.phase24_dir,      out_dir)
        plot_mask_sparsity_per_epoch(args.phase24_dir, out_dir)
        plot_eval_metrics(args.phase24_dir,            out_dir)
    else:
        print("[Viz] phase24_dir not found -> skipping Phase 2-4 plots")

    if args.phase5_dir and os.path.isdir(args.phase5_dir):
        print("[Viz] Generating Phase 5 plots...")
        plot_pruning_report(args.phase5_dir, out_dir)
    else:
        print("[Viz] phase5_dir not found -> skipping Phase 5 plots")

    print(f"\n[Viz] Done! Plots saved to: {out_dir}")


if __name__ == "__main__":
    main()
