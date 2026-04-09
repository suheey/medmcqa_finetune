"""
plot_joint_a_analysis.py

Joint_A (MLP + Attention) pruning 방법론 시각화.

생성 plots:
  01_joint_a_method_overview.png     — MLP vs Attn 방법론 개요 (구조 다이어그램)
  02_joint_a_mlp_per_layer.png       — MLP per-layer drop% across different global drops
  03_joint_a_attn_kv_heatmap.png     — Attention KV group selection heatmap (drop70%)
  04_joint_a_param_budget.png        — 파라미터 감소량: MLP vs Attn vs Total
  05_joint_a_vs_mlponly.png          — Joint_A vs MLP-only 방법 비교

Usage:
    python viz/plot_joint_a_analysis.py
    python viz/plot_joint_a_analysis.py --dataset medmcqa --drop 70
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np

JOINT_BASE  = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/output/joint/stratA"
ELASTIC_BASE= "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/output/elastic/method/gaussian_3q"
OUT_DIR     = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/plots/joint_a_analysis"


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_all_joint_data(dataset):
    """모든 mlp drop% 수준의 joint_layer_data.json 로드."""
    pattern = os.path.join(JOINT_BASE, dataset, "mlp*pct_*", "joint_layer_data.json")
    files = sorted(glob.glob(pattern))
    results = {}
    for f in files:
        d = json.load(open(f))
        drop = int(d["mlp_drop_pct"])
        results[drop] = d
    return results


def load_elastic_report(dataset, drop_pct):
    """elastic MLP-only pruning_report 로드 (비교용)."""
    pattern = os.path.join(ELASTIC_BASE, dataset, f"drop{drop_pct}pct*", "pruning_report.json")
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    return json.load(open(files[0]))


# ─────────────────────────────────────────────────────────────────────────────
# Plot 1: Method Overview
# ─────────────────────────────────────────────────────────────────────────────

def plot_method_overview(out_dir):
    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor("#F8F9FA")

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.4)

    # ── Panel A: Overall strategy ──────────────────────────────────────────
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 3)
    ax_a.axis("off")

    ax_a.text(5, 2.7, "Joint_A: MLP Width Pruning + Attention Head Pruning",
              ha="center", va="top", fontsize=16, fontweight="bold", color="#1A237E")

    # Input box
    ax_a.add_patch(mpatches.FancyBboxPatch((0.2, 1.3), 1.2, 0.8,
        boxstyle="round,pad=0.1", facecolor="#E3F2FD", edgecolor="#1565C0", lw=2))
    ax_a.text(0.8, 1.7, "Input\nPrompt", ha="center", va="center", fontsize=10, fontweight="bold")

    # Transformer layer box
    for i, (x, label) in enumerate([(2.2, "Layer 0"), (3.5, "Layer 1"), (4.8, "..."), (6.1, "Layer 15")]):
        color = "#E8F5E9" if i == 0 else ("#FFF3E0" if i == 1 else ("#FAFAFA" if i == 2 else "#E8F5E9"))
        if label != "...":
            ax_a.add_patch(mpatches.FancyBboxPatch((x, 1.0), 1.1, 1.2,
                boxstyle="round,pad=0.1", facecolor=color, edgecolor="#555", lw=1.5))
            ax_a.text(x + 0.55, 1.85, label, ha="center", va="center", fontsize=9, fontweight="bold")
            ax_a.text(x + 0.55, 1.55, "Attn", ha="center", va="center", fontsize=8,
                      color="#B71C1C", fontweight="bold")
            ax_a.text(x + 0.55, 1.3, "MLP", ha="center", va="center", fontsize=8,
                      color="#1565C0", fontweight="bold")
            # arrows between layers
            if i < 3 and label != "...":
                ax_a.annotate("", xy=(x + 1.1, 1.6), xytext=(x + 1.15, 1.6),
                              arrowprops=dict(arrowstyle="->", color="#555", lw=1.5))
        else:
            ax_a.text(x + 0.3, 1.6, "···", ha="center", va="center", fontsize=18, color="#888")

    # Output box
    ax_a.add_patch(mpatches.FancyBboxPatch((7.6, 1.3), 1.2, 0.8,
        boxstyle="round,pad=0.1", facecolor="#F3E5F5", edgecolor="#6A1B9A", lw=2))
    ax_a.text(8.2, 1.7, "Output\nLogits", ha="center", va="center", fontsize=10, fontweight="bold")

    # arrows
    ax_a.annotate("", xy=(2.2, 1.6), xytext=(1.4, 1.6),
                  arrowprops=dict(arrowstyle="->", color="#555", lw=2))
    ax_a.annotate("", xy=(7.6, 1.6), xytext=(7.2, 1.6),
                  arrowprops=dict(arrowstyle="->", color="#555", lw=2))

    # Labels
    ax_a.text(0.8, 0.9, "Strategy A Formula:\nattn_drop = mlp_drop × 0.25",
              ha="center", va="top", fontsize=9.5, color="#555",
              bbox=dict(boxstyle="round", fc="#FFF9C4", ec="#F57F17", alpha=0.9))

    ax_a.text(9.2, 2.4,
              "MLP neurons pruned\nper layer (gaussian_3q)\n→ variable drop per layer",
              ha="left", va="top", fontsize=9, color="#1565C0",
              bbox=dict(boxstyle="round", fc="#E3F2FD", ec="#1565C0", alpha=0.9))
    ax_a.text(9.2, 1.4,
              "Attn KV groups pruned\nper layer (uniform)\n→ 1 group removed every layer",
              ha="left", va="top", fontsize=9, color="#B71C1C",
              bbox=dict(boxstyle="round", fc="#FFEBEE", ec="#B71C1C", alpha=0.9))

    # ── Panel B: GQA structure ────────────────────────────────────────────
    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.set_xlim(0, 8)
    ax_b.set_ylim(-0.5, 5.5)
    ax_b.axis("off")
    ax_b.set_title("Llama-3.2-1B GQA Structure\n(per layer)", fontsize=11, fontweight="bold")

    kv_colors = ["#E53935", "#FB8C00", "#FDD835", "#43A047",
                 "#00ACC1", "#1E88E5", "#8E24AA", "#6D4C41"]
    kv_labels = [f"KV{g}" for g in range(8)]

    for g in range(8):
        x = g * 0.95 + 0.2
        ax_b.add_patch(mpatches.FancyBboxPatch((x, 3.5), 0.8, 0.6,
            boxstyle="round,pad=0.05", facecolor=kv_colors[g], alpha=0.85, edgecolor="white", lw=1.5))
        ax_b.text(x + 0.4, 3.8, kv_labels[g], ha="center", va="center",
                  fontsize=7.5, fontweight="bold", color="white")

        # 4 Q heads per KV group
        for q in range(4):
            qx = g * 0.95 + q * 0.19 + 0.2
            ax_b.add_patch(mpatches.FancyBboxPatch((qx, 2.2), 0.16, 0.5,
                boxstyle="round,pad=0.02", facecolor=kv_colors[g], alpha=0.45, edgecolor="white", lw=0.8))
            ax_b.text(qx + 0.08, 2.45, f"Q{g*4+q}", ha="center", va="center", fontsize=5.5)
            ax_b.annotate("", xy=(qx + 0.08, 2.7), xytext=(x + 0.4, 3.5),
                          arrowprops=dict(arrowstyle="-", color=kv_colors[g], lw=0.8, alpha=0.6))

    ax_b.text(3.8, 4.4, "8 KV heads\n(shared)", ha="center", va="center", fontsize=9,
              fontweight="bold", color="#333")
    ax_b.text(3.8, 1.9, "32 Q heads\n(4 per KV group)", ha="center", va="center",
              fontsize=9, fontweight="bold", color="#333")
    ax_b.text(3.8, 1.2,
              "Remove 1 KV group → removes 4 Q heads\n(can't remove individual Q heads in GQA)",
              ha="center", va="center", fontsize=9, color="#B71C1C",
              bbox=dict(boxstyle="round", fc="#FFEBEE", ec="#B71C1C", alpha=0.9))

    # Mark group 7 as example removal
    ax_b.add_patch(mpatches.FancyBboxPatch((7*0.95+0.2-0.05, 3.45), 0.9, 0.75,
        boxstyle="round,pad=0.05", facecolor="none", edgecolor="red", lw=2.5, linestyle="--"))
    ax_b.text(7*0.95+0.65, 3.1, "← example:\nremove this", ha="center", va="top",
              fontsize=7.5, color="red", fontweight="bold")

    # ── Panel C: MLP scoring ──────────────────────────────────────────────
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.axis("off")
    ax_c.set_title("MLP Neuron Scoring (MAV)", fontsize=11, fontweight="bold")

    steps = [
        ("1. Forward pass\n500 training samples", "#E3F2FD", "#1565C0"),
        ("2. Hook on down_proj input\n[B, T, 8192 neurons]", "#E8F5E9", "#2E7D32"),
        ("3. score[i] = mean |x_i|\n(over B, T dimensions)", "#FFF3E0", "#E65100"),
        ("4. Sort neurons by score\nRemove bottom N (gaussian_3q budget)", "#F3E5F5", "#6A1B9A"),
        ("5. Physically shrink\ngate/up/down_proj weights", "#FCE4EC", "#B71C1C"),
    ]
    for i, (text, fc, ec) in enumerate(steps):
        y = 4.5 - i * 0.9
        ax_c.add_patch(mpatches.FancyBboxPatch((0.1, y - 0.35), 4.8, 0.65,
            boxstyle="round,pad=0.1", facecolor=fc, edgecolor=ec, lw=1.5))
        ax_c.text(2.5, y, text, ha="center", va="center", fontsize=9, color="#333")
        if i < 4:
            ax_c.annotate("", xy=(2.5, y - 0.35), xytext=(2.5, y - 0.55),
                          arrowprops=dict(arrowstyle="->", color="#888", lw=1.5))
    ax_c.set_xlim(0, 5); ax_c.set_ylim(0, 5)

    # ── Panel D: Attn scoring ──────────────────────────────────────────────
    ax_d = fig.add_subplot(gs[1, 2])
    ax_d.axis("off")
    ax_d.set_title("Attention Head Scoring\n(KV group activation)", fontsize=11, fontweight="bold")

    steps2 = [
        ("1. Forward pass\n500 training samples", "#FFEBEE", "#B71C1C"),
        ("2. Hook on o_proj input\n[B, T, 32*64]", "#FFF3E0", "#E65100"),
        ("3. Reshape → [B, T, 32, 64]\nper-head importance = mean |x|", "#FFF8E1", "#F57F17"),
        ("4. Average 4 Q heads\n→ KV group importance [8]", "#E8F5E9", "#2E7D32"),
        ("5. Remove 1 lowest group\n(Strategy A: uniform across layers)", "#FCE4EC", "#B71C1C"),
    ]
    for i, (text, fc, ec) in enumerate(steps2):
        y = 4.5 - i * 0.9
        ax_d.add_patch(mpatches.FancyBboxPatch((0.1, y - 0.35), 4.8, 0.65,
            boxstyle="round,pad=0.1", facecolor=fc, edgecolor=ec, lw=1.5))
        ax_d.text(2.5, y, text, ha="center", va="center", fontsize=9, color="#333")
        if i < 4:
            ax_d.annotate("", xy=(2.5, y - 0.35), xytext=(2.5, y - 0.55),
                          arrowprops=dict(arrowstyle="->", color="#888", lw=1.5))
    ax_d.set_xlim(0, 5); ax_d.set_ylim(0, 5)

    fig.suptitle("Joint_A Pruning: Two Independent Scores, One Combined Model",
                 fontsize=14, fontweight="bold", y=1.01, color="#1A237E")
    fig.tight_layout()
    path = os.path.join(out_dir, "01_joint_a_method_overview.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2: MLP per-layer drop across different global drops
# ─────────────────────────────────────────────────────────────────────────────

def plot_mlp_per_layer(all_data, dataset, drop_highlight, out_dir):
    drops_available = sorted(all_data.keys())
    n_layers = all_data[drops_available[0]]["num_layers"]
    layers = list(range(n_layers))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    cmap = plt.cm.plasma
    colors = {d: cmap(i / max(1, len(drops_available) - 1))
              for i, d in enumerate(drops_available)}

    # Left: per-layer MLP drop% curves
    ax = axes[0]
    for d in drops_available:
        ld = all_data[d]["layers"]
        drops = [ld[str(li)]["mlp_drop_pct"] for li in layers]
        lw = 3.0 if d == drop_highlight else 1.2
        ls = "-" if d == drop_highlight else "--"
        alpha = 1.0 if d == drop_highlight else 0.55
        ax.plot(layers, drops, color=colors[d], linewidth=lw, linestyle=ls,
                alpha=alpha, label=f"mlp_drop={d}%")
        if d == drop_highlight:
            for li, dp in enumerate(drops):
                if li % 3 == 0:
                    ax.annotate(f"{dp:.0f}%", (li, dp), textcoords="offset points",
                                xytext=(0, 7), ha="center", fontsize=7.5,
                                color=colors[d], fontweight="bold")

    ax.set_title(f"MLP Actual Drop% per Layer\n(gaussian_3q — {dataset.upper()})",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Layer Index"); ax.set_ylabel("Actual Drop %")
    ax.set_xticks(layers); ax.set_xticklabels([f"L{li}" for li in layers], fontsize=8, rotation=45)
    ax.set_ylim(0, 105); ax.grid(linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper left", ncol=2)
    ax.axhline(drop_highlight, color="gray", linestyle=":", lw=1.2,
               label=f"global target {drop_highlight}%")

    # Annotation bands
    ax.axvspan(-0.5, 4.5, alpha=0.06, color="green", label="early (light drop)")
    ax.axvspan(7.5, 13.5, alpha=0.06, color="red",   label="late (heavy drop)")
    ax.text(2, 95, "Early layers\n(protected)", ha="center", fontsize=8.5,
            color="#2E7D32", fontweight="bold")
    ax.text(10.5, 95, "Late layers\n(heavily pruned)", ha="center", fontsize=8.5,
            color="#B71C1C", fontweight="bold")

    # Right: kept neuron count for drop_highlight
    ax2 = axes[1]
    ld = all_data[drop_highlight]["layers"]
    orig = all_data[drop_highlight]["intermediate_size"]
    keeps = [ld[str(li)]["mlp_keep_count"] for li in layers]
    drop_pcts = [ld[str(li)]["mlp_drop_pct"] for li in layers]

    bar_colors = ["#B71C1C" if dp >= 90 else
                  "#E65100" if dp >= 60 else
                  "#F57F17" if dp >= 30 else
                  "#2E7D32" for dp in drop_pcts]

    bars = ax2.bar(layers, keeps, color=bar_colors, alpha=0.85, edgecolor="white")
    ax2.axhline(orig, color="gray", linestyle="--", lw=1.2, label=f"original ({orig:,})")

    for bar, k, dp in zip(bars, keeps, drop_pcts):
        ax2.text(bar.get_x() + bar.get_width()/2, k + 60,
                 f"{k:,}\n({100-dp:.0f}%)", ha="center", va="bottom",
                 fontsize=6.5, fontweight="bold", rotation=40)

    ax2.set_title(f"MLP Kept Neuron Count per Layer\n(global drop={drop_highlight}%)",
                  fontsize=12, fontweight="bold")
    ax2.set_xlabel("Layer Index"); ax2.set_ylabel("# Kept Neurons")
    ax2.set_xticks(layers); ax2.set_xticklabels([f"L{li}" for li in layers], fontsize=8, rotation=45)
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    legend_handles = [
        mpatches.Patch(color="#2E7D32", alpha=0.85, label="<30% drop (light)"),
        mpatches.Patch(color="#F57F17", alpha=0.85, label="30-60% drop"),
        mpatches.Patch(color="#E65100", alpha=0.85, label="60-90% drop"),
        mpatches.Patch(color="#B71C1C", alpha=0.85, label=">90% drop (heavy)"),
    ]
    ax2.legend(handles=legend_handles, fontsize=8.5, loc="upper right")

    fig.suptitle(f"Joint_A — MLP Pruning Detail ({dataset.upper()})",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = os.path.join(out_dir, "02_joint_a_mlp_per_layer.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Plot 3: Attention KV group selection heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_attn_kv_heatmap(all_data, dataset, drop_highlight, out_dir):
    d = all_data[drop_highlight]
    n_layers  = d["num_layers"]
    num_kv    = d["num_kv_heads"]
    n_remove  = d["n_remove_kv"]
    attn_drop = d["attn_drop_pct"]
    layers    = list(range(n_layers))

    # Build binary matrix: 1=kept, 0=dropped
    matrix = np.ones((n_layers, num_kv))
    dropped_per_layer = []
    for li in layers:
        keep_set = set(d["layers"][str(li)]["attn_keep_groups"])
        removed = [g for g in range(num_kv) if g not in keep_set]
        dropped_per_layer.append(removed)
        for g in removed:
            matrix[li, g] = 0

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # ── Left: heatmap ──────────────────────────────────────────────────────
    ax = axes[0]
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1,
                   aspect="auto", interpolation="nearest")

    ax.set_xticks(range(num_kv))
    ax.set_xticklabels([f"KV{g}\n(Q{g*4}~{g*4+3})" for g in range(num_kv)], fontsize=9)
    ax.set_yticks(range(n_layers))
    ax.set_yticklabels([f"L{li}" for li in layers], fontsize=9)
    ax.set_xlabel("KV Group (each = 4 Q heads)", fontsize=11)
    ax.set_ylabel("Layer", fontsize=11)

    # Annotate each cell
    for li in range(n_layers):
        for g in range(num_kv):
            val = matrix[li, g]
            text = "KEPT" if val == 1 else "DROP"
            color = "#333" if val == 1 else "white"
            ax.text(g, li, text, ha="center", va="center",
                    fontsize=7.5, color=color, fontweight="bold" if val == 0 else "normal")

    ax.set_title(
        f"Attention KV Group Selection Heatmap\n"
        f"global MLP drop={drop_highlight}%  |  attn_drop={attn_drop:.1f}%  |  "
        f"remove {n_remove}/8 KV groups per layer\n"
        f"Green=KEPT, Red=DROPPED",
        fontsize=11, fontweight="bold"
    )
    plt.colorbar(im, ax=ax, shrink=0.6, label="1=Kept / 0=Dropped")

    # ── Right: per-layer removed group + explanation ───────────────────────
    ax2 = axes[1]
    ax2.set_xlim(0, 8)
    ax2.set_ylim(-0.5, n_layers + 1)
    ax2.axis("off")
    ax2.set_title(
        f"Which KV Group is Removed? (mlp_drop={drop_highlight}%)\n"
        f"Each layer independently removes the LOWEST-importance group",
        fontsize=11, fontweight="bold"
    )

    kv_colors = ["#E53935", "#FB8C00", "#FDD835", "#43A047",
                 "#00ACC1", "#1E88E5", "#8E24AA", "#6D4C41"]

    for li in range(n_layers):
        y = n_layers - 1 - li
        ax2.text(-0.3, y, f"L{li:2d}", ha="right", va="center",
                 fontsize=9, fontweight="bold")
        for g in range(num_kv):
            kept = g in set(d["layers"][str(li)]["attn_keep_groups"])
            ax2.add_patch(mpatches.FancyBboxPatch(
                (g * 0.95 + 0.05, y - 0.35), 0.85, 0.7,
                boxstyle="round,pad=0.05",
                facecolor=kv_colors[g] if kept else "#EEEEEE",
                edgecolor="red" if not kept else "white",
                lw=2.5 if not kept else 0.8,
                alpha=0.85 if kept else 0.5,
            ))
            ax2.text(g * 0.95 + 0.475, y,
                     f"KV{g}" if kept else f"KV{g}\nDROP",
                     ha="center", va="center",
                     fontsize=6.5 if kept else 6,
                     color="white" if kept else "#B71C1C",
                     fontweight="bold" if not kept else "normal")

    # column headers
    for g in range(num_kv):
        ax2.text(g * 0.95 + 0.475, n_layers + 0.3, f"KV{g}",
                 ha="center", va="center", fontsize=8.5, fontweight="bold",
                 color=kv_colors[g])

    # summary text
    # Count how often each group was removed
    remove_count = np.zeros(num_kv, dtype=int)
    for li in range(n_layers):
        for g in dropped_per_layer[li]:
            remove_count[g] += 1

    most_removed = np.argmax(remove_count)
    least_removed = np.argmin(remove_count)
    summary = (
        f"Summary ({n_layers} layers):\n"
        f"  Most removed: KV{most_removed} ({remove_count[most_removed]}x)\n"
        f"  Least removed: KV{least_removed} ({remove_count[least_removed]}x)\n"
        f"  Strategy: lowest o_proj activation importance"
    )
    ax2.text(4, -0.2, summary, ha="center", va="top", fontsize=9,
             bbox=dict(boxstyle="round", fc="#FFF9C4", ec="#F57F17", alpha=0.9))

    fig.suptitle(f"Joint_A Attention Head Pruning — {dataset.upper()} drop{drop_highlight}%",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = os.path.join(out_dir, "03_joint_a_attn_kv_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Plot 4: Parameter budget split MLP vs Attn vs Total
# ─────────────────────────────────────────────────────────────────────────────

def plot_param_budget(all_data, dataset, out_dir):
    # Llama-3.2-1B config
    H      = 2048
    I_orig = 8192
    num_q  = 32
    num_kv = 8
    hd     = H // num_q   # 64
    n_layers = 16
    vocab    = 32000

    emb = vocab * H
    mlp_orig_per_layer  = 3 * I_orig * H
    attn_orig_per_layer = (num_q + num_kv * 2) * hd * H + num_q * hd * H
    mlp_orig_total  = mlp_orig_per_layer  * n_layers
    attn_orig_total = attn_orig_per_layer * n_layers

    drops = sorted(all_data.keys())
    mlp_remaining  = []
    attn_remaining = []
    total_remaining = []

    for d in drops:
        ld = all_data[d]["layers"]
        n_rem = all_data[d]["n_remove_kv"]
        group_sz = num_q // num_kv

        mlp_after = sum(
            3 * ld[str(li)]["mlp_keep_count"] * H
            for li in range(n_layers)
        )
        n_kv_new = num_kv - n_rem
        n_q_new  = n_kv_new * group_sz
        attn_per = (n_q_new + n_kv_new * 2) * hd * H + n_q_new * hd * H
        attn_after = attn_per * n_layers

        total_after = mlp_after + attn_after + emb
        total_orig  = mlp_orig_total + attn_orig_total + emb

        mlp_remaining.append(mlp_after / mlp_orig_total * 100)
        attn_remaining.append(attn_after / attn_orig_total * 100)
        total_remaining.append(total_after / total_orig * 100)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    x = np.arange(len(drops))
    width = 0.25

    # Left: remaining% per component
    ax = axes[0]
    ax.bar(x - width, mlp_remaining,  width, label="MLP remaining %",  color="#1E88E5", alpha=0.85)
    ax.bar(x,          attn_remaining, width, label="Attn remaining %", color="#E53935", alpha=0.85)
    ax.bar(x + width,  total_remaining,width, label="Total remaining %",color="#43A047", alpha=0.85)

    for i, (m, a, t) in enumerate(zip(mlp_remaining, attn_remaining, total_remaining)):
        ax.text(i - width, m + 0.5, f"{m:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#1E88E5")
        ax.text(i,         a + 0.5, f"{a:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#E53935")
        ax.text(i + width, t + 0.5, f"{t:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#43A047", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"mlp_drop\n{d}%" for d in drops], fontsize=9)
    ax.set_ylabel("Remaining parameters %")
    ax.set_ylim(0, 115)
    ax.set_title(f"Parameter Remaining % by Component\n(Joint_A, {dataset.upper()})",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax.text(len(drops) - 0.5, 108,
            "Attn always removes\n1/8 KV groups = 12.5%\n→ Attn remaining ≈ 75%",
            ha="center", fontsize=8.5, color="#E53935",
            bbox=dict(boxstyle="round", fc="#FFEBEE", ec="#E53935", alpha=0.8))

    # Right: absolute parameter counts
    ax2 = axes[1]
    mlp_orig_M  = mlp_orig_total  / 1e6
    attn_orig_M = attn_orig_total / 1e6
    emb_M       = emb / 1e6

    mlp_after_M  = [mlp_orig_M  * r / 100 for r in mlp_remaining]
    attn_after_M = [attn_orig_M * r / 100 for r in attn_remaining]

    ax2.bar(x - width/2, mlp_after_M,  width, color="#1E88E5", alpha=0.85, label="MLP (after)")
    ax2.bar(x + width/2, attn_after_M, width, color="#E53935", alpha=0.85, label="Attn (after)")
    ax2.axhline(mlp_orig_M,  color="#1E88E5", linestyle="--", lw=1.5, alpha=0.5,
                label=f"MLP orig ({mlp_orig_M:.0f}M)")
    ax2.axhline(attn_orig_M, color="#E53935", linestyle="--", lw=1.5, alpha=0.5,
                label=f"Attn orig ({attn_orig_M:.0f}M)")

    for i, (m, a) in enumerate(zip(mlp_after_M, attn_after_M)):
        ax2.text(i - width/2, m + 2, f"{m:.0f}M", ha="center", va="bottom", fontsize=7.5,
                 color="#1E88E5", fontweight="bold")
        ax2.text(i + width/2, a + 2, f"{a:.0f}M", ha="center", va="bottom", fontsize=7.5,
                 color="#E53935", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"mlp_drop\n{d}%" for d in drops], fontsize=9)
    ax2.set_ylabel("Parameters (M)")
    ax2.set_title(f"Absolute Parameter Count After Pruning\n(Embedding {emb_M:.0f}M not shown)",
                  fontsize=12, fontweight="bold")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(f"Joint_A Parameter Budget Analysis — {dataset.upper()}",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = os.path.join(out_dir, "04_joint_a_param_budget.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Plot 5: Joint_A vs MLP-only comparison
# ─────────────────────────────────────────────────────────────────────────────

def plot_vs_mlponly(all_data, dataset, drop_highlight, elastic_report, out_dir):
    d = all_data[drop_highlight]
    n_layers = d["num_layers"]
    layers   = list(range(n_layers))

    # MLP drop per layer — joint_A
    joint_mlp_drops = [d["layers"][str(li)]["mlp_drop_pct"] for li in layers]
    joint_mlp_keeps = [d["layers"][str(li)]["mlp_keep_count"] for li in layers]

    # MLP drop per layer — elastic MLP-only (from pruning_report)
    if elastic_report and "layers" in elastic_report:
        elastic_mlp_drops = [
            100 - elastic_report["layers"][str(li)]["keep_ratio_pct"]
            for li in layers
        ]
        elastic_mlp_keeps = [elastic_report["layers"][str(li)]["n_keep"] for li in layers]
    else:
        elastic_mlp_drops = joint_mlp_drops[:]
        elastic_mlp_keeps = joint_mlp_keeps[:]

    # Attn — joint has 1 group removed per layer; MLP-only has none
    n_remove = d["n_remove_kv"]
    attn_drop_per_layer = [n_remove / 8 * 100] * n_layers   # uniform 12.5%
    attn_zero_per_layer = [0.0] * n_layers

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # ── A: MLP drop% comparison ────────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(layers, elastic_mlp_drops, color="#1E88E5", lw=2.5, marker="o", ms=5,
            label="MLP-only (gaussian_3q)")
    ax.plot(layers, joint_mlp_drops,   color="#E53935", lw=2.5, marker="s", ms=5,
            linestyle="--", label="Joint_A MLP component")

    max_diff = max(abs(j - e) for j, e in zip(joint_mlp_drops, elastic_mlp_drops))
    if max_diff < 2.0:
        ax.text(8, 50, f"MLP curves nearly identical\n(max diff = {max_diff:.2f}%)",
                ha="center", fontsize=10, color="#555",
                bbox=dict(boxstyle="round", fc="#E8F5E9", ec="#2E7D32"))

    ax.set_title("MLP Drop% per Layer\n(Joint_A vs MLP-only)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Layer"); ax.set_ylabel("Drop %")
    ax.set_xticks(layers); ax.set_xticklabels([f"L{l}" for l in layers], fontsize=8, rotation=45)
    ax.set_ylim(0, 110); ax.grid(linestyle="--", alpha=0.35); ax.legend(fontsize=9)

    # ── B: Attn drop% ─────────────────────────────────────────────────────
    ax2 = axes[0, 1]
    ax2.bar(np.array(layers) - 0.2, attn_zero_per_layer, 0.4,
            color="#1E88E5", alpha=0.85, label="MLP-only (no attn pruning)")
    ax2.bar(np.array(layers) + 0.2, attn_drop_per_layer, 0.4,
            color="#E53935", alpha=0.85, label=f"Joint_A (remove {n_remove}/8 KV groups)")

    ax2.set_title(f"Attention Drop% per Layer\n(uniform {attn_drop_per_layer[0]:.1f}% in Joint_A)",
                  fontsize=11, fontweight="bold")
    ax2.set_xlabel("Layer"); ax2.set_ylabel("Attn Drop %")
    ax2.set_xticks(layers); ax2.set_xticklabels([f"L{l}" for l in layers], fontsize=8, rotation=45)
    ax2.set_ylim(0, 30)
    ax2.axhline(attn_drop_per_layer[0], color="#E53935", linestyle=":", lw=2,
                label=f"{attn_drop_per_layer[0]:.1f}% actual attn drop")
    ax2.grid(axis="y", linestyle="--", alpha=0.35); ax2.legend(fontsize=9)
    ax2.text(8, 20,
             f"Strategy A:\nattn_drop = mlp_drop × 0.25\n= {drop_highlight} × 0.25 = {drop_highlight*0.25:.1f}%\n"
             f"→ round(8 × {drop_highlight*0.25/100:.3f}) = {n_remove} KV group(s)\n"
             f"→ actual = {n_remove}/8 = {n_remove/8*100:.1f}%",
             ha="center", fontsize=9,
             bbox=dict(boxstyle="round", fc="#FFEBEE", ec="#E53935", alpha=0.9))

    # ── C: 총 parameter remaining% ────────────────────────────────────────
    ax3 = axes[1, 0]
    H      = 2048; I_orig = 8192; num_q = 32; num_kv = 8; hd = H // num_q
    vocab  = 32000; emb = vocab * H

    mlp_orig  = 3 * I_orig * H * n_layers
    attn_orig = ((num_q + num_kv * 2) * hd * H + num_q * hd * H) * n_layers

    # MLP-only: only MLP pruned
    mlp_after_e  = sum(3 * elastic_mlp_keeps[li] * H for li in layers)
    total_e = mlp_after_e + attn_orig + emb
    total_orig = mlp_orig + attn_orig + emb

    # Joint_A: MLP + Attn pruned
    mlp_after_j  = sum(3 * joint_mlp_keeps[li] * H for li in layers)
    n_kv_new = num_kv - n_remove
    n_q_new  = n_kv_new * (num_q // num_kv)
    attn_after = ((n_q_new + n_kv_new * 2) * hd * H + n_q_new * hd * H) * n_layers
    total_j = mlp_after_j + attn_after + emb

    categories = ["MLP\nparams", "Attn\nparams", "Emb\nparams", "TOTAL"]
    mlp_orig_M  = mlp_orig / 1e6
    attn_orig_M = attn_orig / 1e6
    emb_M       = emb / 1e6

    e_vals = [mlp_after_e/1e6, attn_orig/1e6,  emb_M, total_e/1e6]
    j_vals = [mlp_after_j/1e6, attn_after/1e6, emb_M, total_j/1e6]
    orig_vals = [mlp_orig_M, attn_orig_M, emb_M, total_orig/1e6]

    x3 = np.arange(4)
    ax3.bar(x3 - 0.25, orig_vals, 0.25, color="#888", alpha=0.7, label="Original")
    ax3.bar(x3,         e_vals,   0.25, color="#1E88E5", alpha=0.85, label="MLP-only")
    ax3.bar(x3 + 0.25, j_vals,   0.25, color="#E53935", alpha=0.85, label="Joint_A")

    for i, (o, e, j) in enumerate(zip(orig_vals, e_vals, j_vals)):
        ax3.text(x3[i],         e + 3, f"{e:.0f}M\n({e/o*100:.0f}%)",
                 ha="center", va="bottom", fontsize=7.5, color="#1E88E5")
        ax3.text(x3[i] + 0.25, j + 3, f"{j:.0f}M\n({j/o*100:.0f}%)",
                 ha="center", va="bottom", fontsize=7.5, color="#E53935")

    ax3.set_xticks(x3); ax3.set_xticklabels(categories, fontsize=10)
    ax3.set_ylabel("Parameters (M)")
    ax3.set_title(f"Parameter Count: Original vs MLP-only vs Joint_A\n(global drop={drop_highlight}%)",
                  fontsize=11, fontweight="bold")
    ax3.legend(fontsize=9); ax3.grid(axis="y", linestyle="--", alpha=0.35)

    # ── D: Method comparison summary table ────────────────────────────────
    ax4 = axes[1, 1]
    ax4.axis("off")
    ax4.set_title("Method Comparison Summary", fontsize=12, fontweight="bold")

    table_data = [
        ["Aspect", "MLP-only\n(elastic)", "Joint_A"],
        ["MLP layer budget", "gaussian_3q", "gaussian_3q\n(identical)"],
        ["MLP neuron select", "MAV ranking", "MAV ranking\n(identical)"],
        ["Attn pruning", "None", f"Remove {n_remove}/8 KV groups\n(lowest o_proj activation)"],
        ["Attn drop rate", "0%", f"{n_remove/8*100:.1f}% per layer\n(uniform across layers)"],
        ["Q heads removed", "0", f"32 → {num_q - n_remove*(num_q//num_kv)}"],
        ["KV heads removed", "0", f"8 → {num_kv - n_remove}"],
        ["Total params", f"{total_e/1e6:.0f}M\n({total_e/total_orig*100:.0f}% remaining)",
                         f"{total_j/1e6:.0f}M\n({total_j/total_orig*100:.0f}% remaining)"],
        ["Extra compression\nvs MLP-only", "—", f"{(total_e - total_j)/1e6:.0f}M more removed"],
    ]

    row_colors = [["#1A237E"] + ["#1565C0"] * 2] + [
        ["#F5F5F5", "#E3F2FD", "#FFEBEE"] if i % 2 == 0
        else ["#EEEEEE", "#BBDEFB", "#FFCDD2"]
        for i in range(len(table_data) - 1)
    ]
    text_colors = [["white", "white", "white"]] + [["#333"] * 3] * (len(table_data) - 1)

    cell_height = 0.9 / len(table_data)
    for i, row in enumerate(table_data):
        for j, cell in enumerate(row):
            y_pos = 0.95 - i * cell_height
            ax4.add_patch(mpatches.FancyBboxPatch(
                (j * 0.33 + 0.01, y_pos - cell_height + 0.01),
                0.31, cell_height - 0.02,
                boxstyle="round,pad=0.01",
                facecolor=row_colors[i][j],
                edgecolor="white", lw=1
            ))
            ax4.text(j * 0.33 + 0.165, y_pos - cell_height / 2,
                     cell, ha="center", va="center",
                     fontsize=8 if i > 0 else 9,
                     color=text_colors[i][j],
                     fontweight="bold" if i == 0 else "normal")

    ax4.set_xlim(0, 1); ax4.set_ylim(0, 1)

    fig.suptitle(f"Joint_A vs MLP-only — {dataset.upper()} drop{drop_highlight}%",
                 fontsize=14, fontweight="bold", y=1.01, color="#1A237E")
    fig.tight_layout(h_pad=3.0, w_pad=2.5)
    path = os.path.join(out_dir, "05_joint_a_vs_mlponly.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="medmcqa",
                   choices=["medmcqa", "piqa", "lex_glue"])
    p.add_argument("--drop",    type=int, default=70,
                   help="Highlight this global mlp_drop% in detail plots")
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    out_dir = args.out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    print(f"[Dataset]  {args.dataset}")
    print(f"[Highlight] mlp_drop={args.drop}%")
    print(f"[Output]   {out_dir}\n")

    all_data = load_all_joint_data(args.dataset)
    if not all_data:
        print("No joint_layer_data.json files found."); return
    print(f"  Loaded drop levels: {sorted(all_data.keys())}")

    if args.drop not in all_data:
        args.drop = sorted(all_data.keys())[-1]
        print(f"  drop={args.drop} not found, using {args.drop}% instead")

    elastic_report = load_elastic_report(args.dataset, args.drop)
    if elastic_report:
        print(f"  Elastic MLP-only report loaded for drop={args.drop}%")
    else:
        print(f"  [warn] elastic MLP-only report not found for drop={args.drop}% — using joint data as fallback")

    saved = []

    p1 = plot_method_overview(out_dir)
    saved.append(p1); print(f"[1/5] {p1}")

    p2 = plot_mlp_per_layer(all_data, args.dataset, args.drop, out_dir)
    saved.append(p2); print(f"[2/5] {p2}")

    p3 = plot_attn_kv_heatmap(all_data, args.dataset, args.drop, out_dir)
    saved.append(p3); print(f"[3/5] {p3}")

    p4 = plot_param_budget(all_data, args.dataset, out_dir)
    saved.append(p4); print(f"[4/5] {p4}")

    p5 = plot_vs_mlponly(all_data, args.dataset, args.drop, elastic_report, out_dir)
    saved.append(p5); print(f"[5/5] {p5}")

    print(f"\nDone. {len(saved)} plots -> {out_dir}/")


if __name__ == "__main__":
    main()
