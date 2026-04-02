"""
visualize_joint_prune.py — Joint MLP + Attention Pruning 결과 시각화

생성 그림:
  01_mlp_layer_drop.png   : 레이어별 MLP drop % (vs 균등 목표선)
  02_attn_kv_heatmap.png  : 레이어별 KV group keep/drop 히트맵
  03_joint_combined.png   : 레이어별 MLP + Attn drop % 비교 (grouped bar)

사용법:
  python viz/visualize_joint_prune.py \\
      --prune_dir results/output/joint/stratA/piqa/mlp70pct_0402 \\
      --dataset   piqa

  # run_joint_prune_recover.sh 에서 자동 호출됨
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
    p.add_argument("--prune_dir", required=True,
                   help="joint_prune.py 출력 디렉토리 (joint_layer_data.json 위치)")
    p.add_argument("--dataset",   default=None, help="데이터셋 이름 (그림 제목용)")
    return p.parse_args()


# ── 데이터 로드 ───────────────────────────────────────────────────────────────

def load_data(prune_dir):
    path = os.path.join(prune_dir, "joint_layer_data.json")
    with open(path) as f:
        return json.load(f)


# ── Plot 1: MLP layer drop % ─────────────────────────────────────────────────

def plot_mlp_drop(data, out_path, dataset=None):
    num_layers     = data["num_layers"]
    mlp_drop_pct   = data["mlp_drop_pct"]   # nominal target
    layers         = data["layers"]

    li_list   = list(range(num_layers))
    drop_vals = [layers[str(li)]["mlp_drop_pct"] for li in li_list]
    mean_drop = np.mean(drop_vals)

    fig, ax = plt.subplots(figsize=(10, 4))

    colors = plt.cm.Reds(np.array(drop_vals) / 100.0 * 0.7 + 0.3)
    bars = ax.bar(li_list, drop_vals, color=colors, edgecolor="white", linewidth=0.5)

    ax.axhline(mlp_drop_pct, color="steelblue", linestyle="--", linewidth=1.5,
               label=f"nominal target ({mlp_drop_pct:.0f}%)")
    ax.axhline(mean_drop,    color="crimson",   linestyle=":",  linewidth=1.5,
               label=f"actual mean ({mean_drop:.1f}%)")

    ax.set_xlabel("Layer", fontsize=11)
    ax.set_ylabel("MLP Drop (%)", fontsize=11)
    title = "MLP Layer Drop % (gaussian_3q)"
    if dataset:
        title = f"[{dataset}]  " + title
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xticks(li_list)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    for bar, v in zip(bars, drop_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5,
                f"{v:.0f}", ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {out_path}")


# ── Plot 2: Attn KV group heatmap ────────────────────────────────────────────

def plot_attn_heatmap(data, out_path, dataset=None):
    num_layers   = data["num_layers"]
    num_kv_heads = data["num_kv_heads"]
    n_remove_kv  = data["n_remove_kv"]
    attn_strat   = data["attn_strategy"]
    layers       = data["layers"]

    # grid: rows=layers (top=L0), cols=KV groups
    grid = np.zeros((num_layers, num_kv_heads))  # 0=dropped, 1=kept
    for li in range(num_layers):
        for g in layers[str(li)]["attn_keep_groups"]:
            grid[li, g] = 1.0

    fig, ax = plt.subplots(figsize=(max(6, num_kv_heads * 0.9), max(5, num_layers * 0.45)))

    # green=kept, red=dropped
    cmap = matplotlib.colors.ListedColormap(["#e74c3c", "#2ecc71"])
    ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=1,
              interpolation="nearest")

    # annotations
    for li in range(num_layers):
        for g in range(num_kv_heads):
            label = "K" if grid[li, g] == 1 else "✗"
            color = "white"
            ax.text(g, li, label, ha="center", va="center", fontsize=8,
                    color=color, fontweight="bold")

    ax.set_xlabel("KV Group Index", fontsize=11)
    ax.set_ylabel("Layer", fontsize=11)
    ax.set_xticks(range(num_kv_heads))
    ax.set_xticklabels([f"G{g}" for g in range(num_kv_heads)], fontsize=9)
    ax.set_yticks(range(num_layers))
    ax.set_yticklabels([f"L{li}" for li in range(num_layers)], fontsize=8)

    title = f"Attn KV Group Keep/Drop  [Strategy {attn_strat}, remove {n_remove_kv}/{num_kv_heads}]"
    if dataset:
        title = f"[{dataset}]  " + title
    ax.set_title(title, fontsize=12, fontweight="bold")

    kept_patch    = mpatches.Patch(color="#2ecc71", label=f"Kept ({num_kv_heads - n_remove_kv}/{num_kv_heads})")
    dropped_patch = mpatches.Patch(color="#e74c3c", label=f"Dropped ({n_remove_kv}/{num_kv_heads})")
    ax.legend(handles=[kept_patch, dropped_patch], loc="upper right",
              fontsize=9, framealpha=0.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {out_path}")


# ── Plot 3: Combined MLP + Attn drop per layer ───────────────────────────────

def plot_combined(data, out_path, dataset=None):
    num_layers   = data["num_layers"]
    num_kv_heads = data["num_kv_heads"]
    n_remove_kv  = data["n_remove_kv"]
    attn_strat   = data["attn_strategy"]
    layers       = data["layers"]

    li_list      = list(range(num_layers))
    mlp_drops    = [layers[str(li)]["mlp_drop_pct"]  for li in li_list]
    attn_drops   = [layers[str(li)]["attn_drop_pct"] for li in li_list]  # uniform per layer

    x      = np.arange(num_layers)
    width  = 0.38

    fig, ax = plt.subplots(figsize=(12, 4.5))

    bars_mlp  = ax.bar(x - width / 2, mlp_drops,  width, label="MLP drop %",
                       color="#3498db", alpha=0.85, edgecolor="white", linewidth=0.4)
    bars_attn = ax.bar(x + width / 2, attn_drops, width, label="Attn drop % (KV groups)",
                       color="#e67e22", alpha=0.85, edgecolor="white", linewidth=0.4)

    mean_mlp  = np.mean(mlp_drops)
    mean_attn = np.mean(attn_drops)
    ax.axhline(mean_mlp,  color="#2980b9", linestyle="--", linewidth=1.2,
               label=f"MLP mean ({mean_mlp:.1f}%)")
    ax.axhline(mean_attn, color="#d35400", linestyle=":",  linewidth=1.2,
               label=f"Attn mean ({mean_attn:.1f}%)")

    ax.set_xlabel("Layer", fontsize=11)
    ax.set_ylabel("Drop (%)", fontsize=11)
    title = f"Layer-wise Drop: MLP vs Attn  [Strategy {attn_strat}, KV remove {n_remove_kv}/{num_kv_heads}]"
    if dataset:
        title = f"[{dataset}]  " + title
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{li}" for li in li_list], fontsize=8)
    ax.set_ylim(0, 110)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # value labels on MLP bars only (attn is uniform so skip clutter)
    for bar, v in zip(bars_mlp, mlp_drops):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1,
                f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color="#1a5276")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {out_path}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    data_path = os.path.join(args.prune_dir, "joint_layer_data.json")
    if not os.path.exists(data_path):
        print(f"  [SKIP] joint_layer_data.json not found: {data_path}")
        return

    data = load_data(args.prune_dir)
    plot_dir = os.path.join(args.prune_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    print(f"\n  [visualize_joint_prune] Generating plots → {plot_dir}")

    plot_mlp_drop(
        data,
        os.path.join(plot_dir, "01_mlp_layer_drop.png"),
        dataset=args.dataset,
    )
    plot_attn_heatmap(
        data,
        os.path.join(plot_dir, "02_attn_kv_heatmap.png"),
        dataset=args.dataset,
    )
    plot_combined(
        data,
        os.path.join(plot_dir, "03_joint_combined.png"),
        dataset=args.dataset,
    )

    print(f"  Done. 3 plots saved to {plot_dir}/")


if __name__ == "__main__":
    main()
