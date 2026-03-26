"""
visualize_trimllm.py — TrimLLM metrics CSV 시각화

Usage:
  python visualize_trimllm.py --output_dir output_trimllm_piqa_1b
  python visualize_trimllm.py --output_dir output_trimllm_medmcqa_1b
"""

import argparse
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap, BoundaryNorm

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "#f8f9fa",
    "axes.grid":        True,
    "grid.alpha":       0.4,
    "grid.linestyle":   "--",
    "font.size":        10,
})

CLR = {"attn": "#e06c75", "ffn": "#61afef", "loss": "#e5c07b",
       "acc": "#98c379", "lr": "#c678dd", "remaining": "#56b6c2"}


# ── helpers ──────────────────────────────────────────────────────────────────
def load(metrics_dir, name):
    p = os.path.join(metrics_dir, name)
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    return df if not df.empty else None


def fill_n_layers_remaining(eval_df, scan_df):
    """n_layers_remaining이 비어 있으면 drop_iter + scan_df로 재구성."""
    if eval_df is None:
        return eval_df
    if eval_df["n_layers_remaining"].notna().any():
        return eval_df  # 이미 데이터 있음

    # 초기 레이어 수: scan_df layer_idx max + 1
    if scan_df is not None and not scan_df.empty:
        initial_layers = int(scan_df["layer_idx"].max()) + 1
    else:
        initial_layers = None

    if initial_layers is None or "drop_iter" not in eval_df.columns:
        return eval_df

    eval_df = eval_df.copy()
    eval_df["n_layers_remaining"] = initial_layers - eval_df["drop_iter"].fillna(0).astype(int)
    print(f"  [fill] n_layers_remaining 재구성: initial={initial_layers}, "
          f"drop_iter range={eval_df['drop_iter'].min():.0f}–{eval_df['drop_iter'].max():.0f}")
    return eval_df


def savefig(fig, path, title=None):
    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path}")


def drop_vlines(ax, drop_df, x_col="step", color_by="drop_type", alpha=0.8, lw=1.4):
    """drop 이벤트 수직선 + 레이블"""
    if drop_df is None:
        return
    for _, r in drop_df.iterrows():
        c = CLR.get(r["drop_type"], "gray")
        x = r[x_col]
        ax.axvline(x, color=c, lw=lw, alpha=alpha, linestyle="--", zorder=3)
        ymax = ax.get_ylim()[1]
        ax.text(x, ymax * 0.98,
                f" L{int(r['dropped_layer_idx'])}\n {r['drop_type'][0].upper()}",
                fontsize=6.5, color=c, va="top", ha="left")


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 1 — Training Loss + LR (with drop events)
# ═══════════════════════════════════════════════════════════════════════════════
def fig_loss_curve(step_df, drop_df, out_dir):
    df = step_df[step_df["loss"].notna()].copy()
    if df.empty:
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})

    # raw loss (faint)
    ax1.plot(df["step"], df["loss"], lw=0.5, color="#aaaaaa", alpha=0.5, label="loss (raw)")
    # rolling mean
    rm = df.set_index("step")["loss"].rolling(30, min_periods=1).mean()
    ax1.plot(rm.index, rm.values, lw=2, color=CLR["loss"], label="loss (30-step avg)")

    drop_vlines(ax1, drop_df, "step")
    ax1.set_ylabel("Training Loss")
    ax1.legend(loc="upper right", fontsize=8)

    # lr
    df_lr = df[df["learning_rate"].notna()]
    ax2.plot(df_lr["step"], df_lr["learning_rate"], lw=1.5, color=CLR["lr"])
    drop_vlines(ax2, drop_df, "step")
    ax2.set_ylabel("Learning Rate")
    ax2.set_xlabel("Step")

    # legend
    attn_p = mpatches.Patch(color=CLR["attn"], label="attn drop")
    ffn_p  = mpatches.Patch(color=CLR["ffn"],  label="ffn drop")
    ax1.legend(handles=[*ax1.get_legend().legend_handles, attn_p, ffn_p], fontsize=8)

    savefig(fig, os.path.join(out_dir, "fig1_loss_curve.png"),
            "Training Loss & Learning Rate with Layer Drop Events")


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 2 — Eval Loss / Acc / Remaining Layers (per epoch)
# ═══════════════════════════════════════════════════════════════════════════════
def fig_eval_curve(eval_df, drop_df, out_dir):
    if eval_df is None:
        return

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    ax_loss, ax_acc, ax_rem = axes
    epochs = eval_df["epoch"]

    # eval loss
    ax_loss.plot(epochs, eval_df["eval_loss"], "o-", color=CLR["loss"],
                 lw=2, ms=6, label="eval loss")
    ax_loss.set_ylabel("Eval Loss")
    ax_loss.legend(fontsize=8)

    # eval acc
    ax_acc.plot(epochs, eval_df["eval_acc"], "s-", color=CLR["acc"],
                lw=2, ms=6, label="eval acc")
    ax_acc.set_ylabel("Eval Accuracy")
    ax_acc.legend(fontsize=8)

    # remaining layers
    ax_rem.step(epochs, eval_df["n_layers_remaining"],
                where="post", color=CLR["remaining"], lw=2, label="layers remaining")
    ax_rem.set_ylabel("Layers Remaining")
    ax_rem.set_xlabel("Epoch")
    _max_rem = eval_df["n_layers_remaining"].dropna().max()
    if _max_rem is not None and not (isinstance(_max_rem, float) and _max_rem != _max_rem):
        ax_rem.set_ylim(0, _max_rem + 2)
    ax_rem.legend(fontsize=8)

    # drop epoch lines
    if drop_df is not None:
        for _, r in drop_df.iterrows():
            c = CLR.get(r["drop_type"], "gray")
            for ax in axes:
                ax.axvline(r["epoch"], color=c, lw=1.2, alpha=0.6, linestyle="--")

    savefig(fig, os.path.join(out_dir, "fig2_eval_curve.png"),
            "Eval Loss / Accuracy / Remaining Layers per Epoch")


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 3 — Drop Event Timeline (pre/post acc + drop cost)
# ═══════════════════════════════════════════════════════════════════════════════
def fig_drop_timeline(drop_df, out_dir):
    if drop_df is None:
        return

    df = drop_df.copy()
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    ax_acc, ax_cost, ax_count = axes
    iters = df["drop_iter"]
    colors = [CLR.get(t, "gray") for t in df["drop_type"]]

    # pre-drop acc vs drop_acc
    ax_acc.plot(iters, df["pre_drop_eval_acc"], "o--", color="#888", lw=1.5,
                ms=7, label="pre-drop acc (baseline)")
    ax_acc.scatter(iters, df["drop_acc"], c=colors, s=80, zorder=5,
                   label="chosen layer acc when dropped")
    for i, (xi, ya, yb, t, li) in enumerate(zip(
            iters, df["pre_drop_eval_acc"], df["drop_acc"],
            df["drop_type"], df["dropped_layer_idx"])):
        ax_acc.annotate(f"L{int(li)}-{t[0].upper()}",
                        (xi, yb), textcoords="offset points",
                        xytext=(4, 4), fontsize=7,
                        color=CLR.get(t, "gray"))
    ax_acc.set_ylabel("Accuracy (lm_eval)")
    attn_p = mpatches.Patch(color=CLR["attn"], label="attn drop")
    ffn_p  = mpatches.Patch(color=CLR["ffn"],  label="ffn drop")
    existing = ax_acc.get_legend()
    extra = existing.legend_handles if existing else []
    ax_acc.legend(handles=[*extra, attn_p, ffn_p], fontsize=8)

    # drop cost = pre_acc - chosen_acc (positive = expensive, negative = free)
    costs = df["pre_drop_eval_acc"] - df["drop_acc"]
    bar_colors = [CLR["attn"] if c > 0 else CLR["ffn"] for c in costs]
    ax_cost.bar(iters, costs, color=bar_colors, alpha=0.8)
    ax_cost.axhline(0, color="black", lw=0.8)
    ax_cost.set_ylabel("Drop Cost\n(pre_acc - drop_acc)")

    # cumulative removed
    ax_count.plot(iters, df["total_attn_removed"] + df["total_ffn_removed"],
                  "o-", color="black", lw=2, ms=6, label="total removed")
    ax_count.fill_between(iters, 0, df["total_ffn_removed"],
                          color=CLR["ffn"], alpha=0.5, label="ffn removed")
    ax_count.fill_between(iters, df["total_ffn_removed"],
                          df["total_ffn_removed"] + df["total_attn_removed"],
                          color=CLR["attn"], alpha=0.5, label="attn removed")
    ax_count.set_ylabel("Cumulative Drops")
    ax_count.set_xlabel("Drop Iteration")
    ax_count.legend(fontsize=8)

    savefig(fig, os.path.join(out_dir, "fig3_drop_timeline.png"),
            "Layer Drop Timeline: Accuracy & Cost at Each Drop Decision")


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 4 — Layer Scan Heatmap (drop cost per layer per iteration)
# ═══════════════════════════════════════════════════════════════════════════════
def fig_scan_heatmap(scan_df, drop_df, out_dir):
    if scan_df is None:
        return

    # 데이터 있는 type만 추려서 패널 수 결정
    available = [t for t in ["attn", "ffn"]
                 if not scan_df[scan_df["type"] == t].empty]
    if not available:
        return

    ncols = len(available)
    fig, axes = plt.subplots(1, ncols, figsize=(8 * ncols, 7),
                             squeeze=False)
    axes = axes[0]  # (ncols,)

    for ax, ltype in zip(axes, available):
        sub = scan_df[scan_df["type"] == ltype].copy()

        pivot = sub.pivot_table(index="layer_idx", columns="drop_iter",
                                values="drop_cost", aggfunc="mean")

        finite_vals = pivot.values[np.isfinite(pivot.values)]
        if len(finite_vals) == 0:
            ax.set_visible(False)
            continue
        vabs = max(abs(finite_vals.max()), abs(finite_vals.min()))

        im = ax.imshow(pivot.values, aspect="auto",
                       cmap="RdYlGn_r", vmin=-vabs, vmax=vabs, origin="upper")

        # dropped layer markers
        if drop_df is not None:
            dropped_type = drop_df[drop_df["drop_type"] == ltype]
            for _, r in dropped_type.iterrows():
                di = r["drop_iter"]
                li = int(r["dropped_layer_idx"])
                if li in pivot.index and di in pivot.columns:
                    col_idx = list(pivot.columns).index(di)
                    row_idx = list(pivot.index).index(li)
                    ax.add_patch(plt.Rectangle(
                        (col_idx - 0.5, row_idx - 0.5), 1, 1,
                        fill=False, edgecolor="black", lw=2.5))

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"iter {c}" for c in pivot.columns], fontsize=8)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"Layer {i}" for i in pivot.index], fontsize=8)
        plt.colorbar(im, ax=ax, label="Drop Cost\n(+높을수록 중요, −낮을수록 제거해도 무방)")
        ax.set_title(f"{ltype.upper()} Drop Cost per Layer\n(박스=실제 drop된 레이어)", fontsize=11)
        ax.set_xlabel("Drop Iteration")
        ax.set_ylabel("Layer Index")

    savefig(fig, os.path.join(out_dir, "fig4_scan_heatmap.png"),
            "Layer Scan: Drop Cost Heatmap (red=expensive to drop, green=cheap)")


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 5 — Remaining Layer Status Heatmap
# ═══════════════════════════════════════════════════════════════════════════════
def fig_remaining_heatmap(remain_df, out_dir):
    if remain_df is None:
        return

    STATUS = {"active": 0, "attn_dropped": 1, "ffn_dropped": 2, "both_dropped": 3}
    df = remain_df.copy()
    df["s"] = df["status"].map(STATUS).fillna(0).astype(int)

    pivot = df.pivot_table(index="layer_idx", columns="epoch",
                           values="s", aggfunc="last")

    cmap = ListedColormap(["#98c379", CLR["attn"], CLR["ffn"], "#c678dd"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    fig, ax = plt.subplots(figsize=(max(10, len(pivot.columns) * 0.7),
                                     max(5, len(pivot) * 0.55)))
    im = ax.imshow(pivot.values, aspect="auto", cmap=cmap, norm=norm, origin="upper")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"E{e:.0f}" for e in pivot.columns], fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"Layer {i}" for i in pivot.index], fontsize=9)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Layer Index")

    patches = [
        mpatches.Patch(color="#98c379", label="active (both)"),
        mpatches.Patch(color=CLR["attn"],  label="attn dropped"),
        mpatches.Patch(color=CLR["ffn"],   label="ffn dropped"),
        mpatches.Patch(color="#c678dd",    label="both dropped"),
    ]
    ax.legend(handles=patches, bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)

    savefig(fig, os.path.join(out_dir, "fig5_remaining_heatmap.png"),
            "Layer Status per Epoch (green=active / red=attn dropped / blue=ffn dropped / purple=both)")


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 6 — Loss ±N steps around each drop
# ═══════════════════════════════════════════════════════════════════════════════
def fig_loss_around_drops(step_df, drop_df, out_dir, window=80):
    if step_df is None or drop_df is None or drop_df.empty:
        return

    df = step_df[step_df["loss"].notna()].set_index("step")["loss"]
    n = len(drop_df)
    ncols = min(5, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5 * ncols, 4 * nrows), squeeze=False)

    for idx, (_, row) in enumerate(drop_df.iterrows()):
        ax = axes[idx // ncols][idx % ncols]
        step = int(row["step"])
        sub = df[(df.index >= step - window) & (df.index <= step + window)]
        if sub.empty:
            ax.set_visible(False)
            continue

        ax.plot(sub.index - step, sub.values, lw=1.2, color="#abb2bf")
        rm = sub.rolling(10, min_periods=1).mean()
        ax.plot(sub.index - step, rm.values, lw=2, color=CLR["loss"])

        c = CLR.get(row["drop_type"], "gray")
        ax.axvline(0, color=c, lw=2, linestyle="--", label="drop point")
        ax.set_title(
            f"Drop {int(row['drop_iter'])}: {row['drop_type'].upper()} L{int(row['dropped_layer_idx'])}\n"
            f"epoch {row['epoch']:.1f}  |  pre_acc={row['pre_drop_eval_acc']:.3f}",
            fontsize=8)
        ax.set_xlabel("step offset", fontsize=8)
        if idx % ncols == 0:
            ax.set_ylabel("loss", fontsize=8)

    # hide unused
    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    savefig(fig, os.path.join(out_dir, "fig6_loss_around_drops.png"),
            f"Training Loss ±{window} Steps Around Each Drop Event")


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 7 — Summary dashboard
# ═══════════════════════════════════════════════════════════════════════════════
def fig_dashboard(step_df, eval_df, drop_df, remain_df, out_dir):
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── A: training loss ──
    ax_a = fig.add_subplot(gs[0, :2])
    if step_df is not None:
        df = step_df[step_df["loss"].notna()]
        rm = df.set_index("step")["loss"].rolling(30, min_periods=1).mean()
        ax_a.plot(df["step"], df["loss"], lw=0.4, color="#cccccc", alpha=0.6)
        ax_a.plot(rm.index, rm.values, lw=2, color=CLR["loss"])
        if drop_df is not None:
            for _, r in drop_df.iterrows():
                ax_a.axvline(r["step"], color=CLR.get(r["drop_type"], "gray"),
                             lw=1.2, alpha=0.7, linestyle="--")
    ax_a.set_title("Training Loss (30-step avg)")
    ax_a.set_xlabel("Step"); ax_a.set_ylabel("Loss")

    # ── B: eval loss vs remaining layers ──
    ax_b = fig.add_subplot(gs[0, 2])
    if eval_df is not None:
        ax_b.plot(eval_df["n_layers_remaining"], eval_df["eval_loss"],
                  "o-", color=CLR["loss"], lw=2, ms=6)
        for _, r in eval_df.iterrows():
            ax_b.annotate(f"E{int(r['epoch'])}", (r["n_layers_remaining"], r["eval_loss"]),
                          fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax_b.set_xlabel("Layers Remaining")
        ax_b.set_ylabel("Eval Loss")
        ax_b.set_title("Eval Loss vs. Layers Remaining\n(좌측 = 더 많이 drop됨)")
        ax_b.invert_xaxis()

    # ── C: eval acc over epochs ──
    ax_c = fig.add_subplot(gs[1, :2])
    if eval_df is not None:
        ax_c2 = ax_c.twinx()
        ax_c.plot(eval_df["epoch"], eval_df["eval_loss"],
                  "o-", color=CLR["loss"], lw=2, ms=5, label="eval loss")
        ax_c2.plot(eval_df["epoch"], eval_df["eval_acc"],
                   "s--", color=CLR["acc"], lw=2, ms=5, label="eval acc")
        ax_c.set_xlabel("Epoch"); ax_c.set_ylabel("Eval Loss", color=CLR["loss"])
        ax_c2.set_ylabel("Eval Acc", color=CLR["acc"])
        ax_c.set_title("Eval Loss & Accuracy per Epoch")
        if drop_df is not None:
            for _, r in drop_df.iterrows():
                ax_c.axvline(r["epoch"], color=CLR.get(r["drop_type"], "gray"),
                             lw=1, alpha=0.5, linestyle="--")
        lines1, lab1 = ax_c.get_legend_handles_labels()
        lines2, lab2 = ax_c2.get_legend_handles_labels()
        ax_c.legend(lines1 + lines2, lab1 + lab2, fontsize=8)

    # ── D: drop cost scatter ──
    ax_d = fig.add_subplot(gs[1, 2])
    if drop_df is not None:
        df = drop_df.copy()
        costs = df["pre_drop_eval_acc"] - df["drop_acc"]
        colors = [CLR.get(t, "gray") for t in df["drop_type"]]
        ax_d.scatter(df["drop_iter"], costs, c=colors, s=80, zorder=5)
        ax_d.axhline(0, color="black", lw=0.8)
        for _, r in df.iterrows():
            c = r["pre_drop_eval_acc"] - r["drop_acc"]
            ax_d.annotate(f"L{int(r['dropped_layer_idx'])}", (r["drop_iter"], c),
                          fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax_d.set_xlabel("Drop Iteration"); ax_d.set_ylabel("Drop Cost")
        ax_d.set_title("Drop Cost per Iteration\n(양수=성능 손실, 음수=제거해도 무방)")
        attn_p = mpatches.Patch(color=CLR["attn"], label="attn")
        ffn_p  = mpatches.Patch(color=CLR["ffn"],  label="ffn")
        ax_d.legend(handles=[attn_p, ffn_p], fontsize=8)

    # ── E: remaining heatmap (compact) ──
    ax_e = fig.add_subplot(gs[2, :])
    if remain_df is not None:
        STATUS = {"active": 0, "attn_dropped": 1, "ffn_dropped": 2, "both_dropped": 3}
        df = remain_df.copy()
        df["s"] = df["status"].map(STATUS).fillna(0).astype(int)
        pivot = df.pivot_table(index="layer_idx", columns="epoch",
                               values="s", aggfunc="last")
        cmap = ListedColormap(["#98c379", CLR["attn"], CLR["ffn"], "#c678dd"])
        norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
        ax_e.imshow(pivot.values, aspect="auto", cmap=cmap, norm=norm, origin="upper")
        ax_e.set_xticks(range(len(pivot.columns)))
        ax_e.set_xticklabels([f"E{e:.0f}" for e in pivot.columns], fontsize=8)
        ax_e.set_yticks(range(len(pivot.index)))
        ax_e.set_yticklabels([f"L{i}" for i in pivot.index], fontsize=7)
        ax_e.set_title("Layer Status per Epoch")
        patches = [
            mpatches.Patch(color="#98c379", label="active"),
            mpatches.Patch(color=CLR["attn"],  label="attn dropped"),
            mpatches.Patch(color=CLR["ffn"],   label="ffn dropped"),
            mpatches.Patch(color="#c678dd",    label="both dropped"),
        ]
        ax_e.legend(handles=patches, bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)

    savefig(fig, os.path.join(out_dir, "fig0_dashboard.png"),
            "TrimLLM Training Dashboard")


# ═══════════════════════════════════════════════════════════════════════════════
# Text summary
# ═══════════════════════════════════════════════════════════════════════════════
def print_summary(step_df, eval_df, drop_df, scan_df, remain_df):
    print("\n" + "=" * 70)
    print("  TRIMLLM METRICS SUMMARY")
    print("=" * 70)

    if step_df is not None:
        df = step_df[step_df["loss"].notna()]
        print(f"\n[Training Loss]")
        print(f"  Steps recorded : {len(df)}")
        print(f"  Epoch range    : {df['epoch'].min():.2f} → {df['epoch'].max():.2f}")
        print(f"  Loss range     : {df['loss'].max():.4f} → {df['loss'].min():.4f}")
        print(f"  Final loss     : {df.sort_values('step')['loss'].iloc[-1]:.4f}")

    if eval_df is not None:
        print(f"\n[Eval per Epoch]")
        for _, r in eval_df.iterrows():
            acc_str = f"{r['eval_acc']:.4f}" if pd.notna(r.get('eval_acc')) else "N/A"
            rem_str = str(int(r['n_layers_remaining'])) if pd.notna(r.get('n_layers_remaining')) else "N/A"
            iter_str = str(int(r['drop_iter'])) if pd.notna(r.get('drop_iter')) else "N/A"
            print(f"  Epoch {r['epoch']:.0f}: loss={r['eval_loss']:.4f}  "
                  f"acc={acc_str}  "
                  f"layers_remaining={rem_str}  "
                  f"drop_iter={iter_str}")

    if drop_df is not None:
        print(f"\n[Drop Events] — total {len(drop_df)} drops")
        for _, r in drop_df.iterrows():
            cost = r["pre_drop_eval_acc"] - r["drop_acc"]
            cost_str = f"+{cost:.3f} (손실)" if cost > 0 else f"{cost:.3f} (무해)"
            print(f"  iter {int(r['drop_iter'])}: {r['drop_type'].upper()} L{int(r['dropped_layer_idx'])}"
                  f"  epoch={r['epoch']:.0f}  cost={cost_str}"
                  f"  ffn_removed={r['ffn_removed_list']}  attn_removed={r['attn_removed_list']}")

    if scan_df is not None:
        print(f"\n[Most Important Layers — avg drop cost across all scans]")
        avg = scan_df.groupby(["layer_idx", "type"])["drop_cost"].mean().sort_values(ascending=False)
        print(avg.head(10).to_string())

    print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════════
# main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    mdir = os.path.join(args.output_dir, "trimllm_metrics")
    if not os.path.isdir(mdir):
        print(f"ERROR: {mdir} 없음")
        return

    out_dir = os.path.join(mdir, "plots")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output: {out_dir}\n")

    step_df   = load(mdir, "step_metrics.csv")
    eval_df   = load(mdir, "eval_metrics.csv")
    drop_df   = load(mdir, "drop_events.csv")
    scan_df   = load(mdir, "layer_scan.csv")
    remain_df = load(mdir, "remaining_layers.csv")

    # n_layers_remaining이 비어 있으면 drop_iter + scan_df로 자동 보완
    eval_df = fill_n_layers_remaining(eval_df, scan_df)

    print("Generating figures...")
    fig_dashboard(step_df, eval_df, drop_df, remain_df, out_dir)
    fig_loss_curve(step_df, drop_df, out_dir)
    fig_eval_curve(eval_df, drop_df, out_dir)
    fig_drop_timeline(drop_df, out_dir)
    fig_scan_heatmap(scan_df, drop_df, out_dir)
    fig_remaining_heatmap(remain_df, out_dir)
    fig_loss_around_drops(step_df, drop_df, out_dir)

    print_summary(step_df, eval_df, drop_df, scan_df, remain_df)


if __name__ == "__main__":
    main()
