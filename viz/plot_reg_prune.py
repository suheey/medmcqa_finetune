"""
plot_reg_prune.py — Reg-Prune 시각화

visualize_trimllm.py 와 동일한 스타일로 reg_prune에 맞게 설계.
모든 plot은 reg_prune_metrics/plots/ 하위에 저장됨.

생성되는 plot:
  fig0_dashboard.png          — 2×4 전체 요약 대시보드
  fig1_loss_curve.png         — 4 패널: CE / Reg / Total Loss + LR
  fig2_eval_curve.png         — 3 패널: eval loss / eval acc / active neuron %
  fig3_prune_timeline.png     — 3 패널: 레이어별 drop 수 / EMA score / active ratio
  fig4_neuron_heatmap.png     — layer × prune event heatmap (active %)
  fig5_neuron_drop_map.png    — scatter: neuron_idx × layer (색상=step)
  fig6_loss_around_prunes.png — prune event 전후 ±N step CE loss
  fig7_cumulative_drop.png    — 레이어별 누적 drop 수

Usage:
  python viz/plot_reg_prune.py --output_dir OUTPUT_DIR
  python viz/plot_reg_prune.py --results_root RESULTS_ROOT   # sweep 전체
"""

import argparse
import os
import sys
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm

import pandas as pd


# ── 공통 스타일 (visualize_trimllm.py 동일) ──────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "#f8f9fa",
    "axes.grid":        True,
    "grid.alpha":       0.4,
    "grid.linestyle":   "--",
    "font.size":        10,
})

CLR = {
    "ce":       "#e5c07b",   # yellow  — CE loss
    "reg":      "#e06c75",   # red     — reg loss
    "total":    "#6c8ebf",   # blue    — total loss
    "raw":      "#bbbbbb",   # gray    — raw (thin background)
    "lr":       "#c678dd",   # purple  — learning rate
    "acc":      "#98c379",   # green   — eval accuracy
    "active":   "#56b6c2",   # teal    — active neuron ratio
    "eval":     "#e5c07b",   # yellow  — eval loss
    "drop":     "#61afef",   # blue    — prune event marker
}

PHASE_CLR = {
    "reg_only":  "#dbeafe",   # light blue
    "reg+prune": "#fef3c7",   # light yellow
    "recovery":  "#dcfce7",   # light green
}

WIN = 10   # rolling avg window


# ── 데이터 로딩 ────────────────────────────────────────────────────────────────

def load(metrics_dir: str, name: str):
    p = os.path.join(metrics_dir, name)
    if not os.path.exists(p):
        return None
    try:
        df = pd.read_csv(p)
        return df if not df.empty else None
    except Exception:
        return None


# ── 공통 헬퍼 ─────────────────────────────────────────────────────────────────

def savefig(fig, path, title=None):
    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {os.path.basename(path)}")


def rolling(series, w=WIN):
    return series.rolling(w, min_periods=1).mean()


def shade_phases(ax, step_df):
    """phase 구간을 배경색으로 표시."""
    if step_df is None or "phase" not in step_df.columns:
        return []
    df = step_df[step_df["step"].notna()].copy()
    if df.empty:
        return []
    steps  = df["step"].values
    phases = df["phase"].values
    prev_p, start = phases[0], steps[0]
    for i in range(1, len(steps)):
        if phases[i] != prev_p:
            ax.axvspan(start, steps[i], alpha=0.18,
                       color=PHASE_CLR.get(prev_p, "#ffffff"), zorder=0)
            start, prev_p = steps[i], phases[i]
    ax.axvspan(start, steps[-1], alpha=0.18,
               color=PHASE_CLR.get(prev_p, "#ffffff"), zorder=0)
    seen = set()
    patches = []
    for ph, c in PHASE_CLR.items():
        if ph in set(phases) and ph not in seen:
            patches.append(mpatches.Patch(color=c, alpha=0.5, label=ph))
            seen.add(ph)
    return patches


def prune_vlines(ax, prune_df, x_col="step"):
    """prune event 수직선 + layer 라벨."""
    if prune_df is None:
        return
    grouped = prune_df.groupby(x_col)["layer"].apply(list)
    for sv, layers in grouped.items():
        ax.axvline(sv, color=CLR["drop"], lw=1.2, alpha=0.75,
                   linestyle="--", zorder=3)
        lbl = "L" + "/".join(str(int(l)) for l in sorted(set(layers)))
        ax.text(sv, 1.01, lbl,
                transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7,
                color=CLR["drop"], clip_on=False)


def loss_panel(ax, steps, raw_vals, color, label, prune_df=None, step_df=None):
    """단일 loss 패널: raw (회색) + rolling avg (color)."""
    ser = pd.Series(raw_vals, index=steps)
    ax.plot(steps, raw_vals, lw=0.5, color=CLR["raw"], alpha=0.5, zorder=1)
    avg = rolling(ser).values
    ax.plot(steps, avg, lw=2.0, color=color, label=f"{label} ({WIN}-step avg)", zorder=2)
    ph_patches = shade_phases(ax, step_df)
    prune_vlines(ax, prune_df)
    drop_patch = mpatches.Patch(color=CLR["drop"], label="prune event")
    handles = ax.get_lines()[-1:]
    ax.legend(handles=handles + ph_patches + [drop_patch], fontsize=8, loc="upper right")
    ax.set_ylabel(label)


# ═══════════════════════════════════════════════════════════════════════════════
# fig1 — Loss Curve (CE / Reg / Total / LR)
# ═══════════════════════════════════════════════════════════════════════════════
def fig_loss_curve(step_df, prune_df, out_dir):
    if step_df is None:
        print("  [skip] fig1: step_metrics 없음")
        return

    # 컬럼명 호환 (구 버전: loss / 신 버전: ce_loss)
    if "ce_loss" in step_df.columns:
        step_df = step_df.rename(columns={"ce_loss": "loss"})

    df = step_df[step_df["loss"].notna()].copy()
    if df.empty:
        return
    df = df.sort_values("step")

    steps    = df["step"].values
    ce_loss  = df["loss"].values
    has_reg  = "reg_loss"   in df.columns and df["reg_loss"].notna().any()
    has_tot  = "total_loss" in df.columns and df["total_loss"].notna().any()
    has_lr   = "learning_rate" in df.columns and (df["learning_rate"] > 0).any()

    n_loss = 1 + int(has_reg) + int(has_tot)
    ratios = [3] * n_loss + ([1] if has_lr else [])
    nrows  = len(ratios)

    fig, axes = plt.subplots(nrows, 1, figsize=(14, 3 * nrows), sharex=True,
                             gridspec_kw={"height_ratios": ratios, "hspace": 0.06})
    if nrows == 1:
        axes = [axes]

    ai = 0
    loss_panel(axes[ai], steps, ce_loss, CLR["ce"], "CE Loss", prune_df, df); ai += 1
    if has_reg:
        loss_panel(axes[ai], steps, df["reg_loss"].values, CLR["reg"],
                   "Reg Loss", prune_df, df); ai += 1
    if has_tot:
        loss_panel(axes[ai], steps, df["total_loss"].values, CLR["total"],
                   "Total Loss", prune_df, df); ai += 1
    if has_lr:
        ax_lr = axes[ai]
        ax_lr.plot(steps, df["learning_rate"].values, lw=1.5, color=CLR["lr"])
        prune_vlines(ax_lr, prune_df)
        ax_lr.set_ylabel("Learning Rate")
        ax_lr.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    axes[-1].set_xlabel("Step")

    savefig(fig, os.path.join(out_dir, "fig1_loss_curve.png"),
            "Training Loss (CE / Reg / Total) & Learning Rate")


# ═══════════════════════════════════════════════════════════════════════════════
# fig2 — Eval Curve (eval loss / eval acc / active neuron %)
# ═══════════════════════════════════════════════════════════════════════════════
def fig_eval_curve(eval_df, prune_df, out_dir):
    if eval_df is None:
        print("  [skip] fig2: eval_metrics 없음")
        return

    df = eval_df.dropna(subset=["epoch", "eval_loss"]).sort_values("epoch")
    if df.empty:
        return

    epochs   = df["epoch"].values
    ev_loss  = df["eval_loss"].values
    ev_acc   = df["eval_acc"].values if "eval_acc" in df.columns else None
    if ev_acc is not None and ev_acc.max() <= 1.0:
        ev_acc = ev_acc * 100

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True,
                             gridspec_kw={"hspace": 0.10})
    ax_loss, ax_acc, ax_active = axes

    # eval loss
    ax_loss.plot(epochs, ev_loss, "o-", color=CLR["eval"], lw=2, ms=6)
    ax_loss.set_ylabel("Eval Loss")

    # eval acc
    if ev_acc is not None:
        ax_acc.plot(epochs, ev_acc, "s-", color=CLR["acc"], lw=2, ms=6)
        ax_acc.set_ylabel("Eval Accuracy (%)")
    else:
        ax_acc.set_visible(False)

    # active neuron %
    if "active_ratio" in df.columns:
        ratio = df["active_ratio"].values * 100
        ax_active.step(epochs, ratio, where="post", color=CLR["active"], lw=2)
        ax_active.set_ylim(0, 105)
    elif "active_neurons" in df.columns:
        ax_active.step(epochs, df["active_neurons"].values, where="post",
                       color=CLR["active"], lw=2)
    ax_active.set_ylabel("Active Neurons (%)")
    ax_active.set_xlabel("Epoch")

    # prune epoch vlines
    if prune_df is not None and "epoch" in prune_df.columns:
        for ep in prune_df["epoch"].drop_duplicates():
            for ax in axes:
                ax.axvline(ep, color=CLR["drop"], lw=1.0, alpha=0.55, linestyle="--")

    savefig(fig, os.path.join(out_dir, "fig2_eval_curve.png"),
            "Eval Loss / Accuracy / Active Neurons per Epoch")


# ═══════════════════════════════════════════════════════════════════════════════
# fig3 — Prune Timeline (drop count / EMA score / active ratio)
# ═══════════════════════════════════════════════════════════════════════════════
def fig_prune_timeline(prune_df, out_dir):
    if prune_df is None:
        print("  [skip] fig3: prune_events 없음")
        return

    uniq_steps = sorted(prune_df["step"].unique())
    all_layers = sorted(prune_df["layer"].unique())
    n_events   = len(uniq_steps)
    n_layers   = len(all_layers)
    cmap_l     = plt.cm.plasma(np.linspace(0.1, 0.9, max(n_layers, 1)))

    bar_w = max(10, n_events * max(2.5, n_layers * 0.3) + 4)
    fig, axes = plt.subplots(3, 1, figsize=(bar_w, 13), sharex=False,
                             gridspec_kw={"hspace": 0.35})
    ax_bar, ax_score, ax_ratio = axes
    x_pos    = np.arange(n_events)
    bar_width = 0.65

    # ── [A] stacked bar: neurons dropped per layer ──
    bottom = np.zeros(n_events)
    for ci, li in enumerate(all_layers):
        sub = prune_df[prune_df["layer"] == li]
        heights = []
        for sv in uniq_steps:
            row = sub[sub["step"] == sv]
            heights.append(int(row["n_pruned"].sum()) if not row.empty else 0)
        ax_bar.bar(x_pos, heights, bottom=bottom, color=cmap_l[ci],
                   label=f"L{int(li)}", alpha=0.90, width=bar_width)
        for xi, (h, b) in enumerate(zip(heights, bottom)):
            if h > 0:
                ax_bar.text(xi, b + h / 2, str(h), ha="center", va="center",
                            fontsize=7, fontweight="bold", color="white", clip_on=True)
        bottom += np.array(heights, dtype=float)
    # total label
    for xi, tot in enumerate(bottom):
        if tot > 0:
            ax_bar.text(xi, tot + max(bottom) * 0.01, f"{int(tot)}",
                        ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(
        [f"step {int(s)}\nep {prune_df[prune_df['step']==s]['epoch'].iloc[0]:.2f}"
         for s in uniq_steps], fontsize=9)
    ax_bar.set_ylabel("Neurons Dropped")
    ax_bar.legend(title="Layer", fontsize=8, ncol=max(1, n_layers // 6), loc="upper right")

    # ── [B] per-layer EMA score (mean ● ± [min, max]) ──
    for ci, li in enumerate(all_layers):
        sub = prune_df[prune_df["layer"] == li].set_index("step")
        xs, means, mins, maxs = [], [], [], []
        for ei, sv in enumerate(uniq_steps):
            if sv in sub.index:
                r = sub.loc[sv]
                _mean = r["score_mean"].iloc[0] if isinstance(r["score_mean"], pd.Series) else r["score_mean"]
                _min  = r["score_min"].iloc[0]  if isinstance(r["score_min"],  pd.Series) else r["score_min"]
                _max  = r["score_max"].iloc[0]  if isinstance(r["score_max"],  pd.Series) else r["score_max"]
                xs.append(ei); means.append(float(_mean))
                mins.append(float(_min)); maxs.append(float(_max))
        if xs:
            ax_score.plot(xs, means, "o-", color=cmap_l[ci], ms=6, lw=1.5,
                          label=f"L{int(li)}", zorder=3)
            for x, mn, mx in zip(xs, mins, maxs):
                ax_score.plot([x, x], [mn, mx], "-", color=cmap_l[ci], lw=2, alpha=0.4)

    ax_score.set_xticks(range(n_events))
    ax_score.set_xticklabels([f"step {int(s)}" for s in uniq_steps], fontsize=9)
    ax_score.set_ylabel("EMA Score at Drop\n(mean ● ± [min, max])")
    ax_score.legend(title="Layer", fontsize=7, ncol=max(1, n_layers // 8), loc="upper right")
    ax_score.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.5f}"))

    # ── [C] active ratio after prune ──
    group_w = bar_width / max(n_layers, 1)
    offsets = np.linspace(-bar_width / 2 + group_w / 2,
                           bar_width / 2 - group_w / 2, n_layers)
    for ci, li in enumerate(all_layers):
        sub = prune_df[prune_df["layer"] == li]
        ratios = []
        for sv in uniq_steps:
            row = sub[sub["step"] == sv]
            if not row.empty and "active_ratio_after" in row.columns:
                ratios.append(float(row["active_ratio_after"].iloc[0]) * 100)
            else:
                ratios.append(np.nan)
        xs_g  = x_pos + offsets[ci]
        valid = [(xi, r) for xi, r in zip(xs_g, ratios) if not np.isnan(r)]
        if valid:
            xv, rv = zip(*valid)
            bars = ax_ratio.bar(xv, rv, width=group_w * 0.9,
                                color=cmap_l[ci], alpha=0.85, label=f"L{int(li)}")
            for b in bars:
                h = b.get_height()
                ax_ratio.text(b.get_x() + b.get_width() / 2, h + 0.3,
                              f"{h:.1f}%", ha="center", va="bottom",
                              fontsize=6, rotation=90, clip_on=True)

    ax_ratio.set_xticks(x_pos)
    ax_ratio.set_xticklabels([f"step {int(s)}" for s in uniq_steps], fontsize=9)
    ax_ratio.set_ylabel("Active Neurons After Prune (%)")
    ax_ratio.set_ylim(0, 115)
    ax_ratio.axhline(100, color="gray", lw=0.8, linestyle="--", alpha=0.5)
    ax_ratio.set_xlabel("Prune Event")
    ax_ratio.legend(title="Layer", fontsize=7, ncol=max(1, n_layers // 8), loc="lower right")

    savefig(fig, os.path.join(out_dir, "fig3_prune_timeline.png"),
            "Prune Timeline: Drop Count / EMA Score / Active Ratio per Layer")


# ═══════════════════════════════════════════════════════════════════════════════
# fig4 — Layer × Prune Event Heatmap (active neuron %)
# ═══════════════════════════════════════════════════════════════════════════════
def fig_neuron_heatmap(activity_df, prune_df, out_dir):
    if activity_df is None:
        print("  [skip] fig4: neuron_activity 없음")
        return

    try:
        pivot = activity_df.pivot_table(index="layer", columns="step",
                                        values="active_ratio", aggfunc="mean") * 100
        piv_n = activity_df.pivot_table(index="layer", columns="step",
                                        values="n_active", aggfunc="mean")
        piv_t = activity_df.pivot_table(index="layer", columns="step",
                                        values="n_total", aggfunc="mean")
    except Exception:
        print("  [skip] fig4: pivot 실패")
        return

    n_layers = len(pivot.index)
    n_steps  = len(pivot.columns)
    cell_w   = max(1.2, 80 / max(n_steps, 1))
    cell_h   = max(0.5, 14 / max(n_layers, 1))
    fig_w    = min(n_steps * cell_w + 3, 40)
    fig_h    = min(n_layers * cell_h + 2.5, 30)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    vmin = max(0.0, float(np.nanmin(pivot.values)) - 5)
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd_r",
                   vmin=vmin, vmax=100.0, origin="upper", interpolation="nearest")
    plt.colorbar(im, ax=ax, label="Active Neurons (%)", shrink=0.8)

    thresh = (vmin + 100.0) / 2
    for ri in range(n_layers):
        for ci in range(n_steps):
            val = pivot.values[ri, ci]
            if np.isnan(val):
                continue
            tc  = "white" if val < thresh else "black"
            txt = f"{val:.1f}%"
            try:
                na  = int(round(piv_n.values[ri, ci]))
                nt  = int(round(piv_t.values[ri, ci]))
                txt += f"\n{na}/{nt}"
            except Exception:
                pass
            ax.text(ci, ri, txt, ha="center", va="center",
                    fontsize=7, color=tc, fontweight="bold", linespacing=1.3)

    ax.set_xticks(range(n_steps))
    step_labels = []
    for c in pivot.columns:
        ep_rows = activity_df[activity_df["step"] == c]["epoch"]
        ep = f"\nep {ep_rows.iloc[0]:.2f}" if not ep_rows.empty else ""
        step_labels.append(f"step {int(c)}{ep}")
    ax.set_xticklabels(step_labels, fontsize=9, rotation=0, ha="center")
    ax.set_yticks(range(n_layers))
    ax.set_yticklabels([f"Layer {int(i)}" for i in pivot.index], fontsize=9)
    ax.set_xlabel("Prune Event Step")
    ax.set_ylabel("Layer Index")

    # 실제 drop된 cell에 검은 테두리
    if prune_df is not None:
        col_list = list(pivot.columns)
        idx_list = list(pivot.index)
        for _, r in prune_df.iterrows():
            li, sv = r["layer"], r["step"]
            if li in idx_list and sv in col_list:
                c_i = col_list.index(sv)
                r_i = idx_list.index(li)
                ax.add_patch(plt.Rectangle(
                    (c_i - 0.5, r_i - 0.5), 1, 1,
                    fill=False, edgecolor="black", lw=2.5, zorder=5))

    savefig(fig, os.path.join(out_dir, "fig4_neuron_heatmap.png"),
            "Layer Active Neuron %  (black border = dropped at this event)")


# ═══════════════════════════════════════════════════════════════════════════════
# fig5 — Neuron Drop Map (neuron_idx × layer, 색상 = step)
# ═══════════════════════════════════════════════════════════════════════════════
def fig_neuron_drop_map(dropmap_df, out_dir):
    if dropmap_df is None:
        print("  [skip] fig5: neuron_drop_map 없음")
        return

    df = dropmap_df.copy()
    for col in ["step", "layer", "neuron_idx", "ema_score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["step", "layer", "neuron_idx"])
    df = df[df["step"] >= 1]
    if df.empty:
        print("  [skip] fig5: 유효 데이터 없음")
        return

    uniq_steps = sorted(df["step"].unique())
    n_steps    = len(uniq_steps)
    ncols = min(2, n_steps)
    nrows = (n_steps + ncols - 1) // ncols
    panel_w = max(14, int(df["neuron_idx"].max()) / 550)
    panel_h = max(5,  int(df["layer"].max()) * 0.55 + 2)
    cmaps_list = ["plasma"]

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(panel_w * ncols, panel_h * nrows),
                             squeeze=False)
    for si, sv in enumerate(uniq_steps):
        ax  = axes[si // ncols][si % ncols]
        sub = df[df["step"] == sv]
        if sub.empty:
            ax.set_visible(False)
            continue

        cmap = plt.get_cmap(cmaps_list[si % len(cmaps_list)])
        sc   = ax.scatter(sub["neuron_idx"], sub["layer"],
                          c=sub["ema_score"], cmap=cmap, s=4, alpha=0.7,
                          linewidths=0, vmin=sub["ema_score"].min(),
                          vmax=sub["ema_score"].max(), zorder=2)
        plt.colorbar(sc, ax=ax, label="EMA Score", shrink=0.85)

        # 레이어별 drop 수 (오른쪽 y축)
        ax2 = ax.twinx()
        layer_cnt = sub.groupby("layer")["neuron_idx"].count()
        ax2.set_ylim(ax.get_ylim())
        ax2.set_yticks(layer_cnt.index.tolist())
        ax2.set_yticklabels([f"n={v}" for v in layer_cnt.values], fontsize=7)
        ax2.tick_params(axis="y", length=0)
        ax2.spines["right"].set_visible(False)

        ep  = sub["epoch"].iloc[0] if "epoch" in sub.columns else "?"
        tot = len(sub)
        ax.set_title(
            f"Prune step {int(sv)}  (epoch {float(ep):.2f})\n"
            f"{tot} neurons dropped across {sub['layer'].nunique()} layers",
            fontsize=10)
        ax.set_xlabel("Neuron Index")
        ax.set_ylabel("Layer")
        ax.set_yticks(sorted(sub["layer"].unique()))
        ax.set_yticklabels([f"L{int(l)}" for l in sorted(sub["layer"].unique())], fontsize=8)
        ax.grid(True, axis="x", alpha=0.3, linestyle="--")
        ax.grid(False, axis="y")

    for si in range(n_steps, nrows * ncols):
        axes[si // ncols][si % ncols].set_visible(False)

    savefig(fig, os.path.join(out_dir, "fig5_neuron_drop_map.png"),
            "Neuron Drop Map: neuron_idx × layer, colored by EMA score")


# ═══════════════════════════════════════════════════════════════════════════════
# fig6 — CE Loss ±N Steps Around Each Prune Event
# ═══════════════════════════════════════════════════════════════════════════════
def fig_loss_around_prunes(step_df, prune_df, out_dir, window=20):
    if step_df is None or prune_df is None:
        print("  [skip] fig6: 데이터 부족")
        return

    df = step_df[step_df["loss"].notna()].sort_values("step")
    if df.empty:
        return

    step_to_loss = dict(zip(df["step"].values, df["loss"].values))
    uniq_steps   = sorted(prune_df["step"].unique())
    if not uniq_steps:
        return

    fig, ax = plt.subplots(figsize=(13, 5))
    cmap6 = cm.plasma(np.linspace(0, 1, len(uniq_steps)))

    for ci, ps in enumerate(uniq_steps):
        xs_rel, ys_l = [], []
        for offset in range(-window, window + 1):
            s = int(ps) + offset
            if s in step_to_loss:
                xs_rel.append(offset)
                ys_l.append(step_to_loss[s])
        if xs_rel:
            ax.plot(xs_rel, ys_l, lw=0.9, alpha=0.65, color=cmap6[ci])

    ax.axvline(0, color="red", lw=1.5, linestyle="--", label="Prune event", zorder=5)
    sm = plt.cm.ScalarMappable(cmap="plasma",
                               norm=plt.Normalize(vmin=min(uniq_steps), vmax=max(uniq_steps)))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Prune step")
    ax.set_xlabel("Steps relative to prune event")
    ax.set_ylabel("CE Loss")
    ax.legend(fontsize=9)

    savefig(fig, os.path.join(out_dir, "fig6_loss_around_prunes.png"),
            f"CE Loss Dynamics ±{window} Steps Around Each Prune Event")


# ═══════════════════════════════════════════════════════════════════════════════
# fig7 — Cumulative Neurons Dropped per Layer
# ═══════════════════════════════════════════════════════════════════════════════
def fig_cumulative_drop(prune_df, out_dir):
    if prune_df is None:
        print("  [skip] fig7: prune_events 없음")
        return

    all_layers = sorted(prune_df["layer"].unique())
    n_layers   = len(all_layers)
    colors_c   = cm.plasma(np.linspace(0, 1, max(n_layers, 1)))

    fig, ax = plt.subplots(figsize=(13, 6))
    for ci, li in enumerate(all_layers):
        sub = prune_df[prune_df["layer"] == li].sort_values("step")
        if sub.empty:
            continue
        xs = sub["step"].values
        ys = sub["n_pruned"].cumsum().values
        ax.step(xs, ys, where="post", color=colors_c[ci],
                lw=1.8, alpha=0.9, label=f"L{int(li)}")

    # total cumulative
    total_cum = prune_df.sort_values("step").groupby("step")["n_pruned"].sum().cumsum()
    ax.step(total_cum.index, total_cum.values, where="post",
            color="black", lw=2.5, linestyle="--", label="Total", zorder=5)

    ax.set_xlabel("Step")
    ax.set_ylabel("Cumulative Neurons Dropped")
    ax.legend(title="Layer", fontsize=8, ncol=max(1, n_layers // 8), loc="upper left")

    # target total 표시
    if "target_total" in prune_df.columns:
        target = prune_df["target_total"].iloc[-1]
        ax.axhline(target, color="red", lw=1.2, linestyle=":", label=f"Target ({int(target)})")
        ax.legend(title="Layer", fontsize=8, ncol=max(1, n_layers // 8), loc="upper left")

    savefig(fig, os.path.join(out_dir, "fig7_cumulative_drop.png"),
            "Cumulative Neurons Dropped per Layer")


# ═══════════════════════════════════════════════════════════════════════════════
# fig0 — Dashboard (2×4)
# ═══════════════════════════════════════════════════════════════════════════════
def fig_dashboard(step_df, eval_df, prune_df, activity_df, out_dir):
    if step_df is None:
        print("  [skip] fig0: step_metrics 없음")
        return

    # 컬럼명 호환 (구 버전: loss / 신 버전: ce_loss)
    if "ce_loss" in step_df.columns:
        step_df = step_df.rename(columns={"ce_loss": "loss"})

    df = step_df[step_df["loss"].notna()].sort_values("step")
    if df.empty:
        return

    steps = df["step"].values
    prune_steps_uniq = sorted(prune_df["step"].unique()) if prune_df is not None else []

    fig, axes = plt.subplots(2, 4, figsize=(22, 9))

    # [0,0] CE Loss
    ax = axes[0, 0]
    ax.plot(steps, df["loss"].values, lw=0.7, color=CLR["raw"], alpha=0.5)
    ax.plot(steps, rolling(df["loss"]).values, lw=1.8, color=CLR["ce"])
    shade_phases(ax, df)
    for ps in prune_steps_uniq:
        ax.axvline(ps, color=CLR["drop"], lw=0.7, alpha=0.4, ls="--")
    ax.set_title("CE Loss"); ax.set_xlabel("Step")

    # [0,1] Reg Loss
    ax = axes[0, 1]
    if "reg_loss" in df.columns and df["reg_loss"].notna().any():
        ax.plot(steps, df["reg_loss"].values, lw=0.7, color=CLR["raw"], alpha=0.5)
        ax.plot(steps, rolling(df["reg_loss"]).values, lw=1.8, color=CLR["reg"])
        shade_phases(ax, df)
        for ps in prune_steps_uniq:
            ax.axvline(ps, color=CLR["drop"], lw=0.7, alpha=0.4, ls="--")
    ax.set_title("Reg Loss"); ax.set_xlabel("Step")

    # [0,2] Active Neuron Ratio
    ax = axes[0, 2]
    if "active_ratio" in df.columns:
        ax.plot(steps, df["active_ratio"].values * 100, lw=1.5, color=CLR["active"])
        ax.set_ylim(0, 105)
    for ps in prune_steps_uniq:
        ax.axvline(ps, color=CLR["drop"], lw=0.7, alpha=0.4, ls="--")
    ax.set_title("Active Neuron Ratio (%)"); ax.set_xlabel("Step")

    # [0,3] Eval Accuracy
    ax = axes[0, 3]
    if eval_df is not None and "eval_acc" in eval_df.columns:
        ev = eval_df.dropna(subset=["epoch", "eval_acc"]).sort_values("epoch")
        acc = ev["eval_acc"].values
        if acc.max() <= 1.0:
            acc = acc * 100
        ax.plot(ev["epoch"].values, acc, "o-", color=CLR["acc"], lw=1.5, ms=6)
    ax.set_title("Eval Accuracy (%)"); ax.set_xlabel("Epoch")

    # [1,0] Total Loss
    ax = axes[1, 0]
    if "total_loss" in df.columns and df["total_loss"].notna().any():
        ax.plot(steps, df["total_loss"].values, lw=0.7, color=CLR["raw"], alpha=0.5)
        ax.plot(steps, rolling(df["total_loss"]).values, lw=1.8, color=CLR["total"])
        shade_phases(ax, df)
        for ps in prune_steps_uniq:
            ax.axvline(ps, color=CLR["drop"], lw=0.7, alpha=0.4, ls="--")
    ax.set_title("Total Loss"); ax.set_xlabel("Step")

    # [1,1] Cumulative drop per layer
    ax = axes[1, 1]
    if prune_df is not None:
        all_layers = sorted(prune_df["layer"].unique())
        colors_d   = cm.viridis(np.linspace(0, 1, max(len(all_layers), 1)))
        for ci, li in enumerate(all_layers):
            sub = prune_df[prune_df["layer"] == li].sort_values("step")
            if not sub.empty:
                xs = sub["step"].values
                ys = sub["n_pruned"].cumsum().values
                ax.step(xs, ys, where="post", color=colors_d[ci], lw=1.2, alpha=0.85)
    ax.set_title("Cumulative Drop per Layer"); ax.set_xlabel("Step")

    # [1,2] Layer activity heatmap (mini)
    ax = axes[1, 2]
    if activity_df is not None:
        try:
            piv = activity_df.pivot_table(index="layer", columns="step",
                                          values="active_ratio", aggfunc="mean") * 100
            all_s = list(piv.columns)
            all_l = list(piv.index)
            mat   = piv.values
            im = ax.imshow(mat, aspect="auto", origin="upper", cmap="YlOrRd_r",
                           vmin=0, vmax=100, interpolation="nearest")
            plt.colorbar(im, ax=ax, label="Active %", shrink=0.8)
            ax.set_yticks(range(len(all_l)))
            ax.set_yticklabels([f"L{l}" for l in all_l], fontsize=6)
            ax.set_xticks(range(len(all_s)))
            ax.set_xticklabels([f"{int(s)}" for s in all_s], fontsize=6, rotation=45)
        except Exception:
            pass
    ax.set_title("Layer Active % (Prune Events)")

    # [1,3] Min EMA score of pruned neurons
    ax = axes[1, 3]
    if prune_df is not None and "score_min" in prune_df.columns:
        all_layers = sorted(prune_df["layer"].unique())
        colors_s   = cm.plasma(np.linspace(0, 1, max(len(all_layers), 1)))
        for ci, li in enumerate(all_layers):
            sub = prune_df[prune_df["layer"] == li].sort_values("step")
            if not sub.empty:
                ax.scatter(sub["step"].values, sub["score_min"].values,
                           s=20, color=colors_s[ci], alpha=0.75, zorder=3)
    ax.set_title("Min EMA Score of Pruned Neurons"); ax.set_xlabel("Step")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.5f}"))

    savefig(fig, os.path.join(out_dir, "fig0_dashboard.png"),
            "Reg-Prune Training Dashboard")


# ═══════════════════════════════════════════════════════════════════════════════
# run_single / run_sweep / main
# ═══════════════════════════════════════════════════════════════════════════════

def run_single(output_dir: str):
    out_path    = Path(output_dir)
    metrics_dir = str(out_path / "reg_prune_metrics")
    plot_dir    = os.path.join(metrics_dir, "plots")

    if not os.path.isdir(metrics_dir):
        print(f"[SKIP] reg_prune_metrics 없음: {metrics_dir}")
        return

    os.makedirs(plot_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  Run : {out_path.name}")
    print(f"  → {plot_dir}")
    print(f"{'='*60}")

    step_df     = load(metrics_dir, "step_metrics.csv")
    if step_df is not None and "ce_loss" in step_df.columns:
        step_df = step_df.rename(columns={"ce_loss": "loss"})
    eval_df     = load(metrics_dir, "eval_metrics.csv")
    prune_df    = load(metrics_dir, "prune_events.csv")
    activity_df = load(metrics_dir, "neuron_activity.csv")
    dropmap_df  = load(metrics_dir, "neuron_drop_map.csv")

    for name, df in [("step_metrics", step_df), ("eval_metrics", eval_df),
                     ("prune_events", prune_df), ("neuron_activity", activity_df),
                     ("neuron_drop_map", dropmap_df)]:
        n = len(df) if df is not None else 0
        print(f"  {name:<22}: {n:>6} rows")
    print()

    fig_dashboard(step_df, eval_df, prune_df, activity_df, plot_dir)
    fig_loss_curve(step_df, prune_df, plot_dir)
    fig_eval_curve(eval_df, prune_df, plot_dir)
    fig_prune_timeline(prune_df, plot_dir)
    fig_neuron_heatmap(activity_df, prune_df, plot_dir)
    fig_neuron_drop_map(dropmap_df, plot_dir)
    fig_loss_around_prunes(step_df, prune_df, plot_dir)
    fig_cumulative_drop(prune_df, plot_dir)

    print(f"\n  완료: {plot_dir}/\n")


def run_sweep(results_root: str):
    out_base = Path(results_root) / "output" / "reg_prune"
    if not out_base.exists():
        print(f"[ERROR] output/reg_prune 없음: {out_base}")
        return
    runs = sorted(p for p in out_base.iterdir() if p.is_dir())
    if not runs:
        print("[ERROR] 실험 폴더 없음")
        return
    print(f"찾은 run: {len(runs)}개")
    for out_dir in runs:
        run_single(str(out_dir))


def main():
    ap = argparse.ArgumentParser(description="Reg-Prune metrics 시각화")
    ap.add_argument("--output_dir",   help="단일 run output 폴더 (reg_prune_metrics/ 포함)")
    ap.add_argument("--results_root", help="medmcqa-finetune-results 루트 (전체 sweep)")
    args = ap.parse_args()

    if args.results_root:
        run_sweep(args.results_root)
    elif args.output_dir:
        run_single(args.output_dir)
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
