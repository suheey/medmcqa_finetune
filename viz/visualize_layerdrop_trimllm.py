"""
visualize_layerdrop_trimllm.py — TrimLLM-style layerdrop 결과 시각화

train_full_mc_layerdrop_trimllm.py 가 저장한
  {output_dir}/trimllm_metrics/ 폴더의 CSV 파일들을 읽어서 다음을 생성:

  fig1_loss_lr_drops.png  — Training Loss & LR + drop event 수직선 (TrimLLM 그림1 스타일)
  fig2_drop_cost_heatmap.png — FFN drop cost heatmap (TrimLLM 그림2 스타일)
  fig3_drop_sequence.png  — drop된 layer 번호 순서 확인 (뒤 layer 먼저인지)

Usage:
  python visualize_layerdrop_trimllm.py --output_dir <output_dir>
  # 학습 중에도 실행 가능 (저장된 CSV만 읽음)
"""

import argparse
import csv
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "font.size":        10,
})


# ── CSV 로딩 유틸 ─────────────────────────────────────────────────────────────

def _read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_metrics(output_dir):
    metrics_dir = os.path.join(output_dir, "trimllm_metrics")
    return {
        "step":  _read_csv(os.path.join(metrics_dir, "step_metrics.csv")),
        "scan":  _read_csv(os.path.join(metrics_dir, "layer_scan.csv")),
        "drop":  _read_csv(os.path.join(metrics_dir, "drop_events.csv")),
        "eval":  _read_csv(os.path.join(metrics_dir, "eval_metrics.csv")),
    }


def _flt(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ── Figure 1: Training Loss & LR with drop events ─────────────────────────────

def plot_loss_lr_drops(data, out_path, task_name=""):
    step_rows = data["step"]
    drop_rows  = data["drop"]

    if not step_rows:
        print(f"  [skip] step_metrics.csv 없음 → {out_path}")
        return

    steps  = [int(r["step"])     for r in step_rows if r.get("loss")]
    losses = [_flt(r["loss"])    for r in step_rows if r.get("loss")]
    lrs    = [_flt(r.get("learning_rate")) for r in step_rows if r.get("loss")]

    # remove None lr
    has_lr = any(v is not None for v in lrs)

    # moving average (30-step window)
    win = 30
    loss_ma = np.convolve(losses, np.ones(win) / win, mode='same')
    # edge correction: fill start/end with raw values
    for i in range(min(win // 2, len(losses))):
        loss_ma[i] = np.mean(losses[:i+1])
        loss_ma[-(i+1)] = np.mean(losses[-(i+1):])

    # drop event steps
    ffn_drop_steps = []
    for r in drop_rows:
        s = _flt(r.get("step"))
        if s is not None:
            ffn_drop_steps.append(int(s))

    nrows = 2 if has_lr else 1
    fig, axes = plt.subplots(
        nrows, 1,
        figsize=(14, 6 if has_lr else 4),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]} if has_lr else {},
    )
    if nrows == 1:
        axes = [axes]

    ax_loss = axes[0]
    ax_lr   = axes[1] if has_lr else None

    # — loss panel —
    ax_loss.plot(steps, losses, color="#cccccc", linewidth=0.6, alpha=0.7,
                 label="loss (raw)", zorder=1)
    ax_loss.plot(steps, loss_ma, color="#e67e00", linewidth=1.4,
                 label=f"loss ({win}-step avg)", zorder=2)

    for s in ffn_drop_steps:
        ax_loss.axvline(x=s, color="#cc2222", linestyle="--", linewidth=1.2,
                        alpha=0.85, zorder=3)

    if ffn_drop_steps:
        ffn_patch = mpatches.Patch(color="#cc2222", label="ffn drop")
        handles, labels_ = ax_loss.get_legend_handles_labels()
        ax_loss.legend(handles=handles + [ffn_patch], fontsize=8, loc="upper right")
    else:
        ax_loss.legend(fontsize=8, loc="upper right")

    ax_loss.set_ylabel("Training Loss")
    title = "Training Loss & Learning Rate with Layer Drop Events"
    if task_name:
        title += f"  [{task_name}]"
    ax_loss.set_title(title, fontsize=11)
    ax_loss.grid(True, alpha=0.3, linestyle="--")

    # — lr panel —
    if ax_lr is not None:
        lr_vals = [v if v is not None else float('nan') for v in lrs]
        ax_lr.plot(steps, lr_vals, color="#4477cc", linewidth=1.2, label="learning rate")
        for s in ffn_drop_steps:
            ax_lr.axvline(x=s, color="#cc2222", linestyle="--", linewidth=1.2,
                          alpha=0.85)
        ax_lr.set_ylabel("Learning Rate")
        ax_lr.set_xlabel("Step")
        ax_lr.grid(True, alpha=0.3, linestyle="--")
        ax_lr.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter(useMathText=True))
        ax_lr.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    else:
        axes[-1].set_xlabel("Step")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {out_path}")


# ── Figure 2: FFN Drop Cost Heatmap ──────────────────────────────────────────

def plot_drop_cost_heatmap(data, out_path, task_name=""):
    scan_rows = data["scan"]
    drop_rows  = data["drop"]

    if not scan_rows:
        print(f"  [skip] layer_scan.csv 없음 → {out_path}")
        return

    # FFN scan only (we only drop FFN)
    ffn_rows = [r for r in scan_rows if r.get("type") == "ffn"]
    if not ffn_rows:
        print(f"  [skip] layer_scan.csv에 ffn 데이터 없음 → {out_path}")
        return

    drop_iters = sorted(set(int(r["drop_iter"]) for r in ffn_rows))
    layer_idxs = sorted(set(int(r["layer_idx"]) for r in ffn_rows))
    n_iters  = len(drop_iters)
    n_layers = len(layer_idxs)

    iter_idx_map  = {it: i for i, it in enumerate(drop_iters)}
    layer_idx_map = {li: i for i, li in enumerate(layer_idxs)}

    # drop cost matrix: layer × iter
    mat = np.full((n_layers, n_iters), np.nan)
    for r in ffn_rows:
        dc = _flt(r.get("drop_cost"))
        if dc is None:
            continue
        li = int(r["layer_idx"])
        it = int(r["drop_iter"])
        mat[layer_idx_map[li], iter_idx_map[it]] = dc

    # dropped layers per iter
    dropped_per_iter = {}
    for r in drop_rows:
        it = _flt(r.get("drop_iter"))
        li = _flt(r.get("dropped_layer_idx"))
        if it is not None and li is not None:
            dropped_per_iter[int(it)] = int(li)

    # compute color range symmetric around 0
    valid = mat[~np.isnan(mat)]
    vmax = np.percentile(np.abs(valid), 95) if len(valid) else 0.3
    vmin = -vmax

    fig, ax = plt.subplots(figsize=(max(6, n_iters * 1.4 + 2), max(5, n_layers * 0.4 + 2)))

    im = ax.imshow(mat, aspect='auto', cmap='RdYlGn_r',
                   vmin=vmin, vmax=vmax,
                   origin='upper', interpolation='nearest')

    # colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Drop Cost  (red=expensive, green=cheap)", fontsize=9)

    # axis labels
    ax.set_xticks(range(n_iters))
    ax.set_xticklabels([f"Iter {it}" for it in drop_iters], fontsize=8)
    ax.set_yticks(range(n_layers))
    ax.set_yticklabels([f"Layer {li}" for li in layer_idxs], fontsize=8)
    ax.set_xlabel("Drop Iteration", fontsize=10)
    ax.set_ylabel("Layer Index", fontsize=10)

    title = "FFN Drop Cost per Layer  (red=expensive to drop, green=cheap)"
    if task_name:
        title += f"\n[{task_name}]"
    ax.set_title(title, fontsize=10)

    # highlight actually-dropped cells with black rectangle
    for it, li in dropped_per_iter.items():
        if it in iter_idx_map and li in layer_idx_map:
            col = iter_idx_map[it]
            row = layer_idx_map[li]
            rect = plt.Rectangle(
                (col - 0.5, row - 0.5), 1, 1,
                linewidth=2.5, edgecolor='black', facecolor='none', zorder=5,
            )
            ax.add_patch(rect)

    # drop cost values as text (only if small enough matrix)
    if n_iters * n_layers <= 200:
        for row in range(n_layers):
            for col in range(n_iters):
                v = mat[row, col]
                if not np.isnan(v):
                    ax.text(col, row, f"{v:.2f}", ha='center', va='center',
                            fontsize=6, color='black', alpha=0.7)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {out_path}")


# ── Figure 3: Drop Sequence (뒤 layer 먼저 선택됐는지 확인) ────────────────────

def plot_drop_sequence(data, out_path, num_layers=None, task_name=""):
    drop_rows = data["drop"]
    if not drop_rows:
        # JSON fallback은 제거됨 — CSV만 사용
        print(f"  [skip] drop_events.csv 없음 → {out_path}")
        return

    drop_iters   = [int(r["drop_iter"]) for r in drop_rows]
    dropped_idxs = [int(r["dropped_layer_idx"]) for r in drop_rows]

    fig, ax = plt.subplots(figsize=(max(5, len(drop_iters) * 1.2 + 2), 4))

    colors = plt.cm.RdYlGn_r(
        np.linspace(0.1, 0.9, len(dropped_idxs))
    ) if dropped_idxs else []

    bars = ax.bar(drop_iters, dropped_idxs, color=colors, edgecolor="black",
                  linewidth=0.8, width=0.6)
    for bar, li in zip(bars, dropped_idxs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"L{li}", ha='center', va='bottom', fontsize=9, fontweight='bold')

    if num_layers:
        ax.axhline(y=num_layers * 0.5, color='gray', linestyle='--',
                   linewidth=1, alpha=0.6, label='50% depth')
        ax.set_ylim(0, num_layers + 1)
        ax.legend(fontsize=8)
        ax.axhspan(num_layers * 0.5, num_layers, alpha=0.05, color='green',
                   label='back half')

    ax.set_xlabel("Drop Iteration", fontsize=10)
    ax.set_ylabel("Dropped Layer Index", fontsize=10)
    title = "Drop Sequence: Which Layer Was Dropped Each Iteration"
    if task_name:
        title += f"  [{task_name}]"
    ax.set_title(title, fontsize=10)
    ax.set_xticks(drop_iters)
    ax.grid(True, axis='y', alpha=0.4, linestyle='--')

    # 후반부 여부 판단
    if num_layers and dropped_idxs:
        back_count = sum(1 for li in dropped_idxs if li >= num_layers * 0.5)
        ratio = back_count / len(dropped_idxs)
        verdict = "✓ 후반부 layer 먼저 선택됨" if ratio >= 0.5 else "✗ 전반부 layer 선택됨 (확인 필요)"
        ax.text(0.02, 0.95, f"후반부 선택 비율: {ratio:.0%}  {verdict}",
                transform=ax.transAxes, fontsize=9,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {out_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True,
                        help="train_full_mc_layerdrop_trimllm.py 의 output_dir")
    parser.add_argument("--num_layers", type=int, default=None,
                        help="모델 layer 수 (drop sequence 시각화 시 사용)")
    parser.add_argument("--task_name", type=str, default="",
                        help="그래프 제목에 표시할 task 이름 (자동 감지 가능)")
    args = parser.parse_args()

    out_dir = args.output_dir
    plot_dir = os.path.join(out_dir, "trimllm_plots")
    os.makedirs(plot_dir, exist_ok=True)

    data = load_metrics(out_dir)

    # task_name 자동 감지
    task_name = args.task_name
    if not task_name and data["eval"]:
        # eval_metrics.csv에서 task 이름 추출 불가, output_dir 이름에서 추정
        for kw in ("medmcqa", "piqa", "sciq", "lex_glue"):
            if kw in out_dir:
                task_name = kw
                break

    # num_layers 자동 감지
    num_layers = args.num_layers
    if num_layers is None and data["scan"]:
        try:
            num_layers = max(int(r["layer_idx"]) for r in data["scan"]) + 1
        except Exception:
            pass

    total = sum(len(v) for v in data.values())
    if total == 0:
        print(f"[warn] trimllm_metrics/ 가 비어있거나 존재하지 않습니다: {out_dir}/trimllm_metrics/")
        print("       학습이 아직 완료되지 않았거나 metrics_logger가 활성화되지 않았습니다.")
        return

    print(f"\n[TrimLLM 시각화]  output_dir: {out_dir}")
    print(f"  step_metrics 행 수  : {len(data['step'])}")
    print(f"  layer_scan 행 수    : {len(data['scan'])}")
    print(f"  drop_events 행 수   : {len(data['drop'])}")
    print(f"  eval_metrics 행 수  : {len(data['eval'])}")

    # Fig 1: Training loss & LR with drop events
    plot_loss_lr_drops(
        data,
        out_path=os.path.join(plot_dir, "fig1_loss_lr_drops.png"),
        task_name=task_name,
    )

    # Fig 2: FFN Drop Cost Heatmap
    plot_drop_cost_heatmap(
        data,
        out_path=os.path.join(plot_dir, "fig2_drop_cost_heatmap.png"),
        task_name=task_name,
    )

    print(f"\n그림 저장 완료: {plot_dir}/")
    print("  fig1_loss_lr_drops.png    : Training Loss & LR + drop event 수직선")
    print("  fig2_drop_cost_heatmap.png: FFN drop cost heatmap (layer × drop iteration)")


if __name__ == "__main__":
    main()
