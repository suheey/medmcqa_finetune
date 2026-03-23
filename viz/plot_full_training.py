"""
plot_full_training.py
HF Trainer가 저장하는 trainer_state.json을 읽어
fig1_loss_curve.png / fig2_eval_curve.png 생성

Usage:
  python plot_full_training.py --output_dir output_full_piqa_1b
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def load_log_history(output_dir: Path):
    """trainer_state.json 또는 최신 checkpoint 안의 것을 읽음"""
    candidates = [
        output_dir / "trainer_state.json",
    ]
    # checkpoint 안에 있을 수 있음
    for ckpt in sorted(output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0, reverse=True):
        candidates.append(ckpt / "trainer_state.json")

    for path in candidates:
        if path.exists():
            with open(path) as f:
                state = json.load(f)
            print(f"trainer_state.json 로드: {path}")
            return state.get("log_history", [])

    raise FileNotFoundError(f"{output_dir} 에서 trainer_state.json 을 찾을 수 없습니다.")


def parse_history(log_history):
    train_steps, train_losses, train_lrs = [], [], []
    eval_steps, eval_losses, eval_accs = [], [], []

    for entry in log_history:
        step = entry.get("step", 0)
        if "loss" in entry:
            train_steps.append(step)
            train_losses.append(entry["loss"])
            train_lrs.append(entry.get("learning_rate", float("nan")))
        if "eval_loss" in entry:
            eval_steps.append(step)
            eval_losses.append(entry["eval_loss"])
            eval_accs.append(entry.get("eval_accuracy", None))

    return (train_steps, train_losses, train_lrs,
            eval_steps, eval_losses, eval_accs)


def rolling_avg(values, window=30):
    result = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        result.append(sum(values[lo:i+1]) / (i - lo + 1))
    return result


def fig1_loss_curve(train_steps, train_losses, train_lrs, out_path):
    fig, (ax_loss, ax_lr) = plt.subplots(2, 1, figsize=(14, 7),
                                          gridspec_kw={"height_ratios": [3, 1]},
                                          sharex=True)
    fig.suptitle("Training Loss & Learning Rate", fontsize=14, fontweight="bold")

    # loss
    ax_loss.plot(train_steps, train_losses, color="lightgray", linewidth=0.6,
                 alpha=0.7, label="loss (raw)")
    if len(train_losses) >= 5:
        avg = rolling_avg(train_losses, 30)
        ax_loss.plot(train_steps, avg, color="orange", linewidth=2,
                     label="loss (30-step avg)")
    ax_loss.set_ylabel("Training Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.4)
    ax_loss.legend(loc="upper right", fontsize=9)
    ax_loss.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    # lr
    ax_lr.plot(train_steps, train_lrs, color="violet", linewidth=1.5)
    ax_lr.set_ylabel("Learning Rate")
    ax_lr.set_xlabel("Step")
    ax_lr.grid(True, linestyle="--", alpha=0.4)
    ax_lr.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"저장: {out_path}")


def fig2_eval_curve(eval_steps, eval_losses, eval_accs, out_path):
    has_acc = any(a is not None for a in eval_accs)
    n_panels = 2 if has_acc else 1
    fig, axes = plt.subplots(n_panels, 1, figsize=(12, 4 * n_panels), sharex=True)
    if n_panels == 1:
        axes = [axes]
    fig.suptitle("Evaluation Metrics per Epoch", fontsize=14, fontweight="bold")

    # eval loss
    axes[0].plot(eval_steps, eval_losses, marker="o", color="steelblue",
                 linewidth=1.8, markersize=5, label="eval loss")
    axes[0].set_ylabel("Eval Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=9)

    # eval accuracy
    if has_acc:
        clean_accs = [a if a is not None else float("nan") for a in eval_accs]
        axes[1].plot(eval_steps, clean_accs, marker="s", color="green",
                     linewidth=1.8, markersize=5, label="eval accuracy")
        axes[1].set_ylabel("Eval Accuracy")
        axes[1].set_ylim(0, 1.05)
        axes[1].grid(True, linestyle="--", alpha=0.4)
        axes[1].legend(fontsize=9)

    axes[-1].set_xlabel("Step")
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"저장: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    plots_dir = output_dir / "training_plots"
    plots_dir.mkdir(exist_ok=True)

    log_history = load_log_history(output_dir)
    if not log_history:
        print("log_history가 비어있습니다. 학습이 완료됐는지 확인하세요.")
        return

    train_steps, train_losses, train_lrs, eval_steps, eval_losses, eval_accs = parse_history(log_history)

    print(f"train steps: {len(train_steps)}, eval steps: {len(eval_steps)}")

    if train_steps:
        fig1_loss_curve(train_steps, train_losses, train_lrs,
                        plots_dir / "fig1_loss_curve.png")

    if eval_steps:
        fig2_eval_curve(eval_steps, eval_losses, eval_accs,
                        plots_dir / "fig2_eval_curve.png")

    print(f"\n완료. 결과: {plots_dir}/")


if __name__ == "__main__":
    main()
