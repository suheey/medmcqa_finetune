"""
plot_trimllm_results.py — TrimLLM 결과 시각화

사용법:
    python viz/plot_trimllm_results.py --model 1b
    python viz/plot_trimllm_results.py --model 1b 3b --dataset piqa medmcqa
    python viz/plot_trimllm_results.py --model 1b --out-dir /tmp/plots
"""

import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

LOGS_DIR = os.environ.get(
    "TRIMLLM_LOGS_DIR",
    "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/layerdrop_trimllm"
)
LOGS_FULL_DIR = os.environ.get(
    "LOGS_FULL_DIR",
    "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/full"
)
DEFAULT_OUT_DIR = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/plots/trimllm"

ALL_MODELS   = ["1b", "3b", "7b", "8b"]
ALL_DATASETS = ["piqa", "medmcqa", "lex_glue"]

TOTAL_LAYERS = {"1b": 16, "3b": 28, "7b": 32, "8b": 32}

MODEL_COLORS = {
    "1b": "#2196F3",
    "3b": "#FF5722",
    "7b": "#4CAF50",
    "8b": "#9C27B0",
}
DATASET_LABELS = {
    "piqa":     "PIQA",
    "medmcqa":  "MedMCQA",
    "lex_glue": "LexGLUE",
}


# ── 데이터 로드 ────────────────────────────────────────────────────────────────

def load_full():
    results = {}
    for f in glob.glob(f"{LOGS_FULL_DIR}/*/*/*/eval_step*.log"):
        parts = f.replace(LOGS_FULL_DIR + "/", "").split("/")
        if len(parts) < 4:
            continue
        model, dataset = parts[0], parts[1]
        try:
            acc = None
            for line in open(f):
                if "Accuracy" in line:
                    m = re.search(r'[\d.]+%', line)
                    if m:
                        acc = float(m.group().replace("%", ""))
            if acc is not None:
                key = (dataset, model)
                if key not in results or acc > results[key]:
                    results[key] = acc
        except Exception:
            pass
    return results


def load_trimllm(model_filter=None, dataset_filter=None):
    results = {}
    pattern = f"{LOGS_DIR}/*/*/logs_trimllm_*/eval_step*.log"
    for f in glob.glob(pattern):
        rel   = f.replace(LOGS_DIR + "/", "")
        parts = rel.split("/")
        if len(parts) < 4:
            continue
        model, dataset, log_dir = parts[0], parts[1], parts[2]

        if model_filter   and model   not in model_filter:
            continue
        if dataset_filter and dataset not in dataset_filter:
            continue
        if 'random' in log_dir:
            continue

        m = re.search(r'_drop(\d+)_rec(\d+)_(\d+)', log_dir)
        if not m:
            continue
        num_drops = int(m.group(1))

        try:
            acc = None
            for line in open(f):
                if "Accuracy" in line:
                    mv = re.search(r'[\d.]+%', line)
                    if mv:
                        acc = float(mv.group().replace("%", ""))
            if acc is not None:
                key = (model, dataset, num_drops)
                if key not in results or acc > results[key]:
                    results[key] = acc
        except Exception:
            pass
    return results


# ── Plot 1: Accuracy vs Layers Dropped ────────────────────────────────────────

def plot_accuracy_vs_drops(full, trimllm, models, datasets, out_dir):
    """데이터셋별 서브플롯: x=제거 레이어 수, y=accuracy, 모델별 선"""
    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(5 * n_ds, 4.5), sharey=False)
    if n_ds == 1:
        axes = [axes]

    for ax, dataset in zip(axes, datasets):
        for model in models:
            full_acc = full.get((dataset, model))
            pts = sorted(
                [(nd, trimllm[(model, dataset, nd)])
                 for nd in TOTAL_LAYERS
                 if (model, dataset, nd) in trimllm]
                + ([(nd, trimllm[(model, dataset, nd)])
                    for nd in range(50)
                    if (model, dataset, nd) in trimllm])
            )
            # de-dup
            seen = {}
            for nd, ac in pts:
                if nd not in seen:
                    seen[nd] = ac
            pts = sorted(seen.items())

            if not pts:
                continue

            xs, ys = zip(*pts)
            color = MODEL_COLORS.get(model, "gray")
            label = f"{model}"

            # full FT 기준선
            if full_acc is not None:
                ax.axhline(full_acc, color=color, linewidth=1.2,
                           linestyle="--", alpha=0.5)

            ax.plot(xs, ys, "o-", color=color, label=label,
                    linewidth=2, markersize=6)

            # drop0 = full_acc 점 추가
            if full_acc is not None:
                ax.plot(0, full_acc, "s", color=color, markersize=8, alpha=0.6)

        ax.set_title(DATASET_LABELS.get(dataset, dataset), fontsize=13, fontweight="bold")
        ax.set_xlabel("# Layers Dropped", fontsize=11)
        ax.set_ylabel("Accuracy (%)", fontsize=11)
        ax.legend(title="Model", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    fig.suptitle("TrimLLM: Accuracy vs Layers Dropped", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    path = os.path.join(out_dir, "01_accuracy_vs_drops.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 2: Accuracy vs Remaining Params % ────────────────────────────────────

MODEL_ARCH = {
    "1b": dict(hidden=2048, intermediate=8192, num_layers=16,
               num_q=32, num_kv=8, head_dim=64, vocab=128256),
    "3b": dict(hidden=3072, intermediate=8192, num_layers=28,
               num_q=24, num_kv=8, head_dim=128, vocab=128256),
    "7b": dict(hidden=4096, intermediate=14336, num_layers=32,
               num_q=32, num_kv=8, head_dim=128, vocab=128256),
    "8b": dict(hidden=4096, intermediate=14336, num_layers=32,
               num_q=32, num_kv=8, head_dim=128, vocab=128256),
}


def _layer_params(arch):
    H, I = arch["hidden"], arch["intermediate"]
    num_q, num_kv, hd = arch["num_q"], arch["num_kv"], arch["head_dim"]
    mlp  = 3 * I * H
    attn = (num_q + num_kv * 2 + num_q) * hd * H
    return mlp + attn


def _total_params(arch):
    emb = arch["vocab"] * arch["hidden"]
    return _layer_params(arch) * arch["num_layers"] + emb


def rem_pct(model, num_drops):
    if model not in MODEL_ARCH:
        return None
    arch  = MODEL_ARCH[model]
    total = _total_params(arch)
    kept  = _layer_params(arch) * (arch["num_layers"] - num_drops) + arch["vocab"] * arch["hidden"]
    return kept / total * 100.0


def plot_accuracy_vs_params(full, trimllm, models, datasets, out_dir):
    """x=남은 파라미터 %, y=accuracy — 공정 비교용"""
    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(5 * n_ds, 4.5), sharey=False)
    if n_ds == 1:
        axes = [axes]

    for ax, dataset in zip(axes, datasets):
        for model in models:
            full_acc = full.get((dataset, model))
            arch     = MODEL_ARCH.get(model)
            if arch is None:
                continue

            pts = {}
            for (mo, ds, nd), acc in trimllm.items():
                if mo != model or ds != dataset:
                    continue
                rp = rem_pct(model, nd)
                if rp is not None:
                    pts[rp] = acc

            if not pts:
                continue

            xs = sorted(pts.keys(), reverse=True)   # 100% → 낮은쪽
            ys = [pts[x] for x in xs]
            color = MODEL_COLORS.get(model, "gray")

            # full FT (100% params)
            if full_acc is not None:
                ax.plot(100.0, full_acc, "s", color=color, markersize=9,
                        zorder=5, label=f"{model} full")
                ax.axhline(full_acc, color=color, linewidth=1.0,
                           linestyle="--", alpha=0.4)

            ax.plot(xs, ys, "o-", color=color, label=f"{model}",
                    linewidth=2, markersize=6)

        ax.invert_xaxis()   # 오른쪽=full, 왼쪽=heavy prune
        ax.set_title(DATASET_LABELS.get(dataset, dataset), fontsize=13, fontweight="bold")
        ax.set_xlabel("Remaining Params (%)", fontsize=11)
        ax.set_ylabel("Accuracy (%)", fontsize=11)
        ax.legend(title="Model", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))

    fig.suptitle("TrimLLM: Accuracy vs Remaining Parameters", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    path = os.path.join(out_dir, "02_accuracy_vs_remaining_params.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 3: Delta vs Full FT ───────────────────────────────────────────────────

def plot_delta_vs_params(full, trimllm, models, datasets, out_dir):
    """x=남은 파라미터 %, y=Δaccuracy (vs full FT)"""
    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(5 * n_ds, 4.5), sharey=True)
    if n_ds == 1:
        axes = [axes]

    for ax, dataset in zip(axes, datasets):
        for model in models:
            full_acc = full.get((dataset, model))
            if full_acc is None:
                continue

            pts = {}
            for (mo, ds, nd), acc in trimllm.items():
                if mo != model or ds != dataset:
                    continue
                rp = rem_pct(model, nd)
                if rp is not None:
                    pts[rp] = acc - full_acc

            if not pts:
                continue

            xs = sorted(pts.keys(), reverse=True)
            ys = [pts[x] for x in xs]
            color = MODEL_COLORS.get(model, "gray")

            ax.plot(xs, ys, "o-", color=color, label=model,
                    linewidth=2, markersize=6)
            ax.plot(100.0, 0, "s", color=color, markersize=9, alpha=0.6)

        ax.axhline(0, color="black", linewidth=1.2, linestyle="-")
        ax.fill_between([0, 105], 0, -100, alpha=0.04, color="red")
        ax.fill_between([0, 105], 0,  100, alpha=0.04, color="green")

        ax.invert_xaxis()
        ax.set_xlim(105, -2)
        ax.set_title(DATASET_LABELS.get(dataset, dataset), fontsize=13, fontweight="bold")
        ax.set_xlabel("Remaining Params (%)", fontsize=11)
        ax.set_ylabel("Δ Accuracy vs Full FT (pp)", fontsize=11)
        ax.legend(title="Model", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))

    axes[0].set_ylabel("Δ Accuracy vs Full FT (pp)", fontsize=11)
    fig.suptitle("TrimLLM: Accuracy Drop vs Remaining Parameters", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    path = os.path.join(out_dir, "03_delta_vs_remaining_params.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 4: 모델별 heatmap (dataset × drop) ───────────────────────────────────

def plot_heatmap(full, trimllm, models, datasets, out_dir):
    """모델별 heatmap: rows=dataset, cols=num_drops, cell=Δacc"""
    all_drops = sorted({nd for (_, _, nd) in trimllm})
    if not all_drops:
        return []

    paths = []
    for model in models:
        data   = np.full((len(datasets), len(all_drops)), np.nan)
        has    = False

        for i, ds in enumerate(datasets):
            for j, nd in enumerate(all_drops):
                acc      = trimllm.get((model, ds, nd))
                full_acc = full.get((ds, model))
                if acc is not None and full_acc is not None:
                    data[i, j] = acc - full_acc
                    has = True

        if not has:
            continue

        fig, ax = plt.subplots(figsize=(max(6, len(all_drops) * 1.3), 2.8))

        vmax = max(abs(np.nanmin(data)), abs(np.nanmax(data)))
        vmax = max(vmax, 1)
        im   = ax.imshow(data, aspect="auto", cmap="RdYlGn",
                         vmin=-vmax, vmax=vmax)

        ax.set_xticks(range(len(all_drops)))
        ax.set_xticklabels([f"drop{nd}\n({rem_pct(model, nd):.0f}%)" for nd in all_drops],
                           fontsize=9)
        ax.set_yticks(range(len(datasets)))
        ax.set_yticklabels([DATASET_LABELS.get(ds, ds) for ds in datasets], fontsize=10)

        for i in range(len(datasets)):
            for j in range(len(all_drops)):
                v = data[i, j]
                if not np.isnan(v):
                    txt = f"{v:+.1f}"
                    color = "white" if abs(v) > vmax * 0.6 else "black"
                    ax.text(j, i, txt, ha="center", va="center",
                            fontsize=10, fontweight="bold", color=color)

        plt.colorbar(im, ax=ax, label="Δ Accuracy (pp)")
        ax.set_title(f"TrimLLM {model} — Δ Accuracy vs Full FT\n"
                     f"(x-axis: layers dropped / remaining params %)",
                     fontsize=12, fontweight="bold")
        fig.tight_layout()

        path = os.path.join(out_dir, f"04_heatmap_{model}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    return paths


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",    nargs="+", default=None)
    p.add_argument("--dataset",  nargs="+", default=None)
    p.add_argument("--logs-dir", default=None)
    p.add_argument("--out-dir",  default=None)
    args = p.parse_args()

    global LOGS_DIR
    if args.logs_dir:
        LOGS_DIR = args.logs_dir

    models   = args.model   or ALL_MODELS
    datasets = args.dataset or ALL_DATASETS
    out_dir  = args.out_dir or DEFAULT_OUT_DIR

    os.makedirs(out_dir, exist_ok=True)

    full    = load_full()
    trimllm = load_trimllm(model_filter=models, dataset_filter=datasets)

    found = {(mo, ds, nd) for (mo, ds, nd) in trimllm
             if mo in models and ds in datasets}
    print(f"[TrimLLM] {len(found)} entries loaded")
    print(f"[Output ] {out_dir}\n")

    saved = []

    p1 = plot_accuracy_vs_drops(full, trimllm, models, datasets, out_dir)
    saved.append(p1)
    print(f"  [1/4] {p1}")

    p2 = plot_accuracy_vs_params(full, trimllm, models, datasets, out_dir)
    saved.append(p2)
    print(f"  [2/4] {p2}")

    p3 = plot_delta_vs_params(full, trimllm, models, datasets, out_dir)
    saved.append(p3)
    print(f"  [3/4] {p3}")

    p4s = plot_heatmap(full, trimllm, models, datasets, out_dir)
    saved.extend(p4s)
    for p in p4s:
        print(f"  [4/4] {p}")

    print(f"\nDone. {len(saved)} plot(s) saved to:\n  {out_dir}/")


if __name__ == "__main__":
    main()
