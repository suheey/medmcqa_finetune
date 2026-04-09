"""
plot_uniform_vs_actual_cut.py

Uniform 70% cut (모든 레이어 동일) vs Actual gaussian_3q cut (레이어별 차등)
두 방식을 나란히 비교 + L0이 random하게 잘려도 되는 이유 시각화.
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

RESULTS_BASE = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/output/elastic"
DEFAULT_OUT  = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/plots/neuron_dist_per_layer"


def find_mav_path(dataset):
    for m in ["step_late", "gaussian_3q"]:
        files = sorted(glob.glob(
            f"{RESULTS_BASE}/method/{m}/{dataset}/drop5pct*/activation_scores/layer_mav.json"))
        if files:
            return files[0]
    return None


def find_report(method, dataset, drop_pct):
    files = sorted(glob.glob(
        f"{RESULTS_BASE}/method/{method}/{dataset}/drop{drop_pct}pct*/pruning_report.json"))
    if files:
        d = json.load(open(files[0]))
        if "layers" in d:
            return d
    return None


def load_mav(path):
    d = json.load(open(path))
    return {int(k): np.array(v, dtype=np.float32) for k, v in d.items()}


# ── Plot 1: Uniform vs Actual 나란히 비교 (16 레이어 grid) ────────────────────

def plot_compare_grid(mav, report, dataset, drop_pct, out_dir):
    layers = sorted(mav.keys())
    n      = len(layers)

    # 실제 gaussian_3q per-layer keep count
    layer_n_keep = {li: report["layers"][str(li)]["n_keep"] for li in layers}
    layer_dp     = {li: 100 - report["layers"][str(li)]["keep_ratio_pct"] for li in layers}

    fig, axes = plt.subplots(n, 2, figsize=(13, n * 2.2))

    fig.suptitle(
        f"Uniform drop={drop_pct}% (left)  vs  Actual gaussian_3q drop={drop_pct}% (right) — {dataset.upper()}\n"
        f"Left: every layer loses exactly {drop_pct}% of its neurons\n"
        f"Right: early layers lose ~25%, late layers lose ~99%",
        fontsize=12, fontweight="bold", y=1.005
    )

    for idx, li in enumerate(layers):
        arr  = mav[li]
        n_total = len(arr)
        sorted_idx = np.argsort(arr)

        # ── Uniform: 하위 drop_pct% 제거
        n_drop_uni  = int(n_total * drop_pct / 100)
        n_keep_uni  = n_total - n_drop_uni
        dropped_uni = arr[sorted_idx[:n_drop_uni]]
        kept_uni    = arr[sorted_idx[n_drop_uni:]]
        thresh_uni  = arr[sorted_idx[n_drop_uni - 1]] if n_drop_uni > 0 else 0.0

        # ── Actual: pruning_report 기반
        n_keep_act  = layer_n_keep[li]
        n_drop_act  = n_total - n_keep_act
        dp_act      = layer_dp[li]
        dropped_act = arr[sorted_idx[:n_drop_act]]
        kept_act    = arr[sorted_idx[n_drop_act:]]
        thresh_act  = arr[sorted_idx[n_drop_act - 1]] if n_drop_act > 0 else 0.0

        # log bins
        log_arr = np.log10(np.clip(arr, 1e-6, None))
        bins    = np.linspace(log_arr.min(), log_arr.max(), 55)

        # 제목 색 (drop 강도)
        tc_uni = "black"
        tc_act = "#B71C1C" if dp_act >= 90 else ("#E65100" if dp_act >= 60 else "#1B5E20")

        for col, (dropped, kept, thresh, dp_val, tc, label) in enumerate([
            (dropped_uni, kept_uni, thresh_uni, drop_pct, tc_uni,
             f"Uniform {drop_pct}%"),
            (dropped_act, kept_act, thresh_act, dp_act, tc_act,
             f"Actual {dp_act:.0f}%"),
        ]):
            ax = axes[idx][col]

            ax.hist(np.log10(np.clip(dropped, 1e-6, None)),
                    bins=bins, color="#1E88E5", alpha=0.82, label=f"dropped ({len(dropped):,})")
            ax.hist(np.log10(np.clip(kept, 1e-6, None)),
                    bins=bins, color="#FB8C00", alpha=0.82, label=f"kept ({len(kept):,})")

            if len(dropped) > 0:
                ax.axvline(np.log10(max(thresh, 1e-6)),
                           color="red", linewidth=2.0, linestyle="--")

            ax.set_title(
                f"L{li}  [{label}]  cut@{thresh:.4f}",
                fontsize=8.5, fontweight="bold", color=tc, pad=2
            )
            ax.set_xlabel("log₁₀(MAV)", fontsize=7.5)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=6.5, loc="upper right")
            ax.grid(linestyle="--", alpha=0.25)

            # near-zero 비율 (dropped 중)
            if len(dropped) > 0:
                pct_nz = (dropped < 0.01).mean() * 100
                ax.text(0.03, 0.96, f"<0.01: {pct_nz:.0f}%",
                        transform=ax.transAxes, fontsize=7,
                        va="top", color="navy",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8))

    # 컬럼 헤더
    axes[0][0].set_title(
        f"LEFT — Uniform drop {drop_pct}% per layer\n" + axes[0][0].get_title(),
        fontsize=9, fontweight="bold", color="black")
    axes[0][1].set_title(
        f"RIGHT — Actual gaussian_3q (per-layer budget)\n" + axes[0][1].get_title(),
        fontsize=9, fontweight="bold", color="#B71C1C" if layer_dp[0] >= 90 else "#1B5E20")

    handles = [
        mpatches.Patch(color="#1E88E5", alpha=0.85, label="Dropped (low MAV)"),
        mpatches.Patch(color="#FB8C00", alpha=0.85, label="Kept (high MAV)"),
        plt.Line2D([0], [0], color="red", lw=2, linestyle="--", label="Cut threshold"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               fontsize=9, bbox_to_anchor=(0.5, -0.012))

    fig.tight_layout(h_pad=1.5, w_pad=2.0)
    path = os.path.join(out_dir, f"05_uniform_vs_actual_drop{drop_pct}_{dataset}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Plot 2: L0이 random-cuttable한 이유 심층 분석 ────────────────────────────

def plot_why_l0_is_random(mav, out_dir, dataset):
    """
    L0과 L15를 나란히 놓고:
    1. 실제 분포 (뉴런 간 차이가 얼마나 작은가)
    2. Random cut vs MAV-based cut 비교
       → L0: 둘 다 비슷 / L15: 큰 차이
    3. 잘린 뉴런 MAV 분포 비교
    """
    arr0  = mav[0]
    arr15 = mav[max(mav.keys())]

    fig = plt.figure(figsize=(16, 12))
    gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.4)

    # ─ Row 0: 전체 분포 비교 ─────────────────────────────────────────────────
    for col, (li, arr, title) in enumerate([
        (0,  arr0,  "L0  (early layer)"),
        (15, arr15, "L15 (last layer)"),
    ]):
        ax = fig.add_subplot(gs[0, col*2 : col*2+2])

        log_arr = np.log10(np.clip(arr, 1e-6, None))
        ax.hist(log_arr, bins=80, color=("#4FC3F7" if li == 0 else "#FF8A65"),
                alpha=0.85, edgecolor="none")

        # 통계 수직선
        for q, c, lbl in [(10, "#1565C0", "p10"),
                          (50, "#2E7D32", "p50"),
                          (90, "#B71C1C", "p90")]:
            v = np.percentile(arr, q)
            ax.axvline(np.log10(max(v, 1e-6)), color=c, linewidth=2,
                       linestyle="--", label=f"{lbl}={v:.4f}")

        p10  = np.percentile(arr, 10)
        p90  = np.percentile(arr, 90)
        ratio = p90 / (p10 + 1e-8)
        pct_nz = (arr < 0.01).mean() * 100

        ax.set_title(f"{title}\np90/p10 = {ratio:.1f}x  |  near-zero: {pct_nz:.0f}%",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("log₁₀(MAV)", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.legend(fontsize=8.5)
        ax.grid(linestyle="--", alpha=0.3)

        # 해석 텍스트
        if li == 0:
            ax.text(0.5, 0.55,
                    "p90/p10 = 1.7×\n→ 상위~하위 뉴런\n  MAV 차이 극히 작음\n→ 어떻게 잘라도\n  결과 비슷",
                    transform=ax.transAxes, fontsize=9.5,
                    ha="center", va="center", color="#1565C0",
                    bbox=dict(boxstyle="round,pad=0.4", fc="#E3F2FD", alpha=0.9))
        else:
            ax.text(0.5, 0.55,
                    "p90/p10 = 4.8×\n→ 상위~하위 뉴런\n  MAV 차이 5배\n→ 어떻게 자르느냐가\n  결과에 중요",
                    transform=ax.transAxes, fontsize=9.5,
                    ha="center", va="center", color="#B71C1C",
                    bbox=dict(boxstyle="round,pad=0.4", fc="#FBE9E7", alpha=0.9))

    # ─ Row 1: MAV-based cut vs Random cut 비교 ───────────────────────────────
    np.random.seed(42)
    drop_pct = 70

    for col, (li, arr, color) in enumerate([
        (0,  arr0,  "#4FC3F7"),
        (15, arr15, "#FF8A65"),
    ]):
        n_total = len(arr)
        n_drop  = int(n_total * drop_pct / 100)
        sorted_idx = np.argsort(arr)

        # MAV-based: 하위 n_drop 제거
        dropped_mav  = arr[sorted_idx[:n_drop]]
        kept_mav     = arr[sorted_idx[n_drop:]]

        # Random: 랜덤으로 n_drop 제거
        rand_idx     = np.random.choice(n_total, n_drop, replace=False)
        mask         = np.ones(n_total, dtype=bool)
        mask[rand_idx] = False
        dropped_rand = arr[rand_idx]
        kept_rand    = arr[mask]

        log_arr = np.log10(np.clip(arr, 1e-6, None))
        bins    = np.linspace(log_arr.min(), log_arr.max(), 55)

        # MAV-based
        ax1 = fig.add_subplot(gs[1, col*2])
        ax1.hist(np.log10(np.clip(dropped_mav, 1e-6, None)),
                 bins=bins, color="#1E88E5", alpha=0.8, label=f"dropped ({n_drop:,})")
        ax1.hist(np.log10(np.clip(kept_mav, 1e-6, None)),
                 bins=bins, color="#FB8C00", alpha=0.8, label=f"kept ({n_total-n_drop:,})")
        ax1.axvline(np.log10(max(arr[sorted_idx[n_drop-1]], 1e-6)),
                    color="red", linewidth=2, linestyle="--")
        ax1.set_title(f"L{li} — MAV-based cut {drop_pct}%", fontsize=10, fontweight="bold")
        ax1.set_xlabel("log₁₀(MAV)"); ax1.legend(fontsize=8); ax1.grid(linestyle="--", alpha=0.3)

        # Random cut
        ax2 = fig.add_subplot(gs[1, col*2+1])
        ax2.hist(np.log10(np.clip(dropped_rand, 1e-6, None)),
                 bins=bins, color="#78909C", alpha=0.8, label=f"dropped ({n_drop:,})")
        ax2.hist(np.log10(np.clip(kept_rand, 1e-6, None)),
                 bins=bins, color="#A5D6A7", alpha=0.8, label=f"kept ({n_total-n_drop:,})")
        ax2.set_title(f"L{li} — Random cut {drop_pct}%", fontsize=10, fontweight="bold")
        ax2.set_xlabel("log₁₀(MAV)"); ax2.legend(fontsize=8); ax2.grid(linestyle="--", alpha=0.3)

    # ─ Row 2: 잘린 뉴런의 MAV 합계 비교 (얼마나 "정보"를 잃나) ───────────────
    for col, (li, arr) in enumerate([(0, arr0), (15, arr15)]):
        n_total = len(arr)
        n_drop  = int(n_total * drop_pct / 100)
        sorted_idx = np.argsort(arr)

        total_sum = arr.sum()

        # MAV-based: 하위를 제거 → dropped sum이 최소
        dropped_mav_sum = arr[sorted_idx[:n_drop]].sum()
        kept_mav_sum    = arr[sorted_idx[n_drop:]].sum()

        # Random: 평균적으로 proportional
        dropped_rand_sum_mean = total_sum * drop_pct / 100
        kept_rand_sum_mean    = total_sum * (1 - drop_pct / 100)

        ax = fig.add_subplot(gs[2, col*2 : col*2+2])

        categories = ["MAV-based\n(dropped)", "MAV-based\n(kept)",
                      "Random\n(dropped, avg)", "Random\n(kept, avg)"]
        values     = [dropped_mav_sum, kept_mav_sum,
                      dropped_rand_sum_mean, kept_rand_sum_mean]
        colors_bar = ["#1E88E5", "#FB8C00", "#78909C", "#A5D6A7"]

        bars = ax.bar(categories, values, color=colors_bar, alpha=0.85, edgecolor="white")
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + total_sum*0.005,
                    f"{v/total_sum*100:.1f}%", ha="center", va="bottom",
                    fontsize=10, fontweight="bold")

        ax.set_ylabel("Sum of MAV (= total activation lost)", fontsize=9)
        ax.set_title(
            f"L{li} — Total activation lost by cutting method\n"
            f"(MAV-based minimizes lost activation; Random loses proportionally more)",
            fontsize=10, fontweight="bold"
        )
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        # 핵심 해석
        diff_pct = (dropped_rand_sum_mean - dropped_mav_sum) / total_sum * 100
        color_note = "#1565C0" if li == 0 else "#B71C1C"
        note = (f"Random vs MAV-based:\n추가로 잃는 activation = {diff_pct:.1f}%\n"
                f"{'→ 차이 거의 없음 (L0은 다 비슷)' if li == 0 else '→ 차이 큼 (L15는 선택이 중요)'}")
        ax.text(0.98, 0.95, note, transform=ax.transAxes,
                fontsize=9.5, ha="right", va="top", color=color_note,
                bbox=dict(boxstyle="round,pad=0.4",
                          fc="#E3F2FD" if li == 0 else "#FBE9E7", alpha=0.9))

    fig.suptitle(
        f"Why L0 can be cut almost randomly — {dataset.upper()}\n"
        f"Row 1: Distribution shape (p90/p10 ratio)\n"
        f"Row 2: MAV-based vs Random cut — what gets dropped\n"
        f"Row 3: Total activation lost — how much 'information' is destroyed",
        fontsize=12, fontweight="bold", y=1.005
    )

    path = os.path.join(out_dir, f"06_why_l0_random_cuttable_{dataset}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="medmcqa",
                   choices=["medmcqa", "piqa", "lex_glue"])
    p.add_argument("--method",  default="gaussian_3q")
    p.add_argument("--drop",    type=int, default=70)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    out_dir = args.out_dir or DEFAULT_OUT
    os.makedirs(out_dir, exist_ok=True)

    mav_path = find_mav_path(args.dataset)
    report   = find_report(args.method, args.dataset, args.drop)
    if mav_path is None or report is None:
        print("Data not found."); return

    mav = load_mav(mav_path)
    print(f"[MAV]    {mav_path}")
    print(f"[Report] {args.method} drop{args.drop}%")
    print(f"[Output] {out_dir}\n")

    saved = []

    p1 = plot_compare_grid(mav, report, args.dataset, args.drop, out_dir)
    saved.append(p1); print(f"[1/2] {p1}")

    p2 = plot_why_l0_is_random(mav, out_dir, args.dataset)
    saved.append(p2); print(f"[2/2] {p2}")

    print(f"\nDone. {len(saved)} plot(s) saved.")


if __name__ == "__main__":
    main()
