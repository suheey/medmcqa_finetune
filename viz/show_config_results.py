#!/usr/bin/env python3
"""
show_config_results.py — 특정 config 폴더의 drop rate별 결과를 epoch 상세로 출력

Usage:
  python viz/show_config_results.py <config_path>

  config_path 예시:
    output/reg_prune/piqa/methodA/lam5e-1/scact/smscan2
    /절대경로/output/reg_prune/piqa/methodB/lam5e-2/sclayer_norm/smnone
"""

import csv
import re
import sys
from pathlib import Path

FULL_ACC = {
    "piqa":     0.7845,
    "medmcqa":  None,
    "lex_glue": None,
}

PHASE_SHORT = {"reg_only": "reg_only ", "reg+prune": "reg+prune", "recovery": "recovery "}

DROP_PAT = re.compile(r"p(\d+)pct_lr([^_]+)_(\d+)$")


def load_csv(path: Path):
    rows = []
    try:
        with open(path) as f:
            for row in csv.DictReader(f):
                rows.append({
                    "epoch":          float(row["epoch"]),
                    "phase":          row.get("phase", ""),
                    "eval_acc":       float(row["eval_acc"]),
                    "eval_loss":      float(row["eval_loss"]) if row.get("eval_loss") else None,
                    "active_ratio":   float(row.get("active_ratio", 1.0)),
                    "total_removed":  int(float(row.get("total_removed", 0))),
                    "target_removed": int(float(row.get("target_removed", 0))),
                })
    except Exception as e:
        print(f"  [ERROR] {e}")
        return []
    return rows


def main():
    if len(sys.argv) < 2:
        print("Usage: python viz/show_config_results.py <config_path>")
        sys.exit(1)

    config_dir = Path(sys.argv[1]).resolve()
    if not config_dir.exists():
        print(f"[ERROR] 경로 없음: {config_dir}")
        sys.exit(1)

    # dataset 추출 (경로에서)
    parts = config_dir.parts
    ds = "piqa"
    for p in parts:
        if p in FULL_ACC:
            ds = p
            break
    full_acc = FULL_ACC.get(ds)

    # drop rate 폴더 수집
    runs = []
    for d in sorted(config_dir.iterdir()):
        if not d.is_dir():
            continue
        m = DROP_PAT.match(d.name)
        if not m:
            continue
        drop, lr, date = int(m.group(1)), m.group(2), m.group(3)
        csv_path = d / "reg_prune_metrics" / "eval_metrics.csv"
        if not csv_path.exists():
            continue
        rows = load_csv(csv_path)
        if not rows:
            continue
        runs.append((drop, lr, date, rows))

    runs.sort(key=lambda x: x[0])  # drop 오름차순

    if not runs:
        print("완료된 실험 없음.")
        sys.exit(0)

    print(f"\n경로: {config_dir}")
    print(f"Full FT baseline: {f'{full_acc*100:.2f}%' if full_acc else 'N/A'}")
    print(f"총 {len(runs)}개 drop rate 완료\n")

    for drop, lr, date, rows in runs:
        rec_rows = [r for r in rows if r["phase"] == "recovery"]
        prn_rows = [r for r in rows if r["phase"] == "reg+prune"]
        rec_best = max((r["eval_acc"] for r in rec_rows), default=None)
        prn_last = prn_rows[-1]["eval_acc"] if prn_rows else None
        active_pct = rows[-1]["active_ratio"] * 100

        def d(acc):
            if full_acc is None or acc is None: return "  -   "
            return f"{acc - full_acc:+.3f}"

        print(f"{'═'*65}")
        print(f"  drop={drop}%  lr={lr}  date={date}  active={active_pct:.1f}%")
        print(f"  prn_last={f'{prn_last*100:.2f}%' if prn_last else '-':>7}({d(prn_last)})  "
              f"rec_best={f'{rec_best*100:.2f}%' if rec_best else '-':>7}({d(rec_best)})")
        print(f"{'─'*65}")
        print(f"  {'ep':>4}  {'phase':<10}  {'acc':>7}  {'Δ':>6}  {'loss':>6}  {'active%':>7}  pruned/target")
        print(f"  {'─'*60}")
        for r in rows:
            ph  = PHASE_SHORT.get(r["phase"], r["phase"])
            acc = r["eval_acc"]
            lss = f"{r['eval_loss']:.3f}" if r["eval_loss"] is not None else "  -  "
            print(f"  {r['epoch']:>4.1f}  {ph}  {acc*100:>6.2f}%  {d(acc):>6}  {lss:>6}  "
                  f"{r['active_ratio']*100:>6.1f}%  {r['total_removed']}/{r['target_removed']}")
        print()


if __name__ == "__main__":
    main()
