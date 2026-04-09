#!/usr/bin/env python3
"""
show_reg_prune_results.py — reg-prune 실험 결과 터미널 출력

Directory structure:
  output/reg_prune/{dataset}/method{M}/lam{l}/sc{scoring}/sm{scan}/p{drop}pct_lr{lr}_{date}/

Usage:
  python viz/show_reg_prune_results.py
  python viz/show_reg_prune_results.py --dataset piqa
  python viz/show_reg_prune_results.py --method A
  python viz/show_reg_prune_results.py --lam 5e-1
  python viz/show_reg_prune_results.py --scoring act
  python viz/show_reg_prune_results.py --scan scan2
  python viz/show_reg_prune_results.py --sort rec
  python viz/show_reg_prune_results.py --epoch_detail
"""

import argparse
import csv
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT / "output" / "reg_prune"

FULL_ACC = {
    "piqa":     0.7845,
    "medmcqa":  None,
    "lex_glue": None,
}

# leaf folder: p{drop}pct_lr{lr}_{date}
LEAF_PAT = re.compile(r"p(?P<drop>\d+)pct_lr(?P<lr>[^_]+)_(?P<date>\d+)$")


def load_eval(run_dir: Path):
    csv_path = run_dir / "reg_prune_metrics" / "eval_metrics.csv"
    if not csv_path.exists():
        return None
    rows = []
    try:
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                rows.append({
                    "epoch":         float(row["epoch"]),
                    "phase":         row.get("phase", ""),
                    "eval_loss":     float(row["eval_loss"]) if row.get("eval_loss") else None,
                    "eval_acc":      float(row["eval_acc"]),
                    "active_ratio":  float(row.get("active_ratio", 1.0)),
                    "total_removed": int(float(row.get("total_removed", 0))),
                    "target_removed":int(float(row.get("target_removed", 0))),
                })
    except Exception:
        return None
    return rows if rows else None


PHASE_SHORT = {"reg_only": "reg", "reg+prune": "prn", "recovery": "rec"}


def collect_runs(args):
    if not OUTPUT_DIR.exists():
        print(f"[ERROR] 디렉토리 없음: {OUTPUT_DIR}")
        sys.exit(1)

    runs = []

    for ds_dir in sorted(OUTPUT_DIR.iterdir()):
        if not ds_dir.is_dir():
            continue
        ds = ds_dir.name
        if args.dataset and ds != args.dataset:
            continue

        for method_dir in sorted(ds_dir.iterdir()):
            if not method_dir.is_dir():
                continue
            mm = re.match(r"method([AB])$", method_dir.name)
            if not mm:
                continue
            method = mm.group(1)
            if args.method and method != args.method:
                continue

            for lam_dir in sorted(method_dir.iterdir()):
                if not lam_dir.is_dir():
                    continue
                lm = re.match(r"lam(.+)$", lam_dir.name)
                if not lm:
                    continue
                lam = lm.group(1)
                if args.lam and lam != args.lam:
                    continue

                for sc_dir in sorted(lam_dir.iterdir()):
                    if not sc_dir.is_dir():
                        continue
                    sm = re.match(r"sc(.+)$", sc_dir.name)
                    if not sm:
                        continue
                    scoring = sm.group(1)
                    if args.scoring and scoring != args.scoring:
                        continue

                    for scan_dir in sorted(sc_dir.iterdir()):
                        if not scan_dir.is_dir():
                            continue
                        snm = re.match(r"sm(.+)$", scan_dir.name)
                        if not snm:
                            continue
                        scan = snm.group(1)
                        if args.scan and scan != args.scan:
                            continue

                        for run_dir in sorted(scan_dir.iterdir()):
                            if not run_dir.is_dir():
                                continue
                            lp = LEAF_PAT.match(run_dir.name)
                            if not lp:
                                continue
                            drop = int(lp.group("drop"))
                            lr   = lp.group("lr")
                            date = lp.group("date")
                            if args.lr and lr != args.lr:
                                continue
                            if args.drop and drop != int(args.drop):
                                continue

                            rows = load_eval(run_dir)
                            if not rows:
                                continue

                            best_row = max(rows, key=lambda r: r["eval_acc"])
                            last_row = rows[-1]

                            rec_rows = [r for r in rows if r["phase"] == "recovery"]
                            prn_rows = [r for r in rows if r["phase"] == "reg+prune"]

                            runs.append({
                                "dataset": ds,
                                "method":  method,
                                "lam":     lam,
                                "scoring": scoring,
                                "scan":    scan,
                                "drop":    drop,
                                "lr":      lr,
                                "date":    date,
                                "run_dir": run_dir,
                                "rows":    rows,
                                "best_acc":  best_row["eval_acc"],
                                "best_ep":   best_row["epoch"],
                                "last_acc":  last_row["eval_acc"],
                                "n_ep":      len(rows),
                                "active_ratio": last_row["active_ratio"],
                                "rec_best": max((r["eval_acc"] for r in rec_rows), default=None),
                                "rec_last": rec_rows[-1]["eval_acc"] if rec_rows else None,
                                "prn_last": prn_rows[-1]["eval_acc"] if prn_rows else None,
                            })

    sort_fn = {
        "name":     lambda r: (r["dataset"], r["method"], r["lam"], r["scoring"], r["scan"], r["drop"]),
        "acc":      lambda r: -r["best_acc"],
        "last":     lambda r: -r["last_acc"],
        "rec":      lambda r: -(r["rec_best"] or 0),
        "rec_last": lambda r: -(r["rec_last"] or 0),
        "drop":     lambda r: r["drop"],
    }.get(args.sort, lambda r: (r["dataset"], r["method"], r["lam"], r["scoring"], r["scan"], r["drop"]))
    runs.sort(key=sort_fn)
    return runs


def print_results(runs, args):
    datasets = sorted({r["dataset"] for r in runs})

    for ds in datasets:
        ds_runs = [r for r in runs if r["dataset"] == ds]
        full_acc = FULL_ACC.get(ds)
        full_str = f"{full_acc*100:.2f}%" if full_acc is not None else "N/A"

        W = 130
        print()
        print("=" * W)
        print(f"  Dataset: {ds.upper()}    Full FT baseline: {full_str}    ({len(ds_runs)} runs)")
        print("=" * W)
        print(f"  {'M':<2} {'lam':<7} {'scoring':<20} {'scan':<7} {'drop':>5} {'lr':<6} {'ep':<3}  "
              f"{'prn_last':>8}  {'Δ':>6}  "
              f"{'rec_best':>8}  {'Δ':>6}  "
              f"{'rec_last':>8}  {'Δ':>6}  "
              f"{'active%':>7}  date")
        print("  " + "-" * (W - 2))

        for r in ds_runs:
            def delta_str(acc):
                if full_acc is None or acc is None:
                    return "  -   "
                return f"{acc - full_acc:+.3f}"

            def acc_str(acc):
                if acc is None:
                    return "   -    "
                return f"{acc*100:>7.2f}%"

            print(f"  {r['method']:<2} {r['lam']:<7} {r['scoring']:<20} {r['scan']:<7} "
                  f"{r['drop']:>4}% {r['lr']:<6} {r['n_ep']:<3}  "
                  f"{acc_str(r['prn_last'])}  {delta_str(r['prn_last']):>6}  "
                  f"{acc_str(r['rec_best'])}  {delta_str(r['rec_best']):>6}  "
                  f"{acc_str(r['rec_last'])}  {delta_str(r['rec_last']):>6}  "
                  f"{r['active_ratio']*100:>6.1f}%  "
                  f"{r['date']}")

            if args.epoch_detail:
                print()
                for row in r["rows"]:
                    ph  = PHASE_SHORT.get(row["phase"], row["phase"][:3])
                    acc = row["eval_acc"]
                    lss = row["eval_loss"]
                    ar  = row["active_ratio"]
                    rem = row["total_removed"]
                    tgt = row["target_removed"]
                    lss_s = f"{lss:.4f}" if lss is not None else "  -   "
                    print(f"      ep{row['epoch']:>4.1f} [{ph}]  "
                          f"acc={acc*100:>6.2f}% ({delta_str(acc)})  "
                          f"loss={lss_s}  "
                          f"active={ar*100:>5.1f}%  "
                          f"pruned={rem}/{tgt}")
                print()

    print()
    print(f"  총 {len(runs)}개 실험")
    print(f"  prn_last = pruning 마지막 epoch acc")
    print(f"  rec_best = recovery 구간 최고 acc")
    print(f"  rec_last = recovery 마지막 epoch acc")
    if any(FULL_ACC.get(ds) for ds in datasets):
        print(f"  Δ = acc − full_ft_acc")
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",      default=None)
    p.add_argument("--method",       default=None, choices=["A", "B"])
    p.add_argument("--lam",          default=None)
    p.add_argument("--lr",           default=None)
    p.add_argument("--scoring",      default=None)
    p.add_argument("--scan",         default=None)
    p.add_argument("--drop",         default=None, type=int, help="drop% 필터 (예: 10)")
    p.add_argument("--epoch_detail", action="store_true")
    p.add_argument("--sort",         default="name",
                   choices=["name", "acc", "last", "rec", "rec_last", "drop"])
    args = p.parse_args()

    runs = collect_runs(args)
    if not runs:
        print("완료된 실험 없음.")
        return
    print_results(runs, args)


if __name__ == "__main__":
    main()
