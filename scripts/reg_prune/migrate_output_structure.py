#!/usr/bin/env python3
"""
migrate_output_structure.py — reg_prune 출력 폴더를 계층 구조로 재배치

Final structure:
  output/reg_prune/
    {dataset}/
      method{M}/
        lam{l}/
          sc{scoring}/
            sm{scan}/
              p{drop}pct_lr{lr}_{date}/

Usage:
  python scripts/reg_prune/migrate_output_structure.py            # dry-run
  python scripts/reg_prune/migrate_output_structure.py --execute  # 실제 이동
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent.parent / "output" / "reg_prune"

# 현재 구조: {ds}/method{M}/lr{lr}/lam{l}_sc{scoring}_sm{scan}/p{drop}pct_{date}/
# config 폴더: lam{l}_sc{scoring}_sm{scan}
CONFIG_PAT = re.compile(
    r"lam(?P<lam>[^_]+)"
    r"_sc(?P<scoring>.+?)"
    r"_sm(?P<scan>[^_]+)$"
)

# drop 폴더: p{drop}pct_{date}
DROP_PAT = re.compile(r"p(?P<drop>\d+)pct_(?P<date>\d+)$")


def new_path(ds, method, lr, lam, scoring, scan, drop, date) -> Path:
    return (
        BASE
        / ds
        / f"method{method}"
        / f"lam{lam}"
        / f"sc{scoring}"
        / f"sm{scan}"
        / f"p{drop}pct_lr{lr}_{date}"
    )


def collect_moves():
    moves = []
    skipped = []

    for ds_dir in sorted(BASE.iterdir()):
        if not ds_dir.is_dir():
            continue
        ds = ds_dir.name

        for method_dir in sorted(ds_dir.iterdir()):
            if not method_dir.is_dir():
                continue
            method_m = re.match(r"method([AB])$", method_dir.name)
            if not method_m:
                skipped.append(str(method_dir.relative_to(BASE)))
                continue
            method = method_m.group(1)

            for lr_dir in sorted(method_dir.iterdir()):
                if not lr_dir.is_dir():
                    continue
                lr_m = re.match(r"lr(.+)$", lr_dir.name)
                if not lr_m:
                    skipped.append(str(lr_dir.relative_to(BASE)))
                    continue
                lr = lr_m.group(1)

                for config_dir in sorted(lr_dir.iterdir()):
                    if not config_dir.is_dir():
                        continue
                    cm = CONFIG_PAT.match(config_dir.name)
                    if not cm:
                        skipped.append(str(config_dir.relative_to(BASE)))
                        continue
                    ci = cm.groupdict()

                    for drop_dir in sorted(config_dir.iterdir()):
                        if not drop_dir.is_dir():
                            continue
                        dm = DROP_PAT.match(drop_dir.name)
                        if not dm:
                            skipped.append(str(drop_dir.relative_to(BASE)))
                            continue
                        di = dm.groupdict()

                        dst = new_path(
                            ds=ds,
                            method=method,
                            lr=lr,
                            lam=ci["lam"],
                            scoring=ci["scoring"],
                            scan=ci["scan"],
                            drop=di["drop"],
                            date=di["date"],
                        )
                        moves.append((drop_dir, dst))

    return moves, skipped


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true", help="실제로 이동 (기본: dry-run)")
    args = p.parse_args()

    dry = not args.execute
    if dry:
        print("[DRY-RUN] 실제 이동 없음. --execute 붙이면 실행됩니다.\n")

    moves, skipped = collect_moves()

    print(f"총 {len(moves)}개 이동 예정, {len(skipped)}개 스킵\n")

    if skipped:
        print("스킵 (파싱 불가):")
        for s in skipped:
            print(f"  {s}")
        print()

    conflicts = []
    for src, dst in moves:
        print(f"  {src.relative_to(BASE)}")
        print(f"    → {dst.relative_to(BASE)}")
        if dst.exists():
            conflicts.append(dst)

    if conflicts:
        print(f"\n[WARNING] {len(conflicts)}개 대상 폴더가 이미 존재합니다:")
        for c in conflicts:
            print(f"  {c}")
        if not dry:
            ans = input("\n계속하시겠습니까? [y/N]: ")
            if ans.strip().lower() != "y":
                print("취소됨.")
                sys.exit(0)

    if not dry:
        print("\n이동 중...")
        old_leaves = set()
        for src, dst in moves:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            old_leaves.add(src.parent)
            print(f"  OK  {src.relative_to(BASE)} → {dst.relative_to(BASE)}")

        # 빈 중간 폴더 정리 (4단계 위까지)
        dirs_to_clean = set()
        for d in old_leaves:
            dirs_to_clean.add(d)
            dirs_to_clean.add(d.parent)
            dirs_to_clean.add(d.parent.parent)
            dirs_to_clean.add(d.parent.parent.parent)

        for d in sorted(dirs_to_clean, key=lambda x: -len(x.parts)):
            if d.exists() and d != BASE and not any(d.iterdir()):
                d.rmdir()

        print(f"\n완료: {len(moves)}개 이동됨.")
    else:
        print("\n--execute 붙이면 위 이동을 실행합니다.")


if __name__ == "__main__":
    main()
