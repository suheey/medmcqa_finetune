#!/usr/bin/env python3
"""
backfill_eval_acc.py — 기존 체크포인트에 eval_mc.py 돌려서 eval_metrics.csv의 eval_acc를 채움

Usage:
  python backfill_eval_acc.py \
    --output_dir ../output/layerdrop_trimllm/1b/piqa/output_trimllm_piqa_1b_zerofreeze_drop3_rec20_0324 \
    --dataset piqa

  # 여러 output_dir 한꺼번에
  python backfill_eval_acc.py \
    --output_dir dir1 dir2 dir3 \
    --dataset piqa
"""

import argparse
import csv
import os
import re
import subprocess
import sys


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_SCRIPT = os.path.join(SCRIPT_DIR, "eval_mc.py")


def find_checkpoints(output_dir):
    """checkpoint-NNNN 디렉토리를 step 순서로 반환 (early 체크포인트 제외)."""
    ckpts = []
    for name in os.listdir(output_dir):
        m = re.match(r'^checkpoint-(\d+)$', name)
        if m:
            step = int(m.group(1))
            ckpts.append((step, os.path.join(output_dir, name)))
    return sorted(ckpts)


def run_eval(checkpoint_path, dataset, tokenizer=None, max_length=512):
    """eval_mc.py 실행 후 accuracy(float) 반환. 실패 시 None."""
    cmd = [
        sys.executable, EVAL_SCRIPT,
        "--dataset", dataset,
        "--model", checkpoint_path,
        "--max_length", str(max_length),
    ]
    if tokenizer:
        cmd += ["--tokenizer", tokenizer]

    print(f"    $ {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stdout + result.stderr

    m = re.search(r'Accuracy\s*:\s*([\d.]+)%', output)
    if m:
        return float(m.group(1))

    # 에러 출력
    last = output[-600:].strip()
    print(f"    [WARN] Accuracy not found. Last output:\n{last}\n")
    return None


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def find_closest_row(rows, target_step, tolerance):
    """target_step에 가장 가까운 row 반환. tolerance 초과 시 None."""
    best = min(rows, key=lambda r: abs(int(r["step"]) - target_step))
    if abs(int(best["step"]) - target_step) <= tolerance:
        return best
    return None


def process_output_dir(output_dir, dataset, tokenizer, max_length, tolerance, dry_run):
    csv_path = os.path.join(output_dir, "trimllm_metrics", "eval_metrics.csv")
    if not os.path.exists(csv_path):
        print(f"  [skip] eval_metrics.csv 없음: {csv_path}")
        return

    checkpoints = find_checkpoints(output_dir)
    if not checkpoints:
        print(f"  [skip] 체크포인트 없음: {output_dir}")
        return

    rows = load_csv(csv_path)
    print(f"  체크포인트: {[s for s, _ in checkpoints]}")

    updated = 0
    for ckpt_step, ckpt_path in checkpoints:
        row = find_closest_row(rows, ckpt_step, tolerance)
        if row is None:
            print(f"  [skip] checkpoint-{ckpt_step}: tolerance {tolerance} 초과 → 매칭 없음")
            continue

        row_step = int(row["step"])
        if row.get("eval_acc", "").strip():
            print(f"  [skip] checkpoint-{ckpt_step} → epoch {row['epoch']} "
                  f"이미 eval_acc={row['eval_acc']}")
            continue

        print(f"  checkpoint-{ckpt_step} → epoch {row['epoch']} "
              f"(csv step={row_step}, diff={abs(row_step - ckpt_step)})")

        if dry_run:
            print(f"    [dry-run] skip eval")
            continue

        acc = run_eval(ckpt_path, dataset, tokenizer, max_length)
        if acc is not None:
            row["eval_acc"] = f"{acc:.4f}"
            print(f"    → accuracy: {acc:.2f}%")
            updated += 1
            # 중간 저장 (실패해도 이전 결과 보존)
            save_csv(csv_path, rows)
        else:
            print(f"    → FAILED")

    print(f"  완료: {updated}개 행 업데이트 → {csv_path}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", required=True, nargs="+",
                    help="output_dir 경로 (여러 개 가능)")
    ap.add_argument("--dataset", required=True,
                    choices=["piqa", "sciq", "lex_glue", "medmcqa"])
    ap.add_argument("--tokenizer", default=None,
                    help="base 모델 tokenizer 경로 (미지정 시 checkpoint config에서 자동 탐색)")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--step_tolerance", type=int, default=200,
                    help="checkpoint step과 csv step의 허용 오차 (default: 200)")
    ap.add_argument("--dry_run", action="store_true",
                    help="실제 eval 없이 어떤 체크포인트가 처리될지만 확인")
    args = ap.parse_args()

    for out_dir in args.output_dir:
        print(f"\n{'='*60}")
        print(f"output_dir: {out_dir}")
        process_output_dir(
            out_dir, args.dataset, args.tokenizer,
            args.max_length, args.step_tolerance, args.dry_run,
        )


if __name__ == "__main__":
    main()
