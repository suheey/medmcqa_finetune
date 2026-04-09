"""
reconstruct_output.py — 삭제된 output 파일들을 logs에서 재생성

생성 대상:
  output/elastic/uniform/{dataset}/{model}/drop{N}pct_{date}/eval_result.json
  output/elastic/method/{method}/{dataset}/drop{N}pct_{date}/eval_result.json
  output/elastic/method/{method}/{dataset}/drop{N}pct_{date}/recover_ep{E}/eval_final.log

사용법:
  python viz/reconstruct_output.py [--dry-run]
"""

import argparse
import glob
import json
import os
import re

RESULTS_DIR = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/output/elastic"
LOGS_DIR    = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/elastic"
SLURM_DIR   = "/nfsdata/home/suhee.yoon/exp_techqa/medmcqa-finetune-results/logs/slurm"

# 구버전 adaptive_*_prune_recover 디렉토리 → method 이름 매핑
LOG_DIR_TO_METHOD = {
    "adaptive_prune_recover":            "heuristic",
    "adaptive_heuristic_prune_recover":  "heuristic",
    "adaptive_median_prune_recover":     "median",
    "adaptive_top10_prune_recover":      "top10",
    "adaptive_alive_prune_recover":      "alive",
    "adaptive_median_rev_prune_recover": "median_rev",
    "adaptive_top10_rev_prune_recover":  "top10_rev",
    "adaptive_alive_rev_prune_recover":  "alive_rev",
    "adaptive_median_inv_prune_recover": "median_inv",
    "adaptive_top10_inv_prune_recover":  "top10_inv",
    "adaptive_alive_inv_prune_recover":  "alive_inv",
}


def parse_accuracy_from_log(filepath):
    """로그 파일에서 Accuracy 값을 추출. 여러 개면 마지막 값."""
    acc = None
    try:
        for line in open(filepath, errors="replace"):
            if "Accuracy" in line:
                m = re.search(r'([\d.]+)%', line)
                if m:
                    acc = float(m.group(1))
    except Exception as e:
        print(f"  [WARN] 파싱 실패: {filepath}: {e}")
    return acc


def write_eval_result_json(out_path, accuracy, dry_run):
    if os.path.exists(out_path):
        return False  # 이미 존재
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if not dry_run:
        with open(out_path, "w") as f:
            json.dump({"accuracy": accuracy}, f)
    return True


def write_eval_final_log(out_path, accuracy, dry_run):
    if os.path.exists(out_path):
        return False
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if not dry_run:
        with open(out_path, "w") as f:
            f.write(f"Accuracy : {accuracy:.2f}%\n")
    return True


def reconstruct_prune_results(dry_run):
    """prune_drop*pct_*.log → eval_result.json"""
    created = 0

    # 1. uniform (act_prune_recover/{dataset}/{model}/)
    pattern = f"{LOGS_DIR}/act_prune_recover/*/*/*/prune_drop*pct_*.log"
    for f in glob.glob(pattern):
        rel = f.replace(LOGS_DIR + "/act_prune_recover/", "")
        parts = rel.split("/")
        if len(parts) < 3:
            continue
        dataset, model, fname = parts[0], parts[1], parts[2]
        m = re.match(r'prune_drop(\d+)pct_(\d+)\.log', fname)
        if not m:
            continue
        drop, date = m.group(1), m.group(2)

        acc = parse_accuracy_from_log(f)
        if acc is None:
            continue

        out = f"{RESULTS_DIR}/uniform/{dataset}/{model}/drop{drop}pct_{date}/eval_result.json"
        if write_eval_result_json(out, acc, dry_run):
            print(f"  [PRUNE/uniform] {dataset}/{model}/drop{drop}%/{date} → {acc:.2f}%")
            created += 1

    # 2. adaptive_*_prune_recover/{dataset}/  (구버전, 모델=1b)
    for log_dirname, method in LOG_DIR_TO_METHOD.items():
        pattern = f"{LOGS_DIR}/{log_dirname}/*/prune_drop*pct_*.log"
        for f in glob.glob(pattern):
            rel = f.replace(LOGS_DIR + f"/{log_dirname}/", "")
            parts = rel.split("/")
            if len(parts) < 2:
                continue
            dataset, fname = parts[0], parts[1]
            m = re.match(r'prune_drop(\d+)pct_(\d+)\.log', fname)
            if not m:
                continue
            drop, date = m.group(1), m.group(2)

            acc = parse_accuracy_from_log(f)
            if acc is None:
                continue

            out = f"{RESULTS_DIR}/method/{method}/{dataset}/drop{drop}pct_{date}/eval_result.json"
            if write_eval_result_json(out, acc, dry_run):
                print(f"  [PRUNE/adaptive] {method}/{dataset}/drop{drop}%/{date} → {acc:.2f}%")
                created += 1

    # 3. method/{method}/{dataset}/  (신버전 position-based)
    pattern = f"{LOGS_DIR}/method/*/*/prune_drop*pct_*.log"
    for f in glob.glob(pattern):
        rel = f.replace(LOGS_DIR + "/method/", "")
        parts = rel.split("/")
        if len(parts) < 3:
            continue
        method, dataset, fname = parts[0], parts[1], parts[2]
        m = re.match(r'prune_drop(\d+)pct_(\d+)\.log', fname)
        if not m:
            continue
        drop, date = m.group(1), m.group(2)

        acc = parse_accuracy_from_log(f)
        if acc is None:
            continue

        out = f"{RESULTS_DIR}/method/{method}/{dataset}/drop{drop}pct_{date}/eval_result.json"
        if write_eval_result_json(out, acc, dry_run):
            print(f"  [PRUNE/method] {method}/{dataset}/drop{drop}%/{date} → {acc:.2f}%")
            created += 1

    return created


def parse_slurm_recovery(slurm_log):
    """슬럼 로그에서 recovery 결과를 파싱.
    반환: [(model_path, accuracy), ...]
    """
    results = []
    model_path = None
    try:
        for line in open(slurm_log, errors="replace"):
            line_s = line.strip()
            # "Model        : /path/to/model" 또는 "Model   : ..."
            m = re.match(r'Model\s*:\s*(/\S+)', line_s)
            if m:
                model_path = m.group(1)
                continue
            # "Accuracy     : XX.XX%"
            if model_path and re.match(r'Accuracy\s*:\s*[\d.]+%', line_s):
                m2 = re.search(r'([\d.]+)%', line_s)
                if m2:
                    acc = float(m2.group(1))
                    results.append((model_path, acc))
                    model_path = None
    except Exception as e:
        print(f"  [WARN] 슬럼 파싱 실패: {slurm_log}: {e}")
    return results


def model_path_to_output_path(model_path, recover_ep):
    """모델 경로에서 eval_final.log 출력 경로를 결정.

    Old format: .../output/elastic/adaptive_median_prune_recover/piqa/drop20pct_ep3_0331
    New format: .../output/elastic/method/sigmoid_mono/piqa/drop5pct_0401/recover_ep3
    """
    # New format: method/{method}/{dataset}/drop{N}pct_{date}/recover_ep{E}
    m = re.search(r'/output/elastic/method/([^/]+)/([^/]+)/(drop\d+pct_\d+)/recover_ep(\d+)$', model_path)
    if m:
        method, dataset, drop_dir, ep = m.group(1), m.group(2), m.group(3), m.group(4)
        return f"{RESULTS_DIR}/method/{method}/{dataset}/{drop_dir}/recover_ep{ep}/eval_final.log"

    # Old format: adaptive_{method_str}_prune_recover/{dataset}/drop{N}pct_ep{E}_{date}
    m = re.search(r'/output/elastic/(adaptive[^/]+_prune_recover)/([^/]+)/drop(\d+)pct_ep(\d+)_(\d+)$', model_path)
    if m:
        log_dir, dataset, drop, ep, date = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        method = LOG_DIR_TO_METHOD.get(log_dir)
        if method is None:
            return None
        return f"{RESULTS_DIR}/method/{method}/{dataset}/drop{drop}pct_{date}/recover_ep{ep}/eval_final.log"

    return None


def reconstruct_recover_results(dry_run):
    """슬럼 로그 → eval_final.log"""
    created = 0
    slurm_logs = glob.glob(f"{SLURM_DIR}/*.log")

    for slurm_log in sorted(slurm_logs):
        entries = parse_slurm_recovery(slurm_log)
        for model_path, acc in entries:
            out = model_path_to_output_path(model_path, None)
            if out is None:
                continue
            if write_eval_final_log(out, acc, dry_run):
                rel = out.replace(RESULTS_DIR + "/", "")
                print(f"  [RECOVER] {rel} → {acc:.2f}%")
                created += 1

    return created


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="실제 파일 생성 없이 출력만")
    args = parser.parse_args()

    if args.dry_run:
        print("[DRY RUN] 실제 파일을 생성하지 않습니다.\n")

    print("=== Prune 결과 복원 (eval_result.json) ===")
    n_prune = reconstruct_prune_results(args.dry_run)
    print(f"→ {n_prune}개 생성\n")

    print("=== Recovery 결과 복원 (eval_final.log) ===")
    n_recover = reconstruct_recover_results(args.dry_run)
    print(f"→ {n_recover}개 생성\n")

    print(f"완료: prune {n_prune} + recover {n_recover} = {n_prune + n_recover}개")


if __name__ == "__main__":
    main()
