"""
Phase 1: MLP 활성화 분석
────────────────────────────────────────────────────────────────────────────────
"어떤 MLP 중간 차원 / Attention Head 가 도메인 데이터에서 쓸모없는가?"

분석 대상 (MLP 위주 — TrimLLM 결과 MLP가 더 domain-agnostic):
  • MLP intermediate 차원별 평균절대값 (MAV)  → gate*up 출력의 per-dim 활성도
  • Attention Head별 출력 Norm               → o_proj 입력의 per-head 크기

출력 파일:
  {output_dir}/
    mlp_dim_stats.csv        layer × dim 별 MAV
    mlp_layer_summary.csv    레이어별 요약 (near-zero 비율)
    mlp_dim_mav.json         전체 MAV (Phase 5에서 pruning 기준으로 재사용 가능)
    attn_head_stats.csv      layer × head 별 norm
    attn_layer_summary.csv   레이어별 head norm 요약
    summary.json             전체 요약 + 인사이트

사용법:
  python elastic/phase1_analyze.py \\
    --model_path models/Llama-3.2-1B \\       # 또는 checkpoint 경로
    --dataset medmcqa \\
    --output_dir elastic_results/phase1_base \\
    --n_samples 500
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

# train/ 경로를 sys.path에 추가 (상대경로 import용)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "train"))
from train_mc import FORMAT_FN, DATASET_FIELDS, load_mc_dataset, preprocess, collate_fn


# ── args ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Phase 1: MLP/Attention 활성화 분석")
    p.add_argument("--model_path", required=True,
                   help="분석할 모델 경로 (base 또는 checkpoint)")
    p.add_argument("--dataset", default="medmcqa",
                   choices=["piqa", "sciq", "lex_glue", "medmcqa"])
    p.add_argument("--output_dir", required=True)
    p.add_argument("--n_samples", type=int, default=500,
                   help="분석에 사용할 validation 샘플 수")
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--device", default=None)
    return p.parse_args()


# ── hook 등록 ─────────────────────────────────────────────────────────────────

def register_hooks(model):
    """
    MLP intermediate 활성화 + Attention head 출력 Norm 측정용 hook 등록.

    MLP hook  : mlp.down_proj 의 forward_pre_hook
                → args[0] = act_fn(gate_proj(x)) * up_proj(x)  [B, T, intermediate]
                → per-dimension MAV (Mean Absolute Value) 누적

    Attn hook : self_attn.o_proj 의 forward_pre_hook
                → args[0] = concat(head_0, ..., head_{H-1})    [B, T, H*head_dim]
                → reshape → per-head L2 norm 누적
    """
    cfg = model.config
    num_layers = cfg.num_hidden_layers
    num_heads  = cfg.num_attention_heads   # query heads (32)
    head_dim   = cfg.hidden_size // num_heads

    mlp_stats  = {i: {"mav_sum": None, "sq_sum": None, "count": 0}
                  for i in range(num_layers)}
    attn_stats = {i: {"norm_sum": None, "count": 0}
                  for i in range(num_layers)}
    hooks = []

    for i, layer in enumerate(model.model.layers):

        # ── MLP hook ──────────────────────────────────────────────────────────
        def _make_mlp_hook(layer_idx):
            def hook(module, args):
                x = args[0].detach().float()          # [B, T, intermediate]
                # per-dim MAV across batch & seq
                dim_mav = x.abs().mean(dim=(0, 1)).cpu()      # [intermediate]
                dim_sq  = x.pow(2).mean(dim=(0, 1)).cpu()     # [intermediate]
                s = mlp_stats[layer_idx]
                if s["mav_sum"] is None:
                    s["mav_sum"] = dim_mav
                    s["sq_sum"]  = dim_sq
                else:
                    s["mav_sum"] += dim_mav
                    s["sq_sum"]  += dim_sq
                s["count"] += 1
            return hook

        h = layer.mlp.down_proj.register_forward_pre_hook(_make_mlp_hook(i))
        hooks.append(h)

        # ── Attention hook ────────────────────────────────────────────────────
        def _make_attn_hook(layer_idx, n_heads, h_dim):
            def hook(module, args):
                x = args[0].detach().float()          # [B, T, n_heads*h_dim]
                B, T, D = x.shape
                if D != n_heads * h_dim:
                    return  # 예상치 못한 shape → skip
                x_heads = x.view(B, T, n_heads, h_dim)
                # per-head L2 norm, averaged over batch & seq
                head_norms = x_heads.norm(dim=-1).mean(dim=(0, 1)).cpu()  # [n_heads]
                s = attn_stats[layer_idx]
                if s["norm_sum"] is None:
                    s["norm_sum"] = head_norms
                else:
                    s["norm_sum"] += head_norms
                s["count"] += 1
            return hook

        h = layer.self_attn.o_proj.register_forward_pre_hook(
            _make_attn_hook(i, num_heads, head_dim)
        )
        hooks.append(h)

    return mlp_stats, attn_stats, hooks, num_heads, head_dim


# ── 추론 루프 ─────────────────────────────────────────────────────────────────

def run_forward(model, dataloader, device, n_samples):
    model.eval()
    processed = 0
    with torch.no_grad():
        for batch in dataloader:
            if processed >= n_samples:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            model(**batch)
            processed += batch["input_ids"].shape[0]
            if processed % 100 == 0:
                print(f"  {processed}/{n_samples} samples...", flush=True)
    return processed


# ── 저장 함수 ─────────────────────────────────────────────────────────────────

def save_mlp_stats(mlp_stats, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # ── per-dim CSV ───────────────────────────────────────────────────────────
    dim_csv = os.path.join(output_dir, "mlp_dim_stats.csv")
    with open(dim_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer_idx", "dim_idx", "mav", "rms", "norm_mav"])
        for li, s in mlp_stats.items():
            if s["mav_sum"] is None:
                continue
            mav = (s["mav_sum"] / s["count"]).numpy()
            rms = np.sqrt((s["sq_sum"] / s["count"]).numpy())
            norm_mav = mav / (mav.max() + 1e-8)
            for di in range(len(mav)):
                w.writerow([li, di,
                             f"{mav[di]:.6f}", f"{rms[di]:.6f}",
                             f"{norm_mav[di]:.6f}"])

    # ── 레이어 요약 CSV ───────────────────────────────────────────────────────
    layer_csv = os.path.join(output_dir, "mlp_layer_summary.csv")
    with open(layer_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer_idx", "mav_mean", "mav_std", "mav_min", "mav_max",
                    "pct_below_1pct", "pct_below_5pct", "pct_below_10pct", "n_dims"])
        for li, s in mlp_stats.items():
            if s["mav_sum"] is None:
                continue
            mav = (s["mav_sum"] / s["count"]).numpy()
            mx = mav.max()
            p1  = float((mav < 0.01 * mx).mean() * 100)
            p5  = float((mav < 0.05 * mx).mean() * 100)
            p10 = float((mav < 0.10 * mx).mean() * 100)
            w.writerow([li, f"{mav.mean():.6f}", f"{mav.std():.6f}",
                        f"{mav.min():.6f}", f"{mx:.6f}",
                        f"{p1:.2f}", f"{p5:.2f}", f"{p10:.2f}", len(mav)])

    # ── JSON (Phase 5 / Phase 2 참조용) ──────────────────────────────────────
    json_data = {}
    for li, s in mlp_stats.items():
        if s["mav_sum"] is None:
            continue
        mav = (s["mav_sum"] / s["count"]).numpy()
        mx = mav.max()
        json_data[str(li)] = {
            "mav": mav.tolist(),
            "mav_mean": float(mav.mean()),
            "mav_std":  float(mav.std()),
            "mav_max":  float(mx),
            "pct_below_5pct":  float((mav < 0.05 * mx).mean() * 100),
            "pct_below_10pct": float((mav < 0.10 * mx).mean() * 100),
        }
    with open(os.path.join(output_dir, "mlp_dim_mav.json"), "w") as f:
        json.dump(json_data, f, indent=2)

    return json_data


def save_attn_stats(attn_stats, num_heads, output_dir):
    # ── per-head CSV ──────────────────────────────────────────────────────────
    head_csv = os.path.join(output_dir, "attn_head_stats.csv")
    with open(head_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer_idx", "head_idx", "norm_mean", "norm_normalized"])
        for li, s in attn_stats.items():
            if s["norm_sum"] is None:
                continue
            norms = (s["norm_sum"] / s["count"]).numpy()
            norm_n = norms / (norms.max() + 1e-8)
            for hi in range(len(norms)):
                w.writerow([li, hi, f"{norms[hi]:.6f}", f"{norm_n[hi]:.6f}"])

    # ── 레이어 요약 CSV ───────────────────────────────────────────────────────
    layer_csv = os.path.join(output_dir, "attn_layer_summary.csv")
    with open(layer_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer_idx", "norm_mean", "norm_std",
                    "norm_min", "norm_max", "pct_low_10pct", "n_heads"])
        for li, s in attn_stats.items():
            if s["norm_sum"] is None:
                continue
            norms = (s["norm_sum"] / s["count"]).numpy()
            mx = norms.max()
            p10 = float((norms < 0.10 * mx).mean() * 100)
            w.writerow([li, f"{norms.mean():.6f}", f"{norms.std():.6f}",
                        f"{norms.min():.6f}", f"{mx:.6f}",
                        f"{p10:.2f}", len(norms)])


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Phase 1] device={device}", flush=True)

    # ── 모델 로드 ─────────────────────────────────────────────────────────────
    print(f"[Phase 1] 모델 로드: {args.model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model = model.to(device)
    model.eval()

    # ── 데이터 준비 ───────────────────────────────────────────────────────────
    print(f"[Phase 1] 데이터 로드: {args.dataset}", flush=True)
    _, eval_raw = load_mc_dataset(args.dataset)
    # 필요한 만큼만 사용
    n_use = min(args.n_samples * 3, len(eval_raw))
    eval_raw = eval_raw.select(range(n_use))

    fmt_fn = FORMAT_FN[args.dataset]
    fields  = DATASET_FIELDS[args.dataset]
    eval_ds = eval_raw.map(
        lambda x: preprocess(x, tokenizer, args.max_length, fmt_fn, fields),
        batched=True, remove_columns=eval_raw.column_names,
    )
    dataloader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        collate_fn=lambda batch: collate_fn(batch, tokenizer),
        shuffle=False,
    )

    # ── hook 등록 & 추론 ──────────────────────────────────────────────────────
    print("[Phase 1] hook 등록 및 forward pass 시작...", flush=True)
    mlp_stats, attn_stats, hooks, num_heads, head_dim = register_hooks(model)
    processed = run_forward(model, dataloader, device, args.n_samples)
    for h in hooks:
        h.remove()
    print(f"[Phase 1] {processed} 샘플 처리 완료.", flush=True)

    # ── 결과 저장 ─────────────────────────────────────────────────────────────
    print("[Phase 1] 결과 저장 중...", flush=True)
    mlp_json = save_mlp_stats(mlp_stats, args.output_dir)
    save_attn_stats(attn_stats, num_heads, args.output_dir)

    cfg = model.config
    summary = {
        "model_path": args.model_path,
        "dataset": args.dataset,
        "n_samples": processed,
        "num_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "mlp_near_zero_5pct_per_layer": {
            k: round(v["pct_below_5pct"], 2) for k, v in mlp_json.items()
        },
        "mlp_near_zero_10pct_per_layer": {
            k: round(v["pct_below_10pct"], 2) for k, v in mlp_json.items()
        },
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ── 터미널 요약 출력 ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  MLP 레이어별 near-zero 차원 비율 (상대 5% 임계)")
    print("  (낮은 MAV 차원 → 도메인에서 쓸모없음 → pruning 후보)")
    print("=" * 60)
    for li in sorted(mlp_json.keys(), key=int):
        pct = mlp_json[li]["pct_below_5pct"]
        bar = "█" * int(pct / 2)
        print(f"  Layer {int(li):2d}  {pct:5.1f}%  {bar}")

    print(f"\n[Phase 1] 완료! 결과 경로: {args.output_dir}")
    print("  다음 단계: run_elastic_phase23.sh 으로 Phase 2 (Soft Masking) 학습 시작")


if __name__ == "__main__":
    main()
