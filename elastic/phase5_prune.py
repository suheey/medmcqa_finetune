"""
Phase 5: Physical Pruning — mask 기반 모델 물리적 압축
────────────────────────────────────────────────────────────────────────────────
mask_final.json 에서 keep_indices 를 읽어:
  gate_proj, up_proj  : [intermediate, hidden] → [n_keep, hidden]  (행 선택)
  down_proj           : [hidden, intermediate] → [hidden, n_keep]  (열 선택)

결과: standard HuggingFace 모델로 저장 (AutoModelForCausalLM.from_pretrained 호환)
      config.intermediate_size 를 레이어별 실제 크기로 업데이트

출력:
  {output_dir}/
    pruned_model/          표준 HF 모델 (config.json + model.safetensors)
    pruning_report.json    레이어별 압축률 상세 보고

사용법:
  python elastic/phase5_prune.py \\
    --trained_dir elastic_results/phase2_medmcqa_l0.01 \\
    --base_model_path models/Llama-3.2-1B \\
    --output_dir elastic_results/phase5_pruned \\
    --threshold 0.05          # 이 값 이하 mask → 제거
    --min_keep_ratio 0.1      # 레이어당 최소 10% 유지 (너무 많이 제거 방지)
"""

import argparse
import json
import os
import sys

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "train"))


# ── args ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Phase 5: Elastic Pruning → Compact Model")
    p.add_argument("--trained_dir", required=True,
                   help="Phase 2-4 학습 결과 디렉토리 (elastic_metrics/mask_final.json 포함)")
    p.add_argument("--base_model_path", required=True,
                   help="원본 base 모델 경로 (config 참조용)")
    p.add_argument("--output_dir", required=True,
                   help="pruned 모델 저장 경로")
    p.add_argument("--threshold", type=float, default=0.05,
                   help="이 값 이하 mask → 해당 차원 제거")
    p.add_argument("--min_keep_ratio", type=float, default=0.1,
                   help="레이어당 최소 유지 비율 (0.1 = 최소 10% 유지)")
    p.add_argument("--device", default="cpu",
                   help="pruning 작업 장치 (cpu 권장)")
    return p.parse_args()


# ── mask 로드 ─────────────────────────────────────────────────────────────────

def load_mask_final(trained_dir: str) -> dict:
    mask_path = os.path.join(trained_dir, "elastic_metrics", "mask_final.json")
    if not os.path.exists(mask_path):
        raise FileNotFoundError(
            f"mask_final.json 을 찾을 수 없습니다: {mask_path}\n"
            "Phase 2-4 학습이 완료되었는지 확인하세요."
        )
    with open(mask_path) as f:
        data = json.load(f)
    return data  # {"threshold": ..., "layers": {"0": {"mask_values": [...], "keep_indices": [...], ...}, ...}}


# ── pruning 핵심 함수 ──────────────────────────────────────────────────────────

def prune_mlp_layer(mlp: nn.Module, keep_idx: list,
                    device: torch.device) -> None:
    """
    gate_proj / up_proj / down_proj 를 keep_idx 에 맞게 물리적으로 축소.
    in-place 로 model 의 해당 Linear 교체.
    """
    n_keep = len(keep_idx)
    keep   = torch.tensor(keep_idx, dtype=torch.long, device=device)

    # gate_proj: [intermediate, hidden] → [n_keep, hidden]
    old_gate = mlp.gate_proj
    new_gate  = nn.Linear(old_gate.in_features, n_keep, bias=old_gate.bias is not None)
    new_gate.weight.data = old_gate.weight.data[keep, :].to(device)
    if old_gate.bias is not None:
        new_gate.bias.data = old_gate.bias.data[keep].to(device)
    mlp.gate_proj = new_gate

    # up_proj: [intermediate, hidden] → [n_keep, hidden]
    old_up = mlp.up_proj
    new_up  = nn.Linear(old_up.in_features, n_keep, bias=old_up.bias is not None)
    new_up.weight.data = old_up.weight.data[keep, :].to(device)
    if old_up.bias is not None:
        new_up.bias.data = old_up.bias.data[keep].to(device)
    mlp.up_proj = new_up

    # down_proj: [hidden, intermediate] → [hidden, n_keep]
    old_down = mlp.down_proj
    new_down  = nn.Linear(n_keep, old_down.out_features, bias=old_down.bias is not None)
    new_down.weight.data = old_down.weight.data[:, keep].to(device)
    if old_down.bias is not None:
        new_down.bias.data = old_down.bias.data.to(device)
    mlp.down_proj = new_down


# ── 학습된 weights → base model 복사 ──────────────────────────────────────────

def load_trained_weights_into_base(model: nn.Module, trained_dir: str,
                                    device: torch.device) -> None:
    """
    Phase 2-4 로 학습된 체크포인트의 gate/up/down_proj 가중치를 base model 에 복사.
    elastic_mask 등 추가 파라미터는 무시 (strict=False).
    """
    from safetensors.torch import load_file as st_load
    import glob

    # safetensors 우선, 없으면 pytorch_model.bin
    st_files = sorted(glob.glob(os.path.join(trained_dir, "*.safetensors")))
    bin_files = sorted(glob.glob(os.path.join(trained_dir, "*.bin")))

    if st_files:
        state_dict = {}
        for sf in st_files:
            state_dict.update(st_load(sf, device=str(device)))
    elif bin_files:
        state_dict = {}
        for bf in bin_files:
            state_dict.update(torch.load(bf, map_location=device))
    else:
        raise FileNotFoundError(
            f"학습된 가중치 파일을 찾을 수 없습니다: {trained_dir}"
        )

    # elastic_mask 제거 후 base model 에 로드
    filtered = {
        k: v for k, v in state_dict.items()
        if "elastic_mask" not in k and "elastic_head_mask" not in k
    }
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    unexpected_clean = [k for k in unexpected if "elastic" not in k]
    if unexpected_clean:
        print(f"[Prune] 예상치 못한 키 (비 elastic): {unexpected_clean[:5]}")
    print(f"[Prune] 가중치 로드 완료. missing={len(missing)}, unexpected={len(unexpected)}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    # ── mask 로드 ─────────────────────────────────────────────────────────────
    print(f"[Phase 5] mask_final.json 로드: {args.trained_dir}")
    mask_data = load_mask_final(args.trained_dir)
    layer_masks = mask_data["layers"]   # {"0": {"keep_indices": [...], ...}, ...}

    # ── base model 로드 ───────────────────────────────────────────────────────
    print(f"[Phase 5] base 모델 로드: {args.base_model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        torch_dtype=torch.float32,   # pruning 중 precision 유지
    )
    model = model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)

    # ── 학습된 가중치 복사 ────────────────────────────────────────────────────
    print(f"[Phase 5] 학습된 가중치 복사: {args.trained_dir}")
    load_trained_weights_into_base(model, args.trained_dir, device)

    # ── 레이어별 pruning ──────────────────────────────────────────────────────
    original_intermediate = model.config.intermediate_size
    min_keep = max(1, int(original_intermediate * args.min_keep_ratio))

    report = {
        "threshold": args.threshold,
        "min_keep_ratio": args.min_keep_ratio,
        "original_intermediate_size": original_intermediate,
        "layers": {},
    }
    total_orig  = 0
    total_kept  = 0

    print(f"\n[Phase 5] Pruning (threshold={args.threshold}) ...")
    for layer_idx, layer in enumerate(model.model.layers):
        layer_key = str(layer_idx)

        if layer_key not in layer_masks:
            print(f"  Layer {layer_idx:2d}: mask 없음 → skip")
            continue

        lm  = layer_masks[layer_key]
        raw_keep = lm.get("keep_indices", [])

        # threshold 재적용 (mask_final.json 의 threshold 와 다를 수 있음)
        mav  = lm["mask_values"]
        keep = [i for i, v in enumerate(mav) if max(0.0, v) > args.threshold]

        # 최소 유지 보장
        if len(keep) < min_keep:
            # MAV 기준 상위 min_keep 개 강제 유지
            sorted_idx = sorted(range(len(mav)),
                                key=lambda i: max(0.0, mav[i]),
                                reverse=True)
            keep = sorted(sorted_idx[:min_keep])

        n_keep = len(keep)
        n_orig = original_intermediate
        ratio  = n_keep / n_orig * 100

        prune_mlp_layer(layer.mlp, keep, device)

        report["layers"][layer_key] = {
            "n_original": n_orig,
            "n_keep": n_keep,
            "n_pruned": n_orig - n_keep,
            "keep_ratio_pct": round(ratio, 2),
        }
        total_orig += n_orig
        total_kept += n_keep

        bar = "█" * int(ratio / 5)
        print(f"  Layer {layer_idx:2d}: {n_orig} → {n_keep} ({ratio:.1f}%)  {bar}")

    # ── config 업데이트 ───────────────────────────────────────────────────────
    # 모든 레이어가 동일한 크기로 pruning 되는 경우 config 간단 업데이트
    kept_sizes = [r["n_keep"] for r in report["layers"].values()]
    if len(set(kept_sizes)) == 1:
        model.config.intermediate_size = kept_sizes[0]
        print(f"\n[Phase 5] config.intermediate_size: "
              f"{original_intermediate} → {kept_sizes[0]}")
    else:
        print(f"\n[Phase 5] 레이어별 크기 다름 → config 는 원본 유지 "
              f"(per-layer 크기는 report 참조)")
        model.config.intermediate_size = original_intermediate  # 원본 유지

    # ── 저장 ─────────────────────────────────────────────────────────────────
    pruned_model_dir = os.path.join(args.output_dir, "pruned_model")
    os.makedirs(pruned_model_dir, exist_ok=True)

    print(f"\n[Phase 5] pruned 모델 저장: {pruned_model_dir}")
    model.save_pretrained(pruned_model_dir)
    tokenizer.save_pretrained(pruned_model_dir)

    # ── report ────────────────────────────────────────────────────────────────
    overall_ratio = total_kept / total_orig * 100 if total_orig > 0 else 0.0
    report["summary"] = {
        "total_original_dims": total_orig,
        "total_kept_dims":     total_kept,
        "total_pruned_dims":   total_orig - total_kept,
        "overall_keep_ratio_pct": round(overall_ratio, 2),
        "overall_compression": round(100 - overall_ratio, 2),
    }
    report_path = os.path.join(args.output_dir, "pruning_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    # ── 파라미터 수 비교 ──────────────────────────────────────────────────────
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n{'=' * 55}")
    print(f"  Pruning 완료 요약")
    print(f"{'=' * 55}")
    print(f"  MLP 유지율   : {overall_ratio:.1f}%  "
          f"(압축률 {100 - overall_ratio:.1f}%)")
    print(f"  Pruned 파라미터 수 : {n_params:,} ({n_params / 1e9:.3f}B)")
    print(f"  Report       : {report_path}")
    print(f"  Pruned model : {pruned_model_dir}")
    print(f"\n다음 단계: eval_mc.py 로 성능 평가 + viz/visualize_elastic.py 시각화")


if __name__ == "__main__":
    main()
