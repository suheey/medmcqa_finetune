"""
activation_prune.py — Activation-based MLP Width Pruning
─────────────────────────────────────────────────────────────────────────────
gradient 기반 mask 학습을 완전히 버리고, forward pass 측정으로 중요도를 직접 계산.

핵심 아이디어:
  - 각 MLP intermediate 차원의 "중요도" = 해당 차원이 내보내는 신호의 평균 절대값
      score[l][i] = mean over samples( |SiLU(gate_i) × up_i| )
  - score 낮은 dim = 어떤 입력이 와도 거의 0 → 제거해도 출력 변화 미미
  - score 높은 dim = 실제로 정보를 전달하는 중요한 차원 → 보존

Adam 정규화 문제 없음: 단순 forward 통계 측정이므로 optimizer 관계 없음.

사용법:
  python elastic/activation_prune.py \\
    --model_path  models/Llama-3.2-1B              # 또는 파인튜닝된 모델 경로 \\
    --dataset     piqa \\
    --keep_ratio  0.5                              # 각 레이어 50% 유지 \\
    --n_samples   500 \\
    --output_dir  results/act_pruned_piqa_50pct

출력:
  {output_dir}/
    pruned_model/       HF 호환 pruned 모델
    activation_scores/  레이어별 MAV JSON
    pruning_report.json 압축률 상세
    eval_pruned.log     accuracy 평가 결과
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "train"))

from train_mc import FORMAT_FN, DATASET_FIELDS, load_mc_dataset, OPTION_MAP_4, OPTION_MAP_5
from position_prune import (
    POSITION_METHODS,
    get_layer_budget_position,
    measure_gradient_sensitivity,
    get_layer_budget_from_gradient,
    apply_position_keep,
    find_nominal_for_target_compression,
)


# ── args ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path",  required=True,
                   help="base 또는 fine-tuned 모델 경로")
    p.add_argument("--dataset",     required=True,
                   help="piqa | sciq | lex_glue | medmcqa")
    p.add_argument("--keep_ratio",  type=float, default=0.5,
                   help="레이어당 유지할 dim 비율 (0.5 = 50% 유지, 50% 제거)")
    p.add_argument("--n_samples",   type=int,   default=500,
                   help="중요도 측정에 사용할 샘플 수")
    p.add_argument("--output_dir",  required=True)
    p.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch_size",  type=int, default=4)
    p.add_argument("--max_length",  type=int, default=512)
    p.add_argument("--min_keep_ratio", type=float, default=0.1,
                   help="레이어당 최소 유지 비율 (너무 많이 제거 방지)")
    p.add_argument("--eval_samples", type=int, default=0,
                   help="pruning 후 평가할 샘플 수 (0=전체 eval set)")
    p.add_argument("--adaptive", action="store_true",
                   help="레이어별 중요도 차등 적용 (early 많이, late 조금 drop) [heuristic]")
    p.add_argument("--adaptive_method", type=str, default=None,
                   choices=["heuristic", "median", "top10", "alive"],
                   help="data-driven adaptive method: "
                        "median=레이어 중앙 활성값, "
                        "top10=상위10%% 평균, "
                        "alive=활성 neuron 비율. "
                        "지정 시 --adaptive 자동 적용.")
    p.add_argument("--reverse_weights", action="store_true",
                   help="activity weight 반전: activity 높은 레이어를 더 많이 drop "
                        "(기본은 activity 낮은 레이어를 더 많이 drop)")
    p.add_argument("--position_method", type=str, default=None,
                   choices=POSITION_METHODS,
                   help="Position-based D1 layer budget method. "
                        "D2 (neuron selection) always uses MAV. "
                        "sigmoid_mono/gaussian_*/step_late: curve shapes; "
                        "pos_grad: gradient sensitivity (backward pass).")
    p.add_argument("--target_actual_compression", type=float, default=None,
                   help="원하는 실제 평균 MLP drop %% (예: 60 → 전체 뉴런의 60%% 제거). "
                        "지정 시 --keep_ratio 를 무시하고 binary search 로 nominal drop 을 자동 결정. "
                        "position_method 와 함께 사용. (min_keep_ratio 는 0.01 로 자동 설정)")
    p.add_argument("--max_layer_drop", type=float, default=100.0,
                   help="단일 레이어 최대 drop %% 상한 (기본 100.0). "
                        "기존 동작 재현 시 90.0 으로 설정.")
    return p.parse_args()


# ── 포맷 헬퍼 ────────────────────────────────────────────────────────────────

import hashlib, random as _random

_OPTION_MAP_5 = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}

EVAL_FORMAT = {
    "piqa": {
        "format": lambda d: f"Question: {d['goal']}\nChoices:\nA. {d['sol1']}\nB. {d['sol2']}\nAnswer:",
        "gold":   lambda d: "A" if d["label"] == 0 else "B",
        "options": ["A", "B"],
    },
    "sciq": {
        "format": None,
        "gold":   None,
        "options": ["A", "B", "C", "D"],
    },
    "lex_glue": {
        "format": lambda d: (
            f"Question: {d['context']}\nChoices:\n"
            f"A. {d['endings'][0]}\nB. {d['endings'][1]}\n"
            f"C. {d['endings'][2]}\nD. {d['endings'][3]}\nE. {d['endings'][4]}\nAnswer:"
        ),
        "gold":   lambda d: _OPTION_MAP_5[d["label"]],
        "options": ["A", "B", "C", "D", "E"],
    },
    "medmcqa": {
        "format": lambda d: (
            f"Question: {d['question']}\nChoices:\n"
            f"A. {d['opa']}\nB. {d['opb']}\nC. {d['opc']}\nD. {d['opd']}\nAnswer:"
        ),
        "gold":   lambda d: OPTION_MAP_4[d["cop"]],
        "options": ["A", "B", "C", "D"],
    },
    "pubmedqa": {
        "format": lambda d: (
            "Context: " + " ".join(d["context"]["contexts"]) + "\n"
            f"Question: {d['question']}\n"
            "Choices:\nA. yes\nB. no\nC. maybe\nAnswer:"
        ),
        "gold":   lambda d: {"yes": "A", "no": "B", "maybe": "C"}[d["final_decision"]],
        "options": ["A", "B", "C"],
    },
}

def _sciq_fmt(doc):
    seed = int(hashlib.md5(doc["question"].encode()).hexdigest(), 16) % (2**32)
    rng  = _random.Random(seed)
    choices = [doc["distractor1"], doc["distractor2"], doc["distractor3"], doc["correct_answer"]]
    idx = list(range(4)); rng.shuffle(idx)
    shuffled = [choices[i] for i in idx]
    correct_pos = idx.index(3)
    prefix = f"{doc['support']}\n" if doc["support"].strip() else ""
    prompt = (f"{prefix}Question: {doc['question']}\nChoices:\n"
              f"A. {shuffled[0]}\nB. {shuffled[1]}\nC. {shuffled[2]}\nD. {shuffled[3]}\nAnswer:")
    return prompt, OPTION_MAP_4[correct_pos]

EVAL_FORMAT["sciq"]["format"] = lambda d: _sciq_fmt(d)[0]
EVAL_FORMAT["sciq"]["gold"]   = lambda d: _sciq_fmt(d)[1]


# ── Adaptive keep ratio 계산 ──────────────────────────────────────────────────

def get_adaptive_keep_ratios(n_layers: int, global_drop_pct: float,
                              min_keep: float = 0.10) -> dict:
    """
    전체 평균 drop = global_drop_pct% 를 유지하면서
    early layer 는 더 많이, late layer 는 더 조금 drop.

    Weight 설계 (높을수록 많이 drop):
      Early  (앞 25%) : 3.0  — MLP MAV 거의 0, 안전하게 많이 제거
      Mid    (25~60%) : 1.5  — 중간 역할
      Late   (60~끝)  : 0.35 — domain knowledge 저장, 보수적으로 제거

    weights 의 평균 = 1.0 이 되도록 정규화 → 전체 평균 drop = global_drop_pct.
    """
    raw_weights = []
    for li in range(n_layers):
        frac = li / max(n_layers - 1, 1)
        if frac < 0.25:
            w = 3.0
        elif frac < 0.60:
            w = 1.5
        else:
            w = 0.35
        raw_weights.append(w)

    avg_w = sum(raw_weights) / len(raw_weights)
    norm_weights = [w / avg_w for w in raw_weights]

    keep_ratios = {}
    for li, w in enumerate(norm_weights):
        layer_drop_pct = min(global_drop_pct * w, 90.0)
        keep_ratios[li] = max(1.0 - layer_drop_pct / 100.0, min_keep)
    return keep_ratios


# ── Data-driven rank-weighted global pruning ─────────────────────────────────

def get_global_rankweighted_keep(scores: dict, global_drop_pct: float,
                                  method: str, min_keep_ratio: float = 0.10,
                                  reverse: bool = False) -> dict:
    """
    Rank-weighted global pruning.

    "어떤 neuron을 자를지" → 레이어 내 rank (scale 무관, MAV 낮은 것 drop)
    "레이어를 얼마나 자를지" → 레이어 전체 활성화 수준 (data-driven)

    method:
      median : 레이어 MAV 중앙값  — 전형적 neuron 활성 수준
      top10  : 상위 10% MAV 평균 — 레이어 최대 기여 잠재력
      alive  : mean * 5% 초과 비율 — 살아있는 neuron 가동률

    reverse=True : activity 높은 layer를 더 많이 drop (late layer 집중)

    Returns: {layer_idx: [keep_indices]}
    """
    # Step 1: 레이어 내 rank 정규화 → [0, 1]  (0=최하위, 1=최상위)
    rank_scores = {}
    for li, s in scores.items():
        ranks = np.argsort(np.argsort(s)).astype(float)
        r = ranks / max(len(s) - 1, 1)
        rank_scores[li] = r  # MAV 낮은 것 = 낮은 score = drop 대상

    # Step 2: 레이어 activity 측정 (방법별)
    activity = {}
    for li, s in scores.items():
        if method == "median":
            activity[li] = float(np.median(s))
        elif method == "top10":
            k = max(1, int(len(s) * 0.10))
            activity[li] = float(np.sort(s)[::-1][:k].mean())
        elif method == "alive":
            threshold = float(np.mean(s)) * 0.05
            activity[li] = float((s > threshold).mean())
        else:
            raise ValueError(f"Unknown method: {method}")

    # Step 3: activity → [0.3, 3.0] weight
    #   reverse=False (기본): activity 낮음 → weight 낮음 → 더 많이 잘림 (early layer 더 drop)
    #   reverse=True:         activity 높음 → weight 낮음 → 더 많이 잘림 (late layer 더 drop)
    a_vals = list(activity.values())
    a_min, a_max = min(a_vals), max(a_vals)
    a_range = a_max - a_min if a_max > a_min else 1.0
    if reverse:
        w = {li: 0.3 + 2.7 * (1.0 - (activity[li] - a_min) / a_range) for li in scores}
    else:
        w = {li: 0.3 + 2.7 * (activity[li] - a_min) / a_range for li in scores}

    rev_tag = " [REVERSED]" if reverse else ""
    print(f"\n  [{method}{rev_tag}] Layer activity weights:")
    for li in sorted(w):
        print(f"    L{li:2d}: activity={activity[li]:.5f}  weight={w[li]:.3f}")

    # Step 4: effective_score = rank_score × weight
    eff = {li: rank_scores[li] * w[li] for li in scores}

    # Step 5: global 하위 global_drop_pct% 제거
    all_items = [(eff[li][i], li, int(i))
                 for li in eff for i in range(len(eff[li]))]
    all_items.sort(key=lambda x: x[0])
    n_total = len(all_items)
    n_drop  = int(n_total * global_drop_pct / 100.0)
    drop_set = {(li, i) for _, li, i in all_items[:n_drop]}

    # Step 6: keep indices 구성 + min_keep 강제
    layer_keep = {}
    for li, s in scores.items():
        keep_idx = [i for i in range(len(s)) if (li, i) not in drop_set]
        min_count = max(1, int(len(s) * min_keep_ratio))
        if len(keep_idx) < min_count:
            forced = np.argsort(s)[::-1][:min_count].tolist()
            keep_idx = sorted(set(keep_idx) | set(forced))
        layer_keep[li] = sorted(keep_idx)
    return layer_keep


# ── 중요도 측정 ───────────────────────────────────────────────────────────────

def measure_activation_importance(model, tokenizer, dataset, fmt_fn, args):
    """
    각 레이어의 MLP intermediate 차원별 MAV (Mean Absolute Value) 측정.
    hook: down_proj 직전의 [B, T, intermediate] 텐서를 캡처.
    Returns: {layer_idx: np.array of shape [intermediate_size]}
    """
    device = torch.device(args.device)
    model  = model.to(device)
    model.eval()

    num_layers = len(model.model.layers)
    intermediate_size = model.config.intermediate_size

    # 레이어별 누적 합과 카운트
    accum = {i: np.zeros(intermediate_size, dtype=np.float64) for i in range(num_layers)}
    count = {i: 0 for i in range(num_layers)}

    hooks = []

    def make_hook(layer_idx):
        def hook(module, inp, output):
            # inp[0]: [B, T, intermediate]  (down_proj 입력 = gate*up*act 결과)
            x = inp[0].detach().float().cpu().numpy()  # [B, T, intermediate]
            # |x|의 평균을 토큰 차원으로 집약
            abs_mean = np.abs(x).mean(axis=(0, 1))     # [intermediate]
            accum[layer_idx] += abs_mean
            count[layer_idx] += 1
        return hook

    for i, layer in enumerate(model.model.layers):
        h = layer.mlp.down_proj.register_forward_hook(make_hook(i))
        hooks.append(h)

    # 샘플 forward
    fmt_cfg = EVAL_FORMAT[args.dataset]
    n_done  = 0
    with torch.no_grad():
        for doc in dataset:
            if n_done >= args.n_samples:
                break
            prompt = fmt_cfg["format"](doc)
            inputs = tokenizer(
                prompt, return_tensors="pt",
                truncation=True, max_length=args.max_length,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            model(**inputs)
            n_done += 1
            if n_done % 100 == 0:
                print(f"  [{n_done}/{args.n_samples}] samples processed", flush=True)

    for h in hooks:
        h.remove()

    # 평균 계산
    scores = {}
    for i in range(num_layers):
        if count[i] > 0:
            scores[i] = accum[i] / count[i]
        else:
            scores[i] = np.zeros(intermediate_size)

    print(f"  Measured {n_done} samples across {num_layers} layers")
    return scores


# ── pruning 핵심 (phase5_prune.py 와 동일 로직) ──────────────────────────────

def prune_mlp_layer(mlp, keep_idx, device):
    keep = torch.tensor(keep_idx, dtype=torch.long, device=device)
    n_keep = len(keep_idx)

    old_gate = mlp.gate_proj
    new_gate  = nn.Linear(old_gate.in_features, n_keep, bias=old_gate.bias is not None)
    new_gate.weight.data = old_gate.weight.data[keep, :]
    if old_gate.bias is not None:
        new_gate.bias.data = old_gate.bias.data[keep]
    mlp.gate_proj = new_gate

    old_up = mlp.up_proj
    new_up  = nn.Linear(old_up.in_features, n_keep, bias=old_up.bias is not None)
    new_up.weight.data = old_up.weight.data[keep, :]
    if old_up.bias is not None:
        new_up.bias.data = old_up.bias.data[keep]
    mlp.up_proj = new_up

    old_down = mlp.down_proj
    new_down  = nn.Linear(n_keep, old_down.out_features, bias=old_down.bias is not None)
    new_down.weight.data = old_down.weight.data[:, keep]
    if old_down.bias is not None:
        new_down.bias.data = old_down.bias.data
    mlp.down_proj = new_down


# ── 평가 ─────────────────────────────────────────────────────────────────────

def evaluate(model, tokenizer, dataset, args, limit=None):
    device  = torch.device(args.device)
    model   = model.to(device)
    model.eval()
    fmt_cfg = EVAL_FORMAT[args.dataset]
    options = fmt_cfg["options"]
    option_ids = {
        o: tokenizer(f" {o}", add_special_tokens=False).input_ids[-1]
        for o in options
    }
    correct = total = 0
    with torch.no_grad():
        for doc in dataset:
            if limit and total >= limit:
                break
            prompt = fmt_cfg["format"](doc)
            gold   = fmt_cfg["gold"](doc)
            inputs = tokenizer(
                prompt, return_tensors="pt",
                truncation=True, max_length=args.max_length,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = model(**inputs).logits[0, -1, :]
            pred   = max(options, key=lambda o: logits[option_ids[o]].item())
            if pred == gold:
                correct += 1
            total += 1
    return correct / total if total > 0 else 0.0


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    score_dir = os.path.join(args.output_dir, "activation_scores")
    os.makedirs(score_dir, exist_ok=True)

    # ── target_actual_compression: min_keep_ratio 를 0.01 로 자동 설정 ───────────
    if args.target_actual_compression is not None:
        if args.position_method is None:
            raise ValueError("--target_actual_compression 은 --position_method 와 함께 사용해야 합니다.")
        args.min_keep_ratio = 0.01

    print(f"\n{'='*60}")
    print(f"  Activation-based MLP Width Pruning")
    print(f"  model      : {args.model_path}")
    print(f"  dataset    : {args.dataset}")
    if args.target_actual_compression is not None:
        print(f"  target_actual_compression : {args.target_actual_compression:.1f}%  (binary search)")
    else:
        print(f"  keep_ratio : {args.keep_ratio} ({args.keep_ratio*100:.0f}% kept)")
    print(f"  n_samples  : {args.n_samples}")
    print(f"  max_layer_drop : {args.max_layer_drop:.1f}%")
    print(f"{'='*60}\n")

    # ── 모델 & 데이터 로드 ────────────────────────────────────────────────────
    print("[Step 1] Loading model and data...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False

    train_raw, eval_raw = load_mc_dataset(args.dataset)
    fmt_fn = FORMAT_FN[args.dataset]

    intermediate_size = model.config.intermediate_size
    num_layers_count = len(model.model.layers)

    # ── target_actual_compression: binary search 로 nominal global_drop_pct 결정 ─
    if args.target_actual_compression is not None and args.position_method != "pos_grad":
        print(f"\n  [Binary Search] Finding nominal drop% for actual {args.target_actual_compression:.1f}% compression ...")
        nominal_drop, actual_drop = find_nominal_for_target_compression(
            method=args.position_method,
            n_layers=num_layers_count,
            target_actual_drop_pct=args.target_actual_compression,
            min_keep_ratio=args.min_keep_ratio,
            max_layer_drop=100.0,      # target_actual_compression 모드: cap 제거
            step_w_early=0.50,         # target_actual_compression 모드: 앞 레이어도 자연스럽게 drop
        )
        print(f"  → nominal={nominal_drop:.2f}%  actual={actual_drop:.2f}%")
        global_drop_pct = nominal_drop
        args.keep_ratio = 1.0 - actual_drop / 100.0  # 참고용
    else:
        global_drop_pct = (1.0 - args.keep_ratio) * 100.0

    n_keep_target = max(
        int(intermediate_size * args.min_keep_ratio),
        int(intermediate_size * args.keep_ratio),
    )
    min_keep = max(1, int(intermediate_size * args.min_keep_ratio))

    # ── 중요도 측정 ───────────────────────────────────────────────────────────
    print(f"\n[Step 2] Measuring activation importance ({args.n_samples} samples)...")
    scores = measure_activation_importance(model, tokenizer, train_raw, fmt_fn, args)

    # 저장
    scores_serializable = {str(li): s.tolist() for li, s in scores.items()}
    with open(os.path.join(score_dir, "layer_mav.json"), "w") as f:
        json.dump(scores_serializable, f)

    # 통계 출력
    print("\n  Layer importance summary (mean MAV):")
    for li, s in sorted(scores.items()):
        pct_low = 100 * (s < s.max() * 0.05).mean()
        print(f"  L{li:2d}: mean={s.mean():.5f}  max={s.max():.5f}  "
              f"near-zero(<5%max)={pct_low:.1f}%")

    # ── keep indices 선택 ─────────────────────────────────────────────────────
    num_layers = len(model.model.layers)
    # target_actual_compression 모드에서는 이미 global_drop_pct 가 설정됨
    if args.target_actual_compression is None:
        global_drop_pct = (1.0 - args.keep_ratio) * 100.0

    # adaptive_method 지정 시 자동으로 adaptive 모드
    method = args.adaptive_method
    if args.position_method:
        pos_method = args.position_method
        if pos_method == "pos_grad":
            print(f"\n[Step 3] Selecting keep indices  [POSITION: pos_grad]  "
                  f"(global_drop={global_drop_pct:.1f}%)")
            fmt_cfg = EVAL_FORMAT[args.dataset]
            grad_sens = measure_gradient_sensitivity(
                model, tokenizer, train_raw, fmt_cfg, args)
            layer_keep_ratios = get_layer_budget_from_gradient(
                grad_sens, global_drop_pct, min_keep_ratio=args.min_keep_ratio)
        else:
            print(f"\n[Step 3] Selecting keep indices  [POSITION: {pos_method}]  "
                  f"(global_drop={global_drop_pct:.1f}%)")
            # target_actual_compression 모드: max_layer_drop=100, step_w_early=0.5
            # 일반 모드: 기존 기본값(max_layer_drop=90, step_w_early=0.15) 유지
            if args.target_actual_compression is not None:
                _max_ld    = 100.0
                _step_we   = 0.50
            else:
                _max_ld    = args.max_layer_drop
                _step_we   = 0.15
            layer_keep_ratios = get_layer_budget_position(
                pos_method, num_layers, global_drop_pct,
                min_keep_ratio=args.min_keep_ratio,
                max_layer_drop=_max_ld,
                step_w_early=_step_we)
        layer_keep = apply_position_keep(scores, layer_keep_ratios,
                                          min_keep_ratio=args.min_keep_ratio)
    elif method and method != "heuristic":
        print(f"\n[Step 3] Selecting keep indices  [RANK-WEIGHTED: {method}]  "
              f"(global_drop={global_drop_pct:.1f}%)")
        layer_keep = get_global_rankweighted_keep(
            scores, global_drop_pct, method,
            min_keep_ratio=args.min_keep_ratio,
            reverse=args.reverse_weights)
    elif args.adaptive or method == "heuristic":
        print(f"\n[Step 3] Selecting keep indices  [ADAPTIVE heuristic]  "
              f"(global_drop={global_drop_pct:.1f}%)")
        layer_keep_ratios = get_adaptive_keep_ratios(
            num_layers, global_drop_pct, min_keep=args.min_keep_ratio)
        layer_keep = {}
        for li, s in scores.items():
            kr     = layer_keep_ratios[li]
            n_keep = max(max(1, int(len(s) * args.min_keep_ratio)),
                         int(len(s) * kr))
            keep_idx = np.argsort(s)[::-1][:n_keep].tolist()  # MAV 높은 것 보존
            layer_keep[li] = sorted(keep_idx)
    else:
        print(f"\n[Step 3] Selecting keep indices  [UNIFORM]  "
              f"(keep_ratio={args.keep_ratio})")
        layer_keep = {}
        for li, s in scores.items():
            n_keep = max(max(1, int(len(s) * args.min_keep_ratio)),
                         int(len(s) * args.keep_ratio))
            keep_idx = np.argsort(s)[::-1][:n_keep].tolist()  # MAV 높은 것 보존
            layer_keep[li] = sorted(keep_idx)

    actual_drop_pcts = []
    for li, s in scores.items():
        n_keep = len(layer_keep[li])
        actual_drop = (1 - n_keep / len(s)) * 100
        actual_drop_pcts.append(actual_drop)
        print(f"  L{li:2d}: {len(s)} → {n_keep} dims kept "
              f"({n_keep/len(s)*100:.1f}% keep, {actual_drop:.1f}% drop)")

    print(f"\n  Avg drop across layers: {np.mean(actual_drop_pcts):.1f}%")

    # mask_final.json 형식으로 저장 (phase5 와 호환)
    _method_tag = (f"position:{args.position_method}" if args.position_method
                   else (f"rank_weighted:{method}" if (method and method != "heuristic")
                         else ("adaptive_heuristic" if (args.adaptive or method == "heuristic")
                               else "uniform")))
    mask_final = {
        "method": _method_tag,
        "keep_ratio": args.keep_ratio,
        "n_samples": args.n_samples,
        "layers": {
            str(li): {
                "mask_values": scores[li].tolist(),
                "keep_indices": layer_keep[li],
                "n_keep": len(layer_keep[li]),
                "n_total": len(scores[li]),
                "pct_active": len(layer_keep[li]) / len(scores[li]) * 100,
            }
            for li in scores
        }
    }
    with open(os.path.join(args.output_dir, "mask_final.json"), "w") as f:
        json.dump(mask_final, f, indent=2)

    # ── 실제 pruning ──────────────────────────────────────────────────────────
    print(f"\n[Step 4] Physically pruning model...")
    device = torch.device(args.device)
    model  = model.to(device)

    report = {
        "model_path": args.model_path,
        "dataset": args.dataset,
        "keep_ratio": args.keep_ratio,
        "n_samples": args.n_samples,
        "original_intermediate_size": intermediate_size,
        "layers": {},
    }
    total_orig = 0
    total_kept = 0

    for layer_idx, layer in enumerate(model.model.layers):
        li = layer_idx
        keep_idx = layer_keep.get(li, list(range(intermediate_size)))
        n_keep = len(keep_idx)
        n_orig = intermediate_size
        ratio  = n_keep / n_orig * 100

        prune_mlp_layer(layer.mlp, keep_idx, device)

        report["layers"][str(li)] = {
            "n_original": n_orig,
            "n_keep": n_keep,
            "n_pruned": n_orig - n_keep,
            "keep_ratio_pct": round(ratio, 2),
        }
        total_orig += n_orig
        total_kept += n_keep
        bar = "█" * int(ratio / 5) + "░" * (20 - int(ratio / 5))
        print(f"  L{li:2d}: {n_orig} → {n_keep} ({ratio:.1f}%)  [{bar}]")

    # config 업데이트
    kept_sizes = [report["layers"][str(li)]["n_keep"]
                  for li in range(len(model.model.layers))]
    if len(set(kept_sizes)) == 1:
        model.config.intermediate_size = kept_sizes[0]
    else:
        # 레이어별로 다른 경우: 원본 유지 + per-layer 정보 저장
        # (train_full_mc.py 로딩 시 mlp_intermediate_sizes 참조)
        model.config.mlp_intermediate_sizes = kept_sizes

    overall_ratio = total_kept / total_orig * 100
    compression   = 100 - overall_ratio
    report["summary"] = {
        "total_original_dims": total_orig,
        "total_kept_dims":     total_kept,
        "total_pruned_dims":   total_orig - total_kept,
        "overall_keep_ratio_pct": round(overall_ratio, 2),
        "overall_compression":    round(compression, 2),
    }

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Overall: {overall_ratio:.1f}% kept, {compression:.1f}% pruned")
    print(f"  Pruned model params: {n_params:,} ({n_params/1e9:.3f}B)")

    # ── 저장 ─────────────────────────────────────────────────────────────────
    print(f"\n[Step 5] Saving pruned model...")
    pruned_dir = os.path.join(args.output_dir, "pruned_model")
    os.makedirs(pruned_dir, exist_ok=True)
    model.save_pretrained(pruned_dir)
    tokenizer.save_pretrained(pruned_dir)

    with open(os.path.join(args.output_dir, "pruning_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved to: {pruned_dir}")

    # ── 평가 ─────────────────────────────────────────────────────────────────
    print(f"\n[Step 6] Evaluating pruned model...")
    limit = args.eval_samples if args.eval_samples > 0 else None
    acc = evaluate(model, tokenizer, eval_raw, args, limit=limit)
    n_eval = limit or len(eval_raw)
    print(f"\n  Dataset    : {args.dataset}")
    print(f"  Accuracy   : {acc*100:.2f}%  ({int(acc*n_eval)}/{n_eval})")
    print(f"  Compression: {compression:.1f}%  ({total_orig}→{total_kept} MLP dims)")

    result = {
        "accuracy": round(acc * 100, 2),
        "keep_ratio": args.keep_ratio,
        "compression_pct": round(compression, 2),
        "n_eval": n_eval,
        "n_params": n_params,
    }
    with open(os.path.join(args.output_dir, "eval_result.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Done! Results in: {args.output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
