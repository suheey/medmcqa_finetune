"""
joint_prune.py — Joint MLP Width + Attention Head Pruning
──────────────────────────────────────────────────────────────────────────────
MLP  : gaussian_3q position method + MAV neuron selection (best overall)
Attn : activation-based per-KV-group importance score (GQA-aware)

Strategy A (MLP-heavy) : attn_drop_pct = mlp_drop_pct * 0.25
Strategy B (balanced)  : attn_drop_pct = mlp_drop_pct * 0.50

GQA layout (Llama-3.2-1B):
  Q heads: 32  K/V heads: 8  group_size: 4
  Removing KV group g removes Q heads [g*4 .. g*4+3] simultaneously.

Usage:
  python elastic/joint_prune.py \\
    --model_path  models/Llama-3.2-1B \\
    --dataset     piqa \\
    --mlp_drop_pct 70 \\
    --attn_strategy A \\
    --n_samples   500 \\
    --output_dir  results/joint/stratA/piqa/drop70pct_0402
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

from train_mc import FORMAT_FN, load_mc_dataset, OPTION_MAP_4
from position_prune import (
    get_layer_budget_position,
    apply_position_keep,
)

# ── eval format (copied from activation_prune) ───────────────────────────────
import hashlib, random as _random

_OPTION_MAP_5 = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}

EVAL_FORMAT = {
    "piqa": {
        "format": lambda d: f"Question: {d['goal']}\nChoices:\nA. {d['sol1']}\nB. {d['sol2']}\nAnswer:",
        "gold":   lambda d: "A" if d["label"] == 0 else "B",
        "options": ["A", "B"],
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
}


# ── args ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path",     required=True)
    p.add_argument("--dataset",        required=True, choices=["piqa", "lex_glue", "medmcqa"])
    p.add_argument("--mlp_drop_pct",   type=float, required=True,
                   help="MLP neuron drop %% (e.g. 70 = 70%% of MLP neurons removed)")
    p.add_argument("--attn_strategy",  required=True, choices=["A", "B"],
                   help="A: attn_drop=mlp*0.25  B: attn_drop=mlp*0.50")
    p.add_argument("--n_samples",      type=int, default=500)
    p.add_argument("--output_dir",     required=True)
    p.add_argument("--device",         default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max_length",     type=int, default=512)
    p.add_argument("--min_keep_ratio", type=float, default=0.01)
    p.add_argument("--eval_samples",   type=int, default=300)
    return p.parse_args()


# ── Step 1: measure MLP activation importance (MAV) ─────────────────────────

def measure_mlp_importance(model, tokenizer, dataset, fmt_cfg, args):
    device = torch.device(args.device)
    model.to(device).eval()

    num_layers      = len(model.model.layers)
    intermediate_sz = model.config.intermediate_size
    accum  = {i: np.zeros(intermediate_sz) for i in range(num_layers)}
    count  = {i: 0 for i in range(num_layers)}
    hooks  = []

    def make_hook(li):
        def hook(module, inp, out):
            x = inp[0].detach().float().cpu().numpy()
            accum[li] += np.abs(x).mean(axis=(0, 1))
            count[li] += 1
        return hook

    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_hook(i)))

    n_done = 0
    with torch.no_grad():
        for doc in dataset:
            if n_done >= args.n_samples:
                break
            prompt = fmt_cfg["format"](doc)
            inp = tokenizer(prompt, return_tensors="pt",
                            truncation=True, max_length=args.max_length)
            model(**{k: v.to(device) for k, v in inp.items()})
            n_done += 1
            if n_done % 100 == 0:
                print(f"  [MLP importance] {n_done}/{args.n_samples}", flush=True)

    for h in hooks:
        h.remove()

    scores = {i: (accum[i] / count[i] if count[i] > 0 else np.zeros(intermediate_sz))
              for i in range(num_layers)}
    print(f"  MLP importance measured over {n_done} samples")
    return scores


# ── Step 2: measure Attention head importance ─────────────────────────────────

def measure_attn_importance(model, tokenizer, dataset, fmt_cfg, args):
    """
    Hook on o_proj input to get per-head activation magnitude.
    o_proj input shape: [B, T, num_heads * head_dim]
    Reshape → [B, T, num_heads, head_dim] → mean |x| per head.

    GQA: group each 4 Q heads → importance per KV group = mean of group.
    Returns: {layer_idx: np.array([n_kv_groups])}
    """
    device      = torch.device(args.device)
    model.to(device).eval()

    num_layers  = len(model.model.layers)
    num_q_heads = model.config.num_attention_heads
    num_kv_heads= model.config.num_key_value_heads
    group_size  = num_q_heads // num_kv_heads
    head_dim    = model.config.hidden_size // num_q_heads

    accum = {i: np.zeros(num_kv_heads) for i in range(num_layers)}
    count = {i: 0 for i in range(num_layers)}
    hooks = []

    def make_hook(li):
        def hook(module, inp, out):
            # inp[0]: [B, T, num_q_heads * head_dim]
            x = inp[0].detach().float().cpu().numpy()
            B, T, _ = x.shape
            x = x.reshape(B, T, num_q_heads, head_dim)
            # per Q head magnitude: mean over B, T, head_dim
            q_importance = np.abs(x).mean(axis=(0, 1, 3))  # [num_q_heads]
            # average into KV groups
            kv_importance = np.array([
                q_importance[g * group_size:(g + 1) * group_size].mean()
                for g in range(num_kv_heads)
            ])
            accum[li] += kv_importance
            count[li] += 1
        return hook

    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.o_proj.register_forward_hook(make_hook(i)))

    n_done = 0
    with torch.no_grad():
        for doc in dataset:
            if n_done >= args.n_samples:
                break
            prompt = fmt_cfg["format"](doc)
            inp = tokenizer(prompt, return_tensors="pt",
                            truncation=True, max_length=args.max_length)
            model(**{k: v.to(device) for k, v in inp.items()})
            n_done += 1
            if n_done % 100 == 0:
                print(f"  [Attn importance] {n_done}/{args.n_samples}", flush=True)

    for h in hooks:
        h.remove()

    scores = {i: (accum[i] / count[i] if count[i] > 0 else np.zeros(num_kv_heads))
              for i in range(num_layers)}

    print(f"\n  Attn KV-group importance per layer:")
    for li in sorted(scores):
        s = scores[li]
        print(f"    L{li:2d}: " + " ".join(f"{v:.4f}" for v in s))
    return scores


# ── Step 3: prune MLP layers ──────────────────────────────────────────────────

def prune_mlp_layer(mlp, keep_idx, device):
    keep = torch.tensor(keep_idx, dtype=torch.long, device=device)
    n_keep = len(keep_idx)

    for proj_name, in_f, out_f, row_or_col in [
        ("gate_proj", mlp.gate_proj.in_features, n_keep, "row"),
        ("up_proj",   mlp.up_proj.in_features,   n_keep, "row"),
        ("down_proj", n_keep, mlp.down_proj.out_features, "col"),
    ]:
        old = getattr(mlp, proj_name)
        new = nn.Linear(in_f, out_f, bias=old.bias is not None)
        if row_or_col == "row":
            new.weight.data = old.weight.data[keep, :]
            if old.bias is not None:
                new.bias.data = old.bias.data[keep]
        else:
            new.weight.data = old.weight.data[:, keep]
            if old.bias is not None:
                new.bias.data = old.bias.data
        setattr(mlp, proj_name, new)


# ── Step 4: prune attention KV groups ────────────────────────────────────────

def prune_attn_layer(attn, keep_groups, device, num_q, num_kv, head_dim):
    """
    keep_groups: sorted list of KV group indices to KEEP.
    Physically removes corresponding rows/cols from q/k/v/o_proj weights.
    Updates attn config attributes in-place.

    num_q, num_kv, head_dim: pass from model.config to avoid version-dependent
    attribute access on LlamaAttention (num_heads may not exist in all versions).
    """
    group_sz = num_q // num_kv

    keep_groups_set = set(keep_groups)
    n_keep_kv = len(keep_groups)
    n_keep_q  = n_keep_kv * group_sz

    # Build index arrays
    keep_kv_rows = []
    for g in sorted(keep_groups):
        keep_kv_rows.extend(range(g * head_dim, (g + 1) * head_dim))

    keep_q_rows = []
    for g in sorted(keep_groups):
        keep_q_rows.extend(range(g * group_sz * head_dim,
                                  (g + 1) * group_sz * head_dim))

    keep_kv_t = torch.tensor(keep_kv_rows, dtype=torch.long, device=device)
    keep_q_t  = torch.tensor(keep_q_rows,  dtype=torch.long, device=device)

    hidden = attn.q_proj.in_features

    # q_proj: [num_q*head_dim, hidden] → [n_keep_q*head_dim, hidden]
    new_q = nn.Linear(hidden, n_keep_q * head_dim, bias=attn.q_proj.bias is not None)
    new_q.weight.data = attn.q_proj.weight.data[keep_q_t, :]
    if attn.q_proj.bias is not None:
        new_q.bias.data = attn.q_proj.bias.data[keep_q_t]
    attn.q_proj = new_q

    # k_proj / v_proj: [num_kv*head_dim, hidden] → [n_keep_kv*head_dim, hidden]
    for proj_name in ["k_proj", "v_proj"]:
        old = getattr(attn, proj_name)
        new = nn.Linear(hidden, n_keep_kv * head_dim, bias=old.bias is not None)
        new.weight.data = old.weight.data[keep_kv_t, :]
        if old.bias is not None:
            new.bias.data = old.bias.data[keep_kv_t]
        setattr(attn, proj_name, new)

    # o_proj: [hidden, num_q*head_dim] → [hidden, n_keep_q*head_dim]
    old_o = attn.o_proj
    new_o = nn.Linear(n_keep_q * head_dim, hidden, bias=old_o.bias is not None)
    new_o.weight.data = old_o.weight.data[:, keep_q_t]
    if old_o.bias is not None:
        new_o.bias.data = old_o.bias.data
    attn.o_proj = new_o

    # update attn metadata
    attn.num_heads           = n_keep_q
    attn.num_key_value_heads = n_keep_kv
    attn.num_key_value_groups = group_sz  # stays same (always group_sz:1)


# ── Step 5: evaluate ──────────────────────────────────────────────────────────

def evaluate(model, tokenizer, dataset, fmt_cfg, args, limit=None):
    device = torch.device(args.device)
    model.to(device).eval()
    options    = fmt_cfg["options"]
    option_ids = {o: tokenizer(f" {o}", add_special_tokens=False).input_ids[-1]
                  for o in options}
    correct = total = 0
    with torch.no_grad():
        for doc in dataset:
            if limit and total >= limit:
                break
            prompt = fmt_cfg["format"](doc)
            inp = tokenizer(prompt, return_tensors="pt",
                            truncation=True, max_length=args.max_length)
            logits = model(**{k: v.to(device) for k, v in inp.items()}).logits[0, -1, :]
            pred   = max(options, key=lambda o: logits[option_ids[o]].item())
            correct += (pred == fmt_cfg["gold"](doc))
            total   += 1
    return correct / total if total > 0 else 0.0


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Attn drop rate from strategy
    ratio = 0.25 if args.attn_strategy == "A" else 0.50
    attn_drop_pct = args.mlp_drop_pct * ratio
    mlp_keep_ratio = 1.0 - args.mlp_drop_pct / 100.0

    print(f"\n{'='*60}")
    print(f"  Joint MLP + Attention Head Pruning")
    print(f"  model          : {args.model_path}")
    print(f"  dataset        : {args.dataset}")
    print(f"  MLP drop       : {args.mlp_drop_pct:.1f}%  (gaussian_3q)")
    print(f"  Attn drop      : {attn_drop_pct:.1f}%  (strategy {args.attn_strategy})")
    print(f"  output_dir     : {args.output_dir}")
    print(f"{'='*60}\n")

    # ── Load ─────────────────────────────────────────────────────────────────
    print("[1/6] Loading model & data...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
    model.config.use_cache = False

    train_raw, eval_raw = load_mc_dataset(args.dataset)
    fmt_cfg = EVAL_FORMAT[args.dataset]

    num_layers   = len(model.model.layers)
    num_kv_heads = model.config.num_key_value_heads   # 8 for 1B
    group_sz     = model.config.num_attention_heads // num_kv_heads  # 4

    # How many KV groups to remove per layer
    n_remove_kv = round(num_kv_heads * attn_drop_pct / 100.0)
    n_remove_kv = min(n_remove_kv, num_kv_heads - 1)  # keep at least 1 group

    print(f"\n  Config: {num_layers} layers, {num_kv_heads} KV heads, group_size={group_sz}")
    print(f"  Attn: removing {n_remove_kv}/{num_kv_heads} KV groups per layer "
          f"({100*n_remove_kv/num_kv_heads:.1f}% actual)")

    # ── Baseline eval ────────────────────────────────────────────────────────
    print("\n[2/6] Baseline evaluation...")
    base_acc = evaluate(model, tokenizer, eval_raw, fmt_cfg, args,
                        limit=args.eval_samples)
    print(f"  Baseline accuracy: {base_acc*100:.1f}%")

    # ── Measure MLP importance ───────────────────────────────────────────────
    print("\n[3/6] Measuring MLP activation importance (gaussian_3q)...")
    mlp_scores = measure_mlp_importance(model, tokenizer, train_raw, fmt_cfg, args)

    # ── Measure Attn importance ──────────────────────────────────────────────
    print("\n[4/6] Measuring Attention head importance...")
    attn_scores = measure_attn_importance(model, tokenizer, train_raw, fmt_cfg, args)

    # ── Compute pruning plans ────────────────────────────────────────────────
    print("\n[5/6] Computing pruning plans...")

    # MLP: gaussian_3q layer budgets + MAV neuron selection
    mlp_layer_budgets = get_layer_budget_position(
        method="gaussian_3q",
        n_layers=num_layers,
        global_drop_pct=args.mlp_drop_pct,
        min_keep_ratio=args.min_keep_ratio,
        max_layer_drop=100.0,
    )
    mlp_keep_indices = apply_position_keep(
        mlp_scores, mlp_layer_budgets, min_keep_ratio=args.min_keep_ratio
    )

    # Attn: per-layer, keep highest-importance KV groups
    attn_keep_groups = {}
    for li in range(num_layers):
        s = attn_scores[li]  # [num_kv_heads]
        n_keep = num_kv_heads - n_remove_kv
        keep = sorted(np.argsort(s)[::-1][:n_keep].tolist())
        attn_keep_groups[li] = keep

    # Print plan summary
    mlp_actual_drops = [(1 - len(mlp_keep_indices[li]) / model.config.intermediate_size) * 100
                        for li in range(num_layers)]
    print(f"\n  MLP plan  - mean actual drop: {np.mean(mlp_actual_drops):.1f}%")
    print(f"  Attn plan - keep {num_kv_heads - n_remove_kv}/{num_kv_heads} KV groups per layer")

    # ── Save per-layer pruning data (for visualization) ───────────────────────
    attn_actual_drop_pct = n_remove_kv / num_kv_heads * 100.0
    joint_layer_data = {
        "intermediate_size": model.config.intermediate_size,
        "num_kv_heads":      num_kv_heads,
        "num_layers":        num_layers,
        "mlp_drop_pct":      args.mlp_drop_pct,
        "attn_drop_pct":     attn_drop_pct,
        "attn_strategy":     args.attn_strategy,
        "n_remove_kv":       n_remove_kv,
        "layers": {
            str(li): {
                "mlp_keep_count":   len(mlp_keep_indices[li]),
                "mlp_drop_pct":     float(mlp_actual_drops[li]),
                "attn_keep_groups": attn_keep_groups[li],
                "attn_drop_pct":    float(attn_actual_drop_pct),
            }
            for li in range(num_layers)
        },
    }
    with open(os.path.join(args.output_dir, "joint_layer_data.json"), "w") as f:
        json.dump(joint_layer_data, f, indent=2)

    # ── Apply pruning ─────────────────────────────────────────────────────────
    device = torch.device(args.device)
    model.to(device)

    total_mlp_before = total_mlp_after = 0
    total_attn_before = total_attn_after = 0

    H      = model.config.hidden_size
    I_orig = model.config.intermediate_size
    num_q_orig  = model.config.num_attention_heads
    num_kv_orig = model.config.num_key_value_heads
    hd     = H // num_q_orig

    for li, layer in enumerate(model.model.layers):
        # MLP
        total_mlp_before += 3 * I_orig * H
        prune_mlp_layer(layer.mlp, mlp_keep_indices[li], device)
        I_new = len(mlp_keep_indices[li])
        total_mlp_after += 3 * I_new * H

        # Attn
        total_attn_before += (num_q_orig + num_kv_orig * 2) * hd * H + num_q_orig * hd * H
        prune_attn_layer(layer.self_attn, attn_keep_groups[li], device,
                         num_q=num_q_orig, num_kv=num_kv_orig, head_dim=hd)
        n_kv_new = num_kv_heads - n_remove_kv
        n_q_new  = n_kv_new * group_sz
        total_attn_after += (n_q_new + n_kv_new * 2) * hd * H + n_q_new * hd * H

    # Update model config for saving
    new_num_q  = (num_kv_heads - n_remove_kv) * group_sz
    new_num_kv = num_kv_heads - n_remove_kv
    model.config.num_attention_heads   = new_num_q
    model.config.num_key_value_heads   = new_num_kv

    # MLP per-layer sizes → train_full_mc.py의 _load_model_adaptive 에서 참조
    # activation_prune.py 와 동일한 방식으로 저장
    kept_sizes = [len(mlp_keep_indices[li]) for li in range(num_layers)]
    if len(set(kept_sizes)) == 1:
        model.config.intermediate_size = kept_sizes[0]
    else:
        model.config.mlp_intermediate_sizes = kept_sizes

    emb_params = model.config.vocab_size * model.config.hidden_size
    total_before = total_mlp_before + total_attn_before + emb_params
    total_after  = total_mlp_after  + total_attn_after  + emb_params

    print(f"\n  Parameter summary (bf16):")
    print(f"    MLP:   {total_mlp_before/1e6:.1f}M → {total_mlp_after/1e6:.1f}M "
          f"(-{100*(1-total_mlp_after/total_mlp_before):.1f}%)")
    print(f"    Attn:  {total_attn_before/1e6:.1f}M → {total_attn_after/1e6:.1f}M "
          f"(-{100*(1-total_attn_after/total_attn_before):.1f}%)")
    print(f"    Total: {total_before/1e6:.1f}M → {total_after/1e6:.1f}M "
          f"(-{100*(1-total_after/total_before):.1f}%)")

    # ── Save pruned model ─────────────────────────────────────────────────────
    pruned_model_dir = os.path.join(args.output_dir, "pruned_model")
    os.makedirs(pruned_model_dir, exist_ok=True)
    model.save_pretrained(pruned_model_dir)
    tokenizer.save_pretrained(pruned_model_dir)
    print(f"\n  Saved pruned model → {pruned_model_dir}")

    # ── Evaluate pruned model ─────────────────────────────────────────────────
    print("\n[6/6] Evaluating pruned model (before recovery)...")
    pruned_acc = evaluate(model, tokenizer, eval_raw, fmt_cfg, args,
                          limit=args.eval_samples)
    print(f"  Pruned accuracy: {pruned_acc*100:.1f}%  "
          f"(Δ={pruned_acc*100 - base_acc*100:+.1f}%)")

    # ── Save report ───────────────────────────────────────────────────────────
    report = {
        "dataset":            args.dataset,
        "mlp_drop_pct":       args.mlp_drop_pct,
        "attn_strategy":      args.attn_strategy,
        "attn_drop_pct":      attn_drop_pct,
        "n_remove_kv_groups": n_remove_kv,
        "new_num_q_heads":    new_num_q,
        "new_num_kv_heads":   new_num_kv,
        "mlp_actual_drop_pct": float(np.mean(mlp_actual_drops)),
        "params_before_M":    round(total_before / 1e6, 2),
        "params_after_M":     round(total_after  / 1e6, 2),
        "total_compression_pct": round(100 * (1 - total_after / total_before), 2),
        "base_accuracy":      round(base_acc * 100, 2),
        "pruned_accuracy":    round(pruned_acc * 100, 2),
    }
    with open(os.path.join(args.output_dir, "prune_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n  Report saved → {args.output_dir}/prune_report.json")
    print(f"\n{'='*60}")
    print(f"  Done. Total compression: {report['total_compression_pct']}%")
    print(f"  Pruned model: {pruned_model_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
