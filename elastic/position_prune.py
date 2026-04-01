"""
position_prune.py — Position-based layer budget shapes for MLP width pruning

D1 (layer budget): position-curve or gradient-sensitivity based
D2 (neuron selection): MAV-based (always keep highest-MAV neurons)

Methods
───────
  sigmoid_mono  : monotone sigmoid, drop increases early → late
  gaussian_end  : Gaussian peak at L13–14 (mu≈0.87)
  gaussian_3q   : Gaussian peak at L11–12 (mu≈0.73)
  gaussian_mid  : Gaussian peak at L7–8   (mu≈0.50)
  step_late     : flat low for L0–7, flat high for L8–15
  pos_grad      : gradient sensitivity per layer as D1 signal (backward pass)

All position methods protect early layers and focus drop budget on mid/late layers.
"""

import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "train"))

POSITION_METHODS = [
    "sigmoid_mono",
    "gaussian_end",
    "gaussian_3q",
    "gaussian_mid",
    "step_late",
    "pos_grad",
]


# ── internal helpers ──────────────────────────────────────────────────────────

def _normalize_weights(raw_weights):
    """Normalize list so mean = 1.0."""
    avg = sum(raw_weights) / len(raw_weights)
    if avg == 0:
        return [1.0] * len(raw_weights)
    return [w / avg for w in raw_weights]


def _weights_to_keep_ratios(norm_weights, global_drop_pct, min_keep_ratio=0.10,
                             max_layer_drop=90.0):
    """
    Per-layer keep ratios from normalized drop weights.
    keep_ratio[l] = max(1 - global_drop_pct * w[l] / 100, min_keep_ratio)

    max_layer_drop: 단일 레이어 최대 drop 비율.
                    기본값 90.0 → 기존 동작 그대로.
                    --target_actual_compression 사용 시 100.0 으로 설정됨.
    """
    keep_ratios = {}
    for li, w in enumerate(norm_weights):
        layer_drop = min(global_drop_pct * w, max_layer_drop)
        keep_ratios[li] = max(1.0 - layer_drop / 100.0, min_keep_ratio)
    return keep_ratios


# ── position curves ───────────────────────────────────────────────────────────

def _budget_sigmoid_mono(n_layers, global_drop_pct, min_keep_ratio=0.10,
                          max_layer_drop=90.0, k=4.0, mu=0.5):
    """
    S1: Monotone sigmoid  w(l) = sigmoid(k*(l/(n-1) - mu))
    Drop increases smoothly from early to late layers.
    k=4 gives soft transition; mu=0.5 centres the inflection at the midpoint.
    """
    raw = []
    for li in range(n_layers):
        x = li / max(n_layers - 1, 1)
        raw.append(1.0 / (1.0 + np.exp(-k * (x - mu))))
    norm = _normalize_weights(raw)
    return _weights_to_keep_ratios(norm, global_drop_pct, min_keep_ratio, max_layer_drop)


def _budget_gaussian(n_layers, global_drop_pct, mu, sigma=0.20,
                     floor=0.10, min_keep_ratio=0.10, max_layer_drop=90.0):
    """
    Gaussian bump  w(l) = exp(-((l/(n-1) - mu)²) / (2σ²))
    Layers distant from mu get the floor weight (some drop even far from peak).
    sigma=0.20 → FWHM ≈ 5–6 layers for n=16.
    """
    raw = []
    for li in range(n_layers):
        x = li / max(n_layers - 1, 1)
        w = np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))
        raw.append(max(float(w), floor))
    norm = _normalize_weights(raw)
    return _weights_to_keep_ratios(norm, global_drop_pct, min_keep_ratio, max_layer_drop)


def _budget_step_late(n_layers, global_drop_pct, step_at=0.5,
                      w_early=0.15, w_late=1.85, min_keep_ratio=0.10,
                      max_layer_drop=90.0):
    """
    S5: Step function — early half protected, late half gets heavy drop.
    w_early + w_late must sum so that mean ≈ 1 after normalisation.
    Default: early=0.15, late=1.85 → 기존 동작 유지 (앞쪽 레이어 강하게 보호).
    --target_actual_compression 사용 시 w_early=0.50, max_layer_drop=100.0 으로 호출됨.
    """
    raw = []
    for li in range(n_layers):
        x = li / max(n_layers - 1, 1)
        raw.append(w_early if x < step_at else w_late)
    norm = _normalize_weights(raw)
    return _weights_to_keep_ratios(norm, global_drop_pct, min_keep_ratio, max_layer_drop)


def get_layer_budget_position(method, n_layers, global_drop_pct, min_keep_ratio=0.10,
                               max_layer_drop=90.0, step_w_early=0.15):
    """
    Dispatcher: position method name → {layer_idx: keep_ratio}.
    Does NOT handle pos_grad (requires backward pass separately).

    max_layer_drop : 단일 레이어 최대 drop 상한.
                     기본 90.0 → 기존 동작 그대로.
                     --target_actual_compression 사용 시 100.0 으로 전달.
    step_w_early   : step_late 전용. 앞 레이어 drop 가중치.
                     기본 0.15 → 기존 동작 그대로.
                     --target_actual_compression 사용 시 0.50 으로 전달.
    """
    if method == "sigmoid_mono":
        ratios = _budget_sigmoid_mono(n_layers, global_drop_pct, min_keep_ratio, max_layer_drop)
    elif method == "gaussian_end":
        ratios = _budget_gaussian(n_layers, global_drop_pct, mu=0.87, sigma=0.20,
                                  min_keep_ratio=min_keep_ratio, max_layer_drop=max_layer_drop)
    elif method == "gaussian_3q":
        ratios = _budget_gaussian(n_layers, global_drop_pct, mu=0.73, sigma=0.20,
                                  min_keep_ratio=min_keep_ratio, max_layer_drop=max_layer_drop)
    elif method == "gaussian_mid":
        ratios = _budget_gaussian(n_layers, global_drop_pct, mu=0.50, sigma=0.20,
                                  min_keep_ratio=min_keep_ratio, max_layer_drop=max_layer_drop)
    elif method == "step_late":
        w_late = 2.0 - step_w_early  # mean=1.0 유지 (n_early=n_late 가정)
        ratios = _budget_step_late(n_layers, global_drop_pct,
                                   w_early=step_w_early, w_late=w_late,
                                   min_keep_ratio=min_keep_ratio, max_layer_drop=max_layer_drop)
    else:
        raise ValueError(f"Unknown position method (no grad): {method!r}")

    # print summary
    print(f"\n  [position:{method}] Layer keep ratios:")
    for li in sorted(ratios):
        kr = ratios[li]
        drop = (1 - kr) * 100
        print(f"    L{li:2d}: keep={kr:.3f}  drop={drop:.1f}%")
    actual_mean_drop = np.mean([(1 - ratios[li]) * 100 for li in ratios])
    print(f"    mean drop: {actual_mean_drop:.1f}%  (target: {global_drop_pct:.1f}%)")
    return ratios


def find_nominal_for_target_compression(method, n_layers, target_actual_drop_pct,
                                         min_keep_ratio=0.01, max_layer_drop=100.0,
                                         step_w_early=0.50,
                                         tol=0.2, max_iter=60):
    """
    Binary search: target_actual_drop_pct 를 실제로 달성하는 nominal global_drop_pct 탐색.
    --target_actual_compression 모드 전용으로 호출됨.

    Args:
        method            : position method 이름 (pos_grad 제외)
        n_layers          : 모델 레이어 수
        target_actual_drop_pct : 원하는 실제 평균 drop % (예: 60.0)
        min_keep_ratio    : 레이어당 최소 유지 비율 (기본 0.01)
        max_layer_drop    : 단일 레이어 최대 drop % (기본 100.0)
        step_w_early      : step_late 앞 레이어 drop 가중치 (기본 0.50)
        tol               : 허용 오차 % (기본 0.2)
        max_iter          : 최대 반복 횟수

    Returns:
        nominal_drop_pct (float), actual_drop_pct (float)
    """
    def _get_actual(nominal):
        ratios = get_layer_budget_position(
            method, n_layers, nominal,
            min_keep_ratio=min_keep_ratio,
            max_layer_drop=max_layer_drop,
            step_w_early=step_w_early,
        )
        return np.mean([(1 - ratios[li]) * 100 for li in ratios])

    lo, hi = 0.1, 1000.0
    nominal = target_actual_drop_pct  # 초기값
    for _ in range(max_iter):
        nominal = (lo + hi) / 2.0
        actual = _get_actual(nominal)
        if abs(actual - target_actual_drop_pct) <= tol:
            break
        if actual < target_actual_drop_pct:
            lo = nominal
        else:
            hi = nominal

    actual = _get_actual(nominal)
    return nominal, actual


# ── gradient sensitivity ──────────────────────────────────────────────────────

def measure_gradient_sensitivity(model, tokenizer, dataset, fmt_cfg, args):
    """
    Measure |∂L/∂down_proj_input| per layer (Taylor criterion).

    For each sample, compute cross-entropy loss on the gold answer token and
    backprop; accumulate the mean absolute gradient at each layer's down_proj
    input activation.

    Returns: {layer_idx: float}  — mean |grad| magnitude per layer
    """
    device = torch.device(args.device)
    model  = model.to(device)

    num_layers = len(model.model.layers)
    grad_accum = {i: 0.0 for i in range(num_layers)}
    count      = 0

    options    = fmt_cfg["options"]
    option_ids = {
        o: tokenizer(f" {o}", add_special_tokens=False).input_ids[-1]
        for o in options
    }

    print(f"  Measuring gradient sensitivity ({args.n_samples} samples)...")

    for doc in dataset:
        if count >= args.n_samples:
            break

        prompt      = fmt_cfg["format"](doc)
        gold_option = fmt_cfg["gold"](doc)
        gold_id     = option_ids.get(gold_option)
        if gold_id is None:
            continue

        inputs = tokenizer(
            prompt, return_tensors="pt",
            truncation=True, max_length=args.max_length,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Forward hooks: capture down_proj input tensors and register_hook on them
        captured_acts = {}
        fwd_handles   = []

        def _make_fwd(li):
            def _fwd(module, inp, out):
                act = inp[0]           # [B, T, intermediate]
                act.retain_grad()
                captured_acts[li] = act
            return _fwd

        for i, layer in enumerate(model.model.layers):
            h = layer.mlp.down_proj.register_forward_hook(_make_fwd(i))
            fwd_handles.append(h)

        model.zero_grad()
        with torch.enable_grad():
            logits = model(**inputs).logits[0, -1, :]     # [vocab]
            loss   = -torch.log_softmax(logits, dim=-1)[gold_id]
            loss.backward()

        for h in fwd_handles:
            h.remove()

        for li, act in captured_acts.items():
            if act.grad is not None:
                grad_accum[li] += act.grad.detach().float().abs().mean().item()

        count += 1
        if count % 50 == 0:
            print(f"  [{count}/{args.n_samples}] grad samples", flush=True)

    grad_sensitivity = {li: grad_accum[li] / max(count, 1)
                        for li in range(num_layers)}

    print(f"  Gradient sensitivity across {num_layers} layers ({count} samples):")
    for li in sorted(grad_sensitivity):
        print(f"    L{li:2d}: mean|grad|={grad_sensitivity[li]:.6f}")
    return grad_sensitivity


def get_layer_budget_from_gradient(grad_sensitivity, global_drop_pct,
                                    min_keep_ratio=0.10):
    """
    Convert gradient sensitivity → per-layer keep ratios.

    High gradient sensitivity → layer is more impactful → give it LESS drop.
    This inverts the signal: low-sensitivity layers receive larger drop budget.
    """
    vals  = list(grad_sensitivity.values())
    v_min = min(vals)
    v_max = max(vals)
    v_rng = v_max - v_min if v_max > v_min else 1.0

    # high sensitivity → norm≈1 → w≈0.3 (low drop)
    # low  sensitivity → norm≈0 → w≈3.0 (high drop)
    raw = []
    for li in sorted(grad_sensitivity):
        norm = (grad_sensitivity[li] - v_min) / v_rng  # [0, 1]
        w    = 0.3 + 2.7 * (1.0 - norm)               # invert
        raw.append((li, w))

    avg_w = sum(w for _, w in raw) / len(raw)
    norm_raw = [(li, w / avg_w) for li, w in raw]

    keep_ratios = {}
    print(f"\n  [pos_grad] Layer budgets from gradient sensitivity:")
    for li, w in norm_raw:
        layer_drop = min(global_drop_pct * w, 90.0)
        kr = max(1.0 - layer_drop / 100.0, min_keep_ratio)
        keep_ratios[li] = kr
        print(f"    L{li:2d}: |grad|={grad_sensitivity[li]:.6f}  "
              f"weight={w:.3f}  drop={layer_drop:.1f}%  keep={kr:.3f}")
    actual_mean = np.mean([(1 - keep_ratios[li]) * 100 for li in keep_ratios])
    print(f"    mean drop: {actual_mean:.1f}%  (target: {global_drop_pct:.1f}%)")
    return keep_ratios


# ── apply D2: MAV-based neuron selection within budget ───────────────────────

def apply_position_keep(scores, layer_keep_ratios, min_keep_ratio=0.10):
    """
    Given per-layer keep ratios (D1) and MAV scores (D2),
    select the top-MAV neurons within each layer's budget.

    Returns: {layer_idx: [sorted keep indices]}
    """
    layer_keep = {}
    for li, s in scores.items():
        kr     = layer_keep_ratios.get(li, 1.0 - min_keep_ratio)
        n_keep = max(
            max(1, int(len(s) * min_keep_ratio)),
            int(len(s) * kr),
        )
        # D2: keep highest-MAV neurons
        keep_idx = np.argsort(s)[::-1][:n_keep].tolist()
        layer_keep[li] = sorted(keep_idx)
    return layer_keep
