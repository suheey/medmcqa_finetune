"""
train_reg_prune_v2.py — train_reg_prune.py + 10가지 전략 flag

[Recovery 개선]
  --plateau_epochs N      : recovery 전 N epoch 동안 reg ON, prune OFF (기본 0)
  --recovery_lr_ratio R   : recovery 시작 시 LR = initial_lr × R로 리셋 (기본 0=비활성)
  --rescale_at_recovery   : recovery 시작 시 surviving weights를 1/(1-drop) 스케일업
  --reg_taper_epochs N    : recovery 첫 N epoch 동안 λ 선형 감소→0 (기본 0=비활성)

[Pruning schedule]
  --prune_schedule S      : linear(기본) | concave (앞쪽 집중)
  --lambda_warmup         : prune phase동안 λ를 0→λ_target으로 선형 증가

[Soft / Natural Pruning — soft_mode]
  --soft_mode none        : 기존 방식 hard prune (기본)
  --soft_mode soft_steps  : 뉴런을 N step에 걸쳐 선형 감쇠 후 hard prune
    --soft_prune_steps N  : fade-out 스텝 수 (기본 50)
  --soft_mode score_temp  : sigmoid soft gate, recovery 시작 시만 hard prune
    --score_temp T        : sigmoid temperature (기본 0.05)
  --soft_mode ema_gate    : EMA score를 그대로 soft_mask로 사용 (스케줄 없음)
    --ema_gate_thresh T   : recovery 시작 시 hard prune 기준 (기본 0.05)
  --soft_mode natural     : score가 연속 N회 하위 X%이면 자동 hard prune
    --natural_patience N  : 연속 저점 횟수 (기본 20)
    --natural_low_pct P   : 하위 P%를 저점으로 정의 (기본 20.0)
  --check_interval N      : soft/natural 모드 체크 주기 (기본 20)

  모든 flag는 기본값이 기존 동작과 동일하므로, 하나씩 켜가며 실험 가능.

Usage (기존과 동일):
  torchrun --nproc_per_node=4 train/train_reg_prune_v2.py \\
    --dataset piqa --method B --lambda_l1 5e-3 \\
    --scoring_method layer_norm --scan_method scan2 \\
    --prune_target_ratio 0.5 \\
    --plateau_epochs 1          # 전략 1만 켬
"""

import csv
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist

from transformers import (
    AutoModelForCausalLM, AutoTokenizer, HfArgumentParser,
    Trainer, TrainerCallback, TrainingArguments,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from train_mc import (
    FORMAT_FN, DATASET_FIELDS, OPTION_MAP_4, OPTION_MAP_5,
    load_mc_dataset, preprocess, collate_fn,
)
from layer_scan import collect_scan_batches, scan_layer_drop_costs, ScanBasedPruner


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Arguments
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class RegPruneArguments:
    # ── 기본 (v1과 동일) ──────────────────────────────────────────────────────
    dataset: str = field(default="medmcqa")
    model_name_or_path: str = field(default="models/Llama-3.2-1B")
    log_dir: str = field(default="logs/reg_prune_v2/run")
    method: str = field(default="A")
    recovery_epochs: int = field(default=3)
    prune_start_epoch: int = field(default=4)
    lambda_l1: float = field(default=1e-4)
    prune_target_ratio: float = field(default=0.5)
    prune_interval_steps: int = field(default=100)
    ema_alpha: float = field(default=0.9)
    scoring_method: str = field(default="act")
    scan_method: str = field(default="none")
    scan_n_batches: int = field(default=8)
    scan3_fraction: float = field(default=0.15)
    log_interval_steps: int = field(default=5)
    n_eval_samples: int = field(default=400)
    max_length: int = field(default=512)

    # ── S1: Plateau epoch ──────────────────────────────────────────────────────
    plateau_epochs: int = field(default=0,
        metadata={"help": "recovery 전 N epoch: reg ON, prune OFF (0=비활성)"})

    # ── S2: Recovery LR reset ──────────────────────────────────────────────────
    recovery_lr_ratio: float = field(default=0.0,
        metadata={"help": "recovery 시작 시 LR = initial_lr × ratio (0=비활성)"})

    # ── S3: Weight rescaling ───────────────────────────────────────────────────
    rescale_at_recovery: bool = field(default=False,
        metadata={"help": "recovery 시작 시 surviving weights를 1/(1-drop)으로 스케일업"})

    # ── S4: Lambda taper ───────────────────────────────────────────────────────
    reg_taper_epochs: float = field(default=0.0,
        metadata={"help": "recovery 첫 N epoch동안 λ 선형 감소→0 (0=비활성)"})

    # ── S5: Pruning schedule ───────────────────────────────────────────────────
    prune_schedule: str = field(default="linear",
        metadata={"help": "linear | concave (앞쪽 집중, 뒤쪽 안정화)"})

    # ── S6: Lambda warmup ──────────────────────────────────────────────────────
    lambda_warmup: bool = field(default=False,
        metadata={"help": "prune phase동안 λ를 0→λ_target으로 선형 증가"})

    # ── S7-S10: Soft / Natural pruning ────────────────────────────────────────
    soft_mode: str = field(default="none",
        metadata={"help": "none | soft_steps | score_temp | ema_gate | natural"})
    soft_prune_steps: int = field(default=50,
        metadata={"help": "(soft_steps) 뉴런 fade-out 스텝 수"})
    score_temp: float = field(default=0.05,
        metadata={"help": "(score_temp) sigmoid soft gate temperature"})
    ema_gate_thresh: float = field(default=0.05,
        metadata={"help": "(ema_gate) recovery 시작 시 hard prune 기준값"})
    natural_patience: int = field(default=20,
        metadata={"help": "(natural) 연속 저점 횟수 초과 시 prune"})
    natural_low_pct: float = field(default=20.0,
        metadata={"help": "(natural) 하위 P%를 저점으로 정의"})
    check_interval: int = field(default=20,
        metadata={"help": "(score_temp/ema_gate/natural) 체크 주기 (steps)"})


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CaptureWrappedMLP — soft_mask 추가 (v1 + float soft_mask buffer)
# ═══════════════════════════════════════════════════════════════════════════════

class CaptureWrappedMLP(nn.Module):
    def __init__(self, original_mlp, layer_idx, use_grad_scoring=False):
        super().__init__()
        self.gate_proj = original_mlp.gate_proj
        self.up_proj   = original_mlp.up_proj
        self.down_proj = original_mlp.down_proj
        self.act_fn    = original_mlp.act_fn
        self.layer_idx = layer_idx
        self.use_grad_scoring = use_grad_scoring
        d = self.gate_proj.out_features
        self.register_buffer("prune_mask", torch.ones(d, dtype=torch.bool))
        # soft_mask: float [0,1] — soft pruning 모드에서 사용, 기본은 모두 1.0
        self.register_buffer("soft_mask",  torch.ones(d, dtype=torch.float32))
        self._z_for_reg:   Optional[torch.Tensor] = None
        self._z_abs_mean:  Optional[torch.Tensor] = None
        self._gz_abs_mean: Optional[torch.Tensor] = None

    @property
    def intermediate_size(self): return self.gate_proj.out_features

    @property
    def n_active(self): return int(self.prune_mask.sum().item())

    def forward(self, x):
        gate = self.act_fn(self.gate_proj(x))
        up   = self.up_proj(x)
        z    = gate * up
        self._z_for_reg = z
        with torch.no_grad():
            self._z_abs_mean = z.detach().float().abs().mean(dim=(0, 1))
        if self.use_grad_scoring:
            z_det = z.detach()
            def _hook(grad, _z=z_det):
                with torch.no_grad():
                    self._gz_abs_mean = (grad.float() * _z.float()).abs().mean(dim=(0, 1))
            z.register_hook(_hook)
        # prune_mask × soft_mask 동시 적용
        combined = self.prune_mask.to(z.dtype) * self.soft_mask.to(z.dtype)
        if not (combined == 1.0).all():
            z = z * combined
        return self.down_proj(z)


def inject_capture_mlps(model, use_grad_scoring=False):
    for i, layer in enumerate(model.model.layers):
        layer.mlp = CaptureWrappedMLP(layer.mlp, i, use_grad_scoring)
    print(f"[RegPruneV2] MLP 주입 완료 ({len(model.model.layers)} layers)")


def get_base_model(model):
    return model.module if hasattr(model, "module") else model


# ═══════════════════════════════════════════════════════════════════════════════
# 3. NeuronEMATracker (v1과 동일)
# ═══════════════════════════════════════════════════════════════════════════════

class NeuronEMATracker:
    def __init__(self, model, alpha=0.9, scoring_method="act"):
        self.alpha = alpha
        self.scoring_method = scoring_method
        base = get_base_model(model)
        self.scores: Dict[int, torch.Tensor] = {}
        self.initialized: Dict[int, bool] = {}
        for i, layer in enumerate(base.model.layers):
            if isinstance(layer.mlp, CaptureWrappedMLP):
                self.scores[i] = torch.zeros(layer.mlp.intermediate_size)
                self.initialized[i] = False

    def update(self, model):
        use_grad = self.scoring_method in ("grad_act", "grad_act_layer_norm")
        base = get_base_model(model)
        for i, layer in enumerate(base.model.layers):
            mlp = layer.mlp
            if not isinstance(mlp, CaptureWrappedMLP): continue
            z = mlp._gz_abs_mean if use_grad else mlp._z_abs_mean
            if z is None: continue
            z = z.cpu()
            if not self.initialized[i]:
                self.scores[i] = z.clone(); self.initialized[i] = True
            else:
                self.scores[i] = self.alpha * self.scores[i] + (1 - self.alpha) * z

    def get_scores(self, i): return self.scores[i]

    def total_active(self, model):
        return sum(l.mlp.n_active for l in get_base_model(model).model.layers
                   if isinstance(l.mlp, CaptureWrappedMLP))

    def total_neurons(self, model):
        return sum(l.mlp.intermediate_size for l in get_base_model(model).model.layers
                   if isinstance(l.mlp, CaptureWrappedMLP))


# ═══════════════════════════════════════════════════════════════════════════════
# 4. NeuronPruner (v1과 동일)
# ═══════════════════════════════════════════════════════════════════════════════

class NeuronPruner:
    def _zero_weights(self, mlp, idx_tensor):
        with torch.no_grad():
            mlp.gate_proj.weight.data[idx_tensor, :] = 0.0
            mlp.up_proj.weight.data[idx_tensor, :]   = 0.0
            mlp.down_proj.weight.data[:, idx_tensor] = 0.0
            if mlp.gate_proj.bias is not None: mlp.gate_proj.bias.data[idx_tensor] = 0.0
            if mlp.up_proj.bias is not None:   mlp.up_proj.bias.data[idx_tensor]   = 0.0
            if mlp.down_proj.bias is not None: mlp.down_proj.bias.data[idx_tensor] = 0.0
            mlp.soft_mask[idx_tensor] = 0.0  # soft_mask도 0으로

    def prune(self, model, tracker, target_n_remove, step):
        base = get_base_model(model)
        use_layer_norm = tracker.scoring_method in ("layer_norm", "grad_act_layer_norm")
        all_scores = []
        for i, layer in enumerate(base.model.layers):
            mlp = layer.mlp
            if not isinstance(mlp, CaptureWrappedMLP): continue
            scores = tracker.get_scores(i)
            active = mlp.prune_mask.nonzero(as_tuple=True)[0].cpu()
            if use_layer_norm and len(active) > 0:
                sc = scores[active]; lm = sc.mean().clamp(min=1e-8)
                norm = scores / lm
            else:
                norm = scores
            for idx in active:
                all_scores.append((i, idx.item(), norm[idx].item()))
        all_scores.sort(key=lambda x: x[2])
        to_prune = all_scores[:target_n_remove]
        by_layer: Dict[int, list] = {}
        for li, ni, sc in to_prune:
            by_layer.setdefault(li, []).append((ni, sc))
        events = []
        for li, neuron_list in by_layer.items():
            mlp = base.model.layers[li].mlp
            indices = [n[0] for n in neuron_list]
            scores  = [n[1] for n in neuron_list]
            n_before = mlp.n_active
            idx_t = torch.tensor(indices, dtype=torch.long)
            mlp.prune_mask[idx_t] = False
            self._zero_weights(mlp, idx_t)
            events.append({
                "layer": li, "n_pruned": len(indices),
                "n_active_before": n_before, "n_active_after": mlp.n_active,
                "n_total": mlp.intermediate_size,
                "neuron_indices": indices, "neuron_scores": scores,
                "scores_min": float(min(scores)), "scores_max": float(max(scores)),
                "scores_mean": float(np.mean(scores)),
                "scores_std": float(np.std(scores)) if len(scores) > 1 else 0.0,
                "ranks_in_layer": [], "ranks_global": [],
            })
        return events

    def prune_layer(self, model, tracker, layer_idx, target_n_remove, step):
        base = get_base_model(model)
        mlp = base.model.layers[layer_idx].mlp
        if not isinstance(mlp, CaptureWrappedMLP): return []
        active = mlp.prune_mask.nonzero(as_tuple=True)[0].cpu().tolist()
        if not active: return []
        target_n_remove = min(target_n_remove, len(active))
        scores = tracker.get_scores(layer_idx)
        to_remove = sorted(active, key=lambda ni: scores[ni].item())[:target_n_remove]
        scores_removed = [scores[ni].item() for ni in to_remove]
        n_before = mlp.n_active
        idx_t = torch.tensor(to_remove, dtype=torch.long)
        mlp.prune_mask[idx_t] = False
        self._zero_weights(mlp, idx_t)
        return [{"layer": layer_idx, "n_pruned": len(to_remove),
                 "n_active_before": n_before, "n_active_after": mlp.n_active,
                 "n_total": mlp.intermediate_size,
                 "neuron_indices": to_remove, "neuron_scores": scores_removed,
                 "scores_min": float(min(scores_removed)), "scores_max": float(max(scores_removed)),
                 "scores_mean": float(np.mean(scores_removed)),
                 "scores_std": float(np.std(scores_removed)) if len(scores_removed) > 1 else 0.0,
                 "ranks_in_layer": [], "ranks_global": []}]


# ═══════════════════════════════════════════════════════════════════════════════
# 5. SoftPruneManager — S7/S8/S9/S10 구현
# ═══════════════════════════════════════════════════════════════════════════════

class SoftPruneManager:
    """
    soft_mode별 로직:
      soft_steps : hard prune 이벤트 발생 후 뉴런을 N step에 걸쳐 선형 감쇠
      score_temp : check_interval마다 sigmoid gate 업데이트, recovery 시작 시 hard prune
      ema_gate   : check_interval마다 EMA score → soft_mask, recovery 시작 시 hard prune
      natural    : 연속 저점 횟수 >= patience 이면 자동 hard prune (no interval)
    """

    def __init__(self, mode, scoring_method, prune_target_ratio,
                 soft_prune_steps=50, score_temp=0.05, ema_gate_thresh=0.05,
                 natural_patience=20, natural_low_pct=20.0, check_interval=20,
                 target_n_remove=0):
        self.mode = mode
        self.scoring_method = scoring_method
        self.prune_target_ratio = prune_target_ratio
        self.soft_prune_steps = soft_prune_steps
        self.score_temp = score_temp
        self.ema_gate_thresh = ema_gate_thresh
        self.natural_patience = natural_patience
        self.natural_low_pct = natural_low_pct
        self.check_interval = check_interval
        self.target_n_remove = target_n_remove

        # soft_steps: {layer_idx: {neuron_idx: remaining_steps}}
        self._fading: Dict[int, Dict[int, int]] = {}
        # natural: {layer_idx: {neuron_idx: low_count}}
        self._low_count: Dict[int, Dict[int, int]] = {}
        self._natural_removed = 0

    def use_layer_norm(self):
        return self.scoring_method in ("layer_norm", "grad_act_layer_norm")

    def _get_norm_scores(self, tracker, layer_idx, active_indices):
        scores = tracker.get_scores(layer_idx)
        if self.use_layer_norm() and len(active_indices) > 0:
            sc = scores[active_indices]
            lm = sc.mean().clamp(min=1e-8)
            return scores / lm
        return scores

    # ── soft_steps: 이벤트 발생 시 hard prune 대신 fading 등록 ───────────────
    def register_fading(self, layer_idx: int, neuron_indices: List[int]):
        """NeuronPruner.prune() 결과를 가로채 fading으로 전환."""
        if layer_idx not in self._fading:
            self._fading[layer_idx] = {}
        for ni in neuron_indices:
            self._fading[layer_idx][ni] = self.soft_prune_steps

    def tick_fading(self, model) -> List[dict]:
        """매 step 호출: fading 뉴런 soft_mask 감소, 완료 시 hard prune."""
        if not self._fading: return []
        base = get_base_model(model)
        events = []
        for li, fade_dict in list(self._fading.items()):
            mlp = base.model.layers[li].mlp
            if not isinstance(mlp, CaptureWrappedMLP): continue
            done = []
            for ni, rem in list(fade_dict.items()):
                new_val = max(0.0, rem - 1) / self.soft_prune_steps
                with torch.no_grad():
                    mlp.soft_mask[ni] = new_val
                fade_dict[ni] = rem - 1
                if rem - 1 <= 0:
                    # hard prune
                    idx_t = torch.tensor([ni], dtype=torch.long)
                    mlp.prune_mask[idx_t] = False
                    with torch.no_grad():
                        mlp.gate_proj.weight.data[idx_t, :] = 0.0
                        mlp.up_proj.weight.data[idx_t, :]   = 0.0
                        mlp.down_proj.weight.data[:, idx_t] = 0.0
                        mlp.soft_mask[ni] = 0.0
                    done.append(ni)
                    events.append({"layer": li, "neuron": ni})
            for ni in done:
                del fade_dict[ni]
            if not fade_dict:
                del self._fading[li]
        return events

    # ── score_temp: check_interval마다 sigmoid soft gate ─────────────────────
    def update_score_temp(self, model, tracker, prune_step, total_prune_steps):
        """soft_mask[j] = sigmoid((norm_score[j] - threshold) / temperature)"""
        base = get_base_model(model)
        if not any(tracker.initialized.values()): return

        # 현재 cosine schedule 기준 target percentile
        progress = min(1.0, prune_step / max(1, total_prune_steps))
        current_pct = self.prune_target_ratio * (1 - math.cos(math.pi * progress)) / 2 * 100

        # 전체 active score 수집
        all_scores = []
        for i, layer in enumerate(base.model.layers):
            mlp = layer.mlp
            if not isinstance(mlp, CaptureWrappedMLP): continue
            scores = tracker.get_scores(i)
            active = mlp.prune_mask.nonzero(as_tuple=True)[0].cpu()
            norm = self._get_norm_scores(tracker, i, active)
            for idx in active:
                all_scores.append(norm[idx.item()].item())

        if not all_scores: return
        threshold = float(np.percentile(all_scores, current_pct)) if current_pct > 0 \
                    else min(all_scores) - 1.0

        for i, layer in enumerate(base.model.layers):
            mlp = layer.mlp
            if not isinstance(mlp, CaptureWrappedMLP): continue
            scores = tracker.get_scores(i)
            active = mlp.prune_mask.nonzero(as_tuple=True)[0].cpu()
            norm = self._get_norm_scores(tracker, i, active)
            with torch.no_grad():
                for idx in active:
                    s = norm[idx.item()].item()
                    sm = torch.sigmoid(torch.tensor(
                        (s - threshold) / max(self.score_temp, 1e-8))).item()
                    mlp.soft_mask[idx] = sm

    # ── ema_gate: check_interval마다 score → soft_mask ────────────────────────
    def update_ema_gate(self, model, tracker):
        """soft_mask[j] = active_score[j] / max_active_score_in_layer (per-layer)"""
        base = get_base_model(model)
        if not any(tracker.initialized.values()): return

        for i, layer in enumerate(base.model.layers):
            mlp = layer.mlp
            if not isinstance(mlp, CaptureWrappedMLP): continue
            if not tracker.initialized.get(i, False): continue
            scores = tracker.get_scores(i)
            active = mlp.prune_mask.nonzero(as_tuple=True)[0].cpu()
            if len(active) == 0: continue
            active_scores = scores[active]
            max_s = active_scores.max().clamp(min=1e-8)
            # 정규화: [0, 1] 범위, max score 뉴런 = 1.0
            with torch.no_grad():
                for idx in active:
                    mlp.soft_mask[idx] = (scores[idx] / max_s).clamp(0.0, 1.0)

    # ── ema_gate / score_temp: recovery 시작 시 hard prune ───────────────────
    def hard_prune_soft_masked(self, model, tracker, pruner) -> List[dict]:
        """soft_mask < threshold인 뉴런을 hard prune. recovery 진입 시 호출."""
        base = get_base_model(model)
        all_events = []
        for i, layer in enumerate(base.model.layers):
            mlp = layer.mlp
            if not isinstance(mlp, CaptureWrappedMLP): continue
            active = mlp.prune_mask.nonzero(as_tuple=True)[0].cpu()
            to_prune = [idx.item() for idx in active
                        if mlp.soft_mask[idx].item() < self.ema_gate_thresh]
            if not to_prune: continue
            scores = tracker.get_scores(i)
            scores_removed = [scores[ni].item() for ni in to_prune]
            n_before = mlp.n_active
            idx_t = torch.tensor(to_prune, dtype=torch.long)
            mlp.prune_mask[idx_t] = False
            with torch.no_grad():
                mlp.gate_proj.weight.data[idx_t, :] = 0.0
                mlp.up_proj.weight.data[idx_t, :]   = 0.0
                mlp.down_proj.weight.data[:, idx_t] = 0.0
                mlp.soft_mask[idx_t] = 0.0
            all_events.append({
                "layer": i, "n_pruned": len(to_prune),
                "n_active_before": n_before, "n_active_after": mlp.n_active,
                "n_total": mlp.intermediate_size,
                "neuron_indices": to_prune, "neuron_scores": scores_removed,
                "scores_min": float(min(scores_removed)) if scores_removed else 0.0,
                "scores_max": float(max(scores_removed)) if scores_removed else 0.0,
                "scores_mean": float(np.mean(scores_removed)) if scores_removed else 0.0,
                "scores_std": 0.0, "ranks_in_layer": [], "ranks_global": [],
            })
        return all_events

    # ── natural: check_interval마다 저점 카운트 → patience 초과 시 hard prune ─
    def check_natural(self, model, tracker, pruner, total_removed_so_far) -> List[dict]:
        """bottom natural_low_pct% 에 속한 연속 횟수 >= patience → hard prune."""
        base = get_base_model(model)
        if not any(tracker.initialized.values()): return []
        remaining = self.target_n_remove - total_removed_so_far
        if remaining <= 0: return []

        # 전체 active score 수집 (layer_norm)
        all_scores = []
        for i, layer in enumerate(base.model.layers):
            mlp = layer.mlp
            if not isinstance(mlp, CaptureWrappedMLP): continue
            scores = tracker.get_scores(i)
            active = mlp.prune_mask.nonzero(as_tuple=True)[0].cpu()
            norm = self._get_norm_scores(tracker, i, active)
            for idx in active:
                all_scores.append(norm[idx.item()].item())

        if not all_scores: return []
        low_thresh = float(np.percentile(all_scores, self.natural_low_pct))

        events = []
        for i, layer in enumerate(base.model.layers):
            mlp = layer.mlp
            if not isinstance(mlp, CaptureWrappedMLP): continue
            if i not in self._low_count: self._low_count[i] = {}
            scores = tracker.get_scores(i)
            active = mlp.prune_mask.nonzero(as_tuple=True)[0].cpu()
            norm = self._get_norm_scores(tracker, i, active)

            to_prune = []
            for idx in active:
                ni = idx.item()
                if norm[ni].item() < low_thresh:
                    self._low_count[i][ni] = self._low_count[i].get(ni, 0) + 1
                else:
                    self._low_count[i].pop(ni, None)
                if self._low_count[i].get(ni, 0) >= self.natural_patience:
                    to_prune.append(ni)

            if not to_prune: continue
            # budget cap
            to_prune = to_prune[:max(0, remaining - len(events))]
            if not to_prune: break

            scores_removed = [scores[ni].item() for ni in to_prune]
            n_before = mlp.n_active
            idx_t = torch.tensor(to_prune, dtype=torch.long)
            mlp.prune_mask[idx_t] = False
            with torch.no_grad():
                mlp.gate_proj.weight.data[idx_t, :] = 0.0
                mlp.up_proj.weight.data[idx_t, :]   = 0.0
                mlp.down_proj.weight.data[:, idx_t] = 0.0
                mlp.soft_mask[idx_t] = 0.0
            for ni in to_prune: self._low_count[i].pop(ni, None)

            events.append({
                "layer": i, "n_pruned": len(to_prune),
                "n_active_before": n_before, "n_active_after": mlp.n_active,
                "n_total": mlp.intermediate_size,
                "neuron_indices": to_prune, "neuron_scores": scores_removed,
                "scores_min": float(min(scores_removed)),
                "scores_max": float(max(scores_removed)),
                "scores_mean": float(np.mean(scores_removed)),
                "scores_std": float(np.std(scores_removed)) if len(scores_removed) > 1 else 0.0,
                "ranks_in_layer": [], "ranks_global": [],
            })
        return events


# ═══════════════════════════════════════════════════════════════════════════════
# 6. RegPruneLogger (v1과 동일)
# ═══════════════════════════════════════════════════════════════════════════════

class RegPruneLogger:
    def __init__(self, output_dir):
        from datetime import datetime as _dt
        self._dt = _dt
        self.metrics_dir = Path(output_dir) / "reg_prune_metrics"
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        (self.metrics_dir / "plots").mkdir(exist_ok=True)
        self._prune_event_id = 0

        self._step_f = open(self.metrics_dir / "step_metrics.csv", "w", newline="")
        self._step_w = csv.DictWriter(self._step_f, fieldnames=[
            "step","epoch","phase","timestamp","ce_loss","reg_loss","total_loss",
            "learning_rate","grad_norm","active_neurons","total_neurons","active_ratio",
            "ema_score_mean","ema_score_std","ema_score_min","ema_score_max",
            "total_removed","target_removed","prune_progress",
        ], lineterminator='\n'); self._step_w.writeheader()

        self._lstats_f = open(self.metrics_dir / "layer_stats.csv", "w", newline="")
        self._lstats_w = csv.DictWriter(self._lstats_f, fieldnames=[
            "step","epoch","phase","layer","n_active","n_total","active_ratio",
            "ema_mean","ema_std","ema_min","ema_p10","ema_p25","ema_p75","ema_p90","ema_max",
            "soft_mask_mean","soft_mask_min",
        ], lineterminator='\n'); self._lstats_w.writeheader()

        self._eval_f = open(self.metrics_dir / "eval_metrics.csv", "w", newline="")
        self._eval_w = csv.DictWriter(self._eval_f, fieldnames=[
            "epoch","step","phase","eval_loss","eval_acc",
            "active_neurons","total_neurons","active_ratio",
            "total_removed","target_removed","prune_progress",
        ], lineterminator='\n'); self._eval_w.writeheader()

        self._prune_f = open(self.metrics_dir / "prune_events.csv", "w", newline="")
        self._prune_w = csv.DictWriter(self._prune_f, fieldnames=[
            "prune_event_id","step","epoch","layer","n_pruned",
            "n_active_before","n_active_after","n_total",
            "active_ratio_before","active_ratio_after",
            "score_min","score_mean","score_std","score_max",
            "total_removed_so_far","target_total","prune_progress",
        ], lineterminator='\n'); self._prune_w.writeheader()

        self._dropmap_f = open(self.metrics_dir / "neuron_drop_map.csv", "w", newline="")
        self._dropmap_w = csv.DictWriter(self._dropmap_f, fieldnames=[
            "prune_event_id","step","epoch","layer","neuron_idx",
            "ema_score","n_active_before_in_layer","pct_removed_this_event_in_layer",
        ], lineterminator='\n'); self._dropmap_w.writeheader()

    def _r(self, v, n=8): return round(float(v), n) if v is not None else ""

    def log_step(self, step, epoch, ce_loss, reg_loss, total_loss,
                 lr, grad_norm, active_neurons, total_neurons,
                 ema_mean, ema_std, ema_min, ema_max, phase,
                 total_removed=0, target_removed=0):
        ratio = round(active_neurons/total_neurons, 6) if total_neurons > 0 else 0.0
        prog  = round(total_removed/target_removed, 6) if target_removed > 0 else 0.0
        self._step_w.writerow({
            "step":step,"epoch":round(epoch,4),"phase":phase,
            "timestamp":self._dt.now().strftime("%H:%M:%S"),
            "ce_loss":self._r(ce_loss,6),"reg_loss":self._r(reg_loss,6),
            "total_loss":self._r(total_loss,6),"learning_rate":lr,
            "grad_norm":self._r(grad_norm,6) if grad_norm else "",
            "active_neurons":active_neurons,"total_neurons":total_neurons,
            "active_ratio":ratio,"ema_score_mean":self._r(ema_mean),
            "ema_score_std":self._r(ema_std),"ema_score_min":self._r(ema_min),
            "ema_score_max":self._r(ema_max),"total_removed":total_removed,
            "target_removed":target_removed,"prune_progress":prog,
        }); self._step_f.flush()

    def log_layer_stats(self, step, epoch, layer_data, phase):
        ep = round(epoch, 4)
        for li, n_active, n_total, scores_arr, soft_arr in layer_data:
            ratio = round(n_active/n_total, 6) if n_total > 0 else 0.0
            if scores_arr is not None and len(scores_arr) > 0:
                row = {
                    "ema_mean":self._r(np.mean(scores_arr)),
                    "ema_std":self._r(np.std(scores_arr)),
                    "ema_min":self._r(np.min(scores_arr)),
                    "ema_p10":self._r(np.percentile(scores_arr,10)),
                    "ema_p25":self._r(np.percentile(scores_arr,25)),
                    "ema_p75":self._r(np.percentile(scores_arr,75)),
                    "ema_p90":self._r(np.percentile(scores_arr,90)),
                    "ema_max":self._r(np.max(scores_arr)),
                }
            else:
                row = {k:"" for k in ["ema_mean","ema_std","ema_min",
                                      "ema_p10","ema_p25","ema_p75","ema_p90","ema_max"]}
            row["soft_mask_mean"] = self._r(float(np.mean(soft_arr))) if soft_arr is not None and len(soft_arr)>0 else ""
            row["soft_mask_min"]  = self._r(float(np.min(soft_arr)))  if soft_arr is not None and len(soft_arr)>0 else ""
            self._lstats_w.writerow({"step":step,"epoch":ep,"phase":phase,"layer":li,
                                     "n_active":n_active,"n_total":n_total,"active_ratio":ratio,**row})
        self._lstats_f.flush()

    def log_eval(self, epoch, step, phase, eval_loss, eval_acc,
                 active_neurons, total_neurons, total_removed=0, target_removed=0):
        ratio = round(active_neurons/total_neurons, 6) if total_neurons > 0 else 0.0
        prog  = round(total_removed/target_removed, 6) if target_removed > 0 else 0.0
        self._eval_w.writerow({
            "epoch":round(epoch,4),"step":step,"phase":phase,
            "eval_loss":self._r(eval_loss,6),"eval_acc":self._r(eval_acc,6),
            "active_neurons":active_neurons,"total_neurons":total_neurons,
            "active_ratio":ratio,"total_removed":total_removed,
            "target_removed":target_removed,"prune_progress":prog,
        }); self._eval_f.flush()

    def log_prune(self, step, epoch, events, tracker, layer_active_after,
                  total_removed_so_far=0, target_total=0):
        self._prune_event_id += 1
        eid = self._prune_event_id
        ep  = round(epoch, 4)
        prog = round(total_removed_so_far/target_total, 6) if target_total > 0 else 0.0
        for ev in events:
            n_tot=ev["n_total"]; n_before=ev["n_active_before"]; n_after=ev["n_active_after"]
            self._prune_w.writerow({
                "prune_event_id":eid,"step":step,"epoch":ep,"layer":ev["layer"],
                "n_pruned":ev["n_pruned"],"n_active_before":n_before,
                "n_active_after":n_after,"n_total":n_tot,
                "active_ratio_before":round(n_before/n_tot,6),
                "active_ratio_after":round(n_after/n_tot,6),
                "score_min":self._r(ev["scores_min"]),"score_mean":self._r(ev["scores_mean"]),
                "score_std":self._r(ev["scores_std"]),"score_max":self._r(ev["scores_max"]),
                "total_removed_so_far":total_removed_so_far,"target_total":target_total,
                "prune_progress":prog,
            })
            pct = round(ev["n_pruned"]/n_before*100, 4) if n_before > 0 else 0.0
            for ni, sc in zip(ev.get("neuron_indices",[]), ev.get("neuron_scores",[])):
                self._dropmap_w.writerow({
                    "prune_event_id":eid,"step":step,"epoch":ep,
                    "layer":ev["layer"],"neuron_idx":ni,"ema_score":self._r(sc),
                    "n_active_before_in_layer":n_before,
                    "pct_removed_this_event_in_layer":pct,
                })
        self._prune_f.flush(); self._dropmap_f.flush()

    def close(self):
        for f in (self._step_f,self._lstats_f,self._eval_f,self._prune_f,self._dropmap_f):
            f.close()


# ═══════════════════════════════════════════════════════════════════════════════
# 7. MC Accuracy (v1과 동일)
# ═══════════════════════════════════════════════════════════════════════════════

EVAL_CONFIGS = {
    "piqa": {
        "format": lambda d: f"Question: {d['goal']}\nChoices:\nA. {d['sol1']}\nB. {d['sol2']}\nAnswer:",
        "gold": lambda d: "A" if d["label"]==0 else "B",
        "options": ["A","B"],
    },
    "lex_glue": {
        "format": lambda d: (f"Question: {d['context']}\nChoices:\n"
                             f"A. {d['endings'][0]}\nB. {d['endings'][1]}\n"
                             f"C. {d['endings'][2]}\nD. {d['endings'][3]}\nE. {d['endings'][4]}\nAnswer:"),
        "gold": lambda d: OPTION_MAP_5[d["label"]],
        "options": ["A","B","C","D","E"],
    },
    "medmcqa": {
        "format": lambda d: (f"Question: {d['question']}\nChoices:\n"
                             f"A. {d['opa']}\nB. {d['opb']}\nC. {d['opc']}\nD. {d['opd']}\nAnswer:"),
        "gold": lambda d: OPTION_MAP_4[d["cop"]],
        "options": ["A","B","C","D"],
    },
}

def compute_mc_accuracy(model, raw_eval, tokenizer, dataset_name, max_length=512, n_samples=400):
    cfg = EVAL_CONFIGS[dataset_name]
    base = get_base_model(model)
    device = next(base.parameters()).device
    option_ids = {o: tokenizer(f" {o}", add_special_tokens=False).input_ids[-1]
                  for o in cfg["options"]}
    correct = total = 0
    base.eval()
    with torch.no_grad():
        for doc in raw_eval:
            if total >= n_samples: break
            prompt = cfg["format"](doc)
            gold   = cfg["gold"](doc)
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = base(**inputs).logits[0, -1, :]
            pred = max(cfg["options"], key=lambda o: logits[option_ids[o]].item())
            correct += pred == gold; total += 1
    base.train()
    return correct / total if total > 0 else 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# 8. Custom Trainer
# ═══════════════════════════════════════════════════════════════════════════════

class RegPruneTrainer(Trainer):
    def __init__(self, *args, lambda_l1=1e-4, **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_l1 = lambda_l1          # 콜백이 동적으로 수정 가능
        self._base_lambda_l1 = lambda_l1    # 원본 값 보존
        self.use_reg = True
        self._last_ce_loss = self._last_reg_loss = 0.0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        ce_loss = outputs.loss
        reg_loss = ce_loss.new_zeros(())
        if self.use_reg and self.lambda_l1 > 0:
            base = get_base_model(model); n = 0
            for layer in base.model.layers:
                mlp = layer.mlp
                if isinstance(mlp, CaptureWrappedMLP) and mlp._z_for_reg is not None:
                    z = mlp._z_for_reg
                    combined = mlp.prune_mask.to(z.dtype) * mlp.soft_mask.to(z.dtype)
                    if not (combined == 1.0).all(): z = z * combined
                    reg_loss = reg_loss + z.abs().mean(); n += 1
            if n > 0: reg_loss = reg_loss / n
        total_loss = ce_loss + self.lambda_l1 * reg_loss
        self._last_ce_loss = ce_loss.item(); self._last_reg_loss = reg_loss.item()
        return (total_loss, outputs) if return_outputs else total_loss


# ═══════════════════════════════════════════════════════════════════════════════
# 9. Callbacks
# ═══════════════════════════════════════════════════════════════════════════════

class PhaseController(TrainerCallback):
    """
    v2: plateau_epochs, recovery_lr_ratio, rescale_at_recovery, reg_taper, lambda_warmup 지원
    """
    def __init__(self, trainer, rp_args, total_epochs, soft_mgr=None, tracker=None, pruner=None, logger=None):
        self.trainer = trainer
        self.rp_args = rp_args
        self.soft_mgr = soft_mgr
        self.tracker = tracker
        self.pruner  = pruner
        self.logger  = logger
        self.method  = rp_args.method
        self.total_epochs = total_epochs
        self.recovery_epochs = rp_args.recovery_epochs
        self.plateau_epochs  = rp_args.plateau_epochs
        # prune phase 끝나는 epoch (plateau 포함)
        self.prune_end_epoch = total_epochs - self.recovery_epochs - self.plateau_epochs
        self.recovery_start_epoch = total_epochs - self.recovery_epochs + 1
        self.prune_start_epoch = 1 if self.method == "B" else rp_args.prune_start_epoch
        self.is_pruning_active = False
        self.is_plateau = False
        self.is_recovery = False
        self._initial_lr = None

    def on_epoch_begin(self, args, state, control, **kwargs):
        current_epoch = int(state.epoch) + 1

        if current_epoch >= self.recovery_start_epoch:
            if not self.is_recovery:
                self.is_recovery = True
                self.is_pruning_active = False
                self.is_plateau = False
                self.trainer.use_reg = False  # reg OFF
                if args.local_rank in (-1, 0):
                    print(f"\n[Phase] Epoch {current_epoch}: Recovery 시작")

                # S2: Recovery LR reset
                if self.rp_args.recovery_lr_ratio > 0 and self._initial_lr is not None:
                    new_lr = self._initial_lr * self.rp_args.recovery_lr_ratio
                    for pg in self.trainer.optimizer.param_groups:
                        pg["lr"] = new_lr
                    if args.local_rank in (-1, 0):
                        print(f"  [S2] Recovery LR reset: {new_lr:.2e}")

                # S3: Weight rescaling
                if self.rp_args.rescale_at_recovery:
                    base = get_base_model(self.trainer.model)
                    for layer in base.model.layers:
                        mlp = layer.mlp
                        if not isinstance(mlp, CaptureWrappedMLP): continue
                        n_active = mlp.n_active
                        n_total  = mlp.intermediate_size
                        if n_active == 0 or n_active == n_total: continue
                        scale = n_total / n_active  # 1/(1-drop) 근사
                        active_idx = mlp.prune_mask.nonzero(as_tuple=True)[0]
                        with torch.no_grad():
                            mlp.down_proj.weight.data[:, active_idx] *= scale
                    if args.local_rank in (-1, 0):
                        print(f"  [S3] Surviving weights rescaled")

                # S7/S8 ema_gate/score_temp: recovery 진입 시 soft mask → hard prune
                if self.soft_mgr and self.soft_mgr.mode in ("ema_gate", "score_temp"):
                    if args.local_rank in (-1, 0) and self.tracker and self.pruner:
                        events = self.soft_mgr.hard_prune_soft_masked(
                            self.trainer.model, self.tracker, self.pruner)
                        total_removed = sum(e["n_pruned"] for e in events)
                        if total_removed > 0:
                            print(f"  [soft→hard] {total_removed}개 뉴런 hard prune")
            return

        # Plateau: reg ON, prune OFF (recovery 직전)
        if self.plateau_epochs > 0:
            plateau_start = self.prune_end_epoch + 1
            if plateau_start <= current_epoch < self.recovery_start_epoch:
                if not self.is_plateau:
                    self.is_plateau = True
                    self.is_pruning_active = False
                    if args.local_rank in (-1, 0):
                        print(f"\n[Phase] Epoch {current_epoch}: Plateau (reg ON, prune OFF)")
                return

        # Pruning 구간
        if current_epoch >= self.prune_start_epoch and current_epoch <= self.prune_end_epoch:
            if not self.is_pruning_active:
                self.is_pruning_active = True
                if args.local_rank in (-1, 0):
                    print(f"\n[Phase] Epoch {current_epoch}: Pruning 시작")

    def on_step_begin(self, args, state, control, **kwargs):
        """S6 lambda_warmup: prune window에서 λ를 선형 증가."""
        if not self.rp_args.lambda_warmup: return
        if not self.is_pruning_active or self.is_recovery: return
        if self._prune_window_steps and self._prune_start_global_step is not None:
            prune_step = state.global_step - self._prune_start_global_step
            ratio = min(1.0, prune_step / max(1, self._prune_window_steps))
            self.trainer.lambda_l1 = self.trainer._base_lambda_l1 * ratio

    def on_step_end(self, args, state, control, **kwargs):
        """S4 reg_taper: recovery 첫 N epoch동안 λ 선형 감소."""
        if not self.rp_args.reg_taper_epochs or not self.is_recovery: return
        if self._recovery_start_step is None: return
        taper_steps = int(self.rp_args.reg_taper_epochs * self._steps_per_epoch)
        elapsed = state.global_step - self._recovery_start_step
        if elapsed >= taper_steps:
            self.trainer.lambda_l1 = 0.0
        else:
            ratio = 1.0 - elapsed / taper_steps
            self.trainer.lambda_l1 = self.trainer._base_lambda_l1 * ratio
            self.trainer.use_reg = True  # taper 중에는 reg 켜둠

    def get_phase(self):
        if self.is_recovery:        return "recovery"
        if self.is_plateau:         return "plateau"
        if self.is_pruning_active:  return "reg+prune"
        return "reg_only"

    # main()에서 초기화 후 설정
    def set_schedule_info(self, initial_lr, prune_window_steps, steps_per_epoch,
                          prune_start_global_step=None):
        self._initial_lr = initial_lr
        self._prune_window_steps = prune_window_steps
        self._steps_per_epoch = steps_per_epoch
        self._prune_start_global_step = prune_start_global_step
        self._recovery_start_step = None  # recovery 진입 시 설정


class ProgressivePruneCallback(TrainerCallback):
    """
    v2: S5 concave schedule, S6 soft_steps, S9 natural, lambda_warmup 내부 step 추적
    """
    def __init__(self, trainer, phase_ctrl, tracker, pruner, logger,
                 total_neurons, rp_args, total_prune_steps,
                 scan_based_pruner=None, scan_batches=None, soft_mgr=None):
        self.trainer = trainer
        self.phase_ctrl = phase_ctrl
        self.tracker = tracker
        self.pruner  = pruner
        self.logger  = logger
        self.soft_mgr = soft_mgr
        self.scan_based_pruner = scan_based_pruner
        self.scan_batches = scan_batches or []
        self.target_remove = int(total_neurons * rp_args.prune_target_ratio)
        self.prune_interval = rp_args.prune_interval_steps
        self.total_prune_steps = total_prune_steps
        self.rp_args = rp_args
        self.total_removed = 0
        self._prune_phase_step = 0   # prune phase 내 상대 step

        # S5: concave schedule — 이벤트별 budget 계산용
        n_events = max(1, total_prune_steps // rp_args.prune_interval_steps)
        if rp_args.prune_schedule == "concave":
            # 코사인 역순: 앞쪽에 많이, 뒤쪽에 적게
            raw = [math.cos(math.pi * i / (2 * n_events)) for i in range(n_events)]
            total_raw = sum(raw)
            self._event_budgets = [max(1, int(round(self.target_remove * w / total_raw)))
                                   for w in raw]
            # 반올림 오차 보정
            diff = self.target_remove - sum(self._event_budgets)
            self._event_budgets[0] = max(0, self._event_budgets[0] + diff)
        else:
            per = max(1, self.target_remove // n_events)
            self._event_budgets = [per] * n_events
        self._event_idx = 0
        print(f"[PruneSchedule-v2] target={self.target_remove}  "
              f"schedule={rp_args.prune_schedule}  "
              f"soft_mode={rp_args.soft_mode}  n_events≈{n_events}")

    def _n_this_event(self):
        remaining = self.target_remove - self.total_removed
        if remaining <= 0: return 0
        if self._event_idx < len(self._event_budgets):
            n = min(self._event_budgets[self._event_idx], remaining)
            self._event_idx += 1
            return n
        return min(max(1, self.target_remove // max(1, len(self._event_budgets))), remaining)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is None: return

        if args.process_index in (-1, 0):
            self.tracker.update(model)

        if not self.phase_ctrl.is_pruning_active or self.phase_ctrl.is_recovery or self.phase_ctrl.is_plateau:
            return

        self._prune_phase_step += 1
        # lambda_warmup: PhaseController에 step 전달
        if self.rp_args.lambda_warmup and self.phase_ctrl._prune_start_global_step is None:
            self.phase_ctrl._prune_start_global_step = state.global_step

        # S7 soft_steps: 매 step 감쇠 업데이트
        if self.soft_mgr and self.soft_mgr.mode == "soft_steps":
            if args.process_index == 0:
                self.soft_mgr.tick_fading(model)

        # S8/S9 score_temp / ema_gate: check_interval마다 soft_mask 업데이트
        if self.soft_mgr and self.soft_mgr.mode in ("score_temp", "ema_gate"):
            if state.global_step % self.rp_args.check_interval == 0:
                if args.process_index == 0:
                    if self.soft_mgr.mode == "score_temp":
                        self.soft_mgr.update_score_temp(model, self.tracker,
                                                         self._prune_phase_step,
                                                         self.total_prune_steps)
                    else:
                        self.soft_mgr.update_ema_gate(model, self.tracker)
                # DDP: soft_mask 동기화
                if dist.is_available() and dist.is_initialized():
                    for layer in get_base_model(model).model.layers:
                        if isinstance(layer.mlp, CaptureWrappedMLP):
                            dist.broadcast(layer.mlp.soft_mask, src=0)

        # S10 natural: check_interval마다 저점 체크
        if self.soft_mgr and self.soft_mgr.mode == "natural":
            if state.global_step % self.rp_args.check_interval == 0:
                if args.process_index == 0:
                    events = self.soft_mgr.check_natural(
                        model, self.tracker, self.pruner, self.total_removed)
                    actual = sum(e["n_pruned"] for e in events)
                    if actual > 0:
                        self.total_removed += actual
                        if self.logger:
                            base = get_base_model(model)
                            laf = {i: (l.mlp.n_active, l.mlp.intermediate_size)
                                   for i, l in enumerate(base.model.layers)
                                   if isinstance(l.mlp, CaptureWrappedMLP)}
                            self.logger.log_prune(state.global_step, state.epoch or 0.0,
                                                  events, self.tracker, laf,
                                                  self.total_removed, self.target_remove)
                        print(f"\n[Natural] step={state.global_step}  "
                              f"removed={actual}  total={self.total_removed}/{self.target_remove}")
                # DDP sync
                if dist.is_available() and dist.is_initialized():
                    base = get_base_model(model)
                    for layer in base.model.layers:
                        if isinstance(layer.mlp, CaptureWrappedMLP):
                            dist.broadcast(layer.mlp.prune_mask.float(), src=0)
                            layer.mlp.prune_mask = layer.mlp.prune_mask.bool()
            return  # natural 모드는 여기서 끝

        # 기본 interval-based hard prune (none + soft_steps)
        if state.global_step % self.prune_interval != 0: return
        remaining = self.target_remove - self.total_removed
        if remaining <= 0: return
        n_this = self._n_this_event()
        if n_this <= 0: return

        if args.process_index == 0:
            device = next(get_base_model(model).parameters()).device
            if self.scan_based_pruner and self.scan_batches:
                _, drop_costs = scan_layer_drop_costs(model, self.scan_batches, device)
                events = self.scan_based_pruner.prune(
                    model=model, tracker=self.tracker, pruner=self.pruner,
                    n_this_event=n_this, step=state.global_step,
                    drop_costs=drop_costs, remaining_to_remove=remaining)
            else:
                events = self.pruner.prune(model, self.tracker, n_this, state.global_step)

            # S7 soft_steps: hard prune 결과를 fading으로 전환
            if self.soft_mgr and self.soft_mgr.mode == "soft_steps" and events:
                for ev in events:
                    li = ev["layer"]
                    # 이미 hard pruned된 것 undo → fading 등록
                    indices = ev["neuron_indices"]
                    mlp = get_base_model(model).model.layers[li].mlp
                    # prune_mask를 다시 True로 되돌리고 fading 설정
                    idx_t = torch.tensor(indices, dtype=torch.long)
                    with torch.no_grad():
                        mlp.prune_mask[idx_t] = True  # 임시 복원
                        # 가중치는 그대로 0이므로 forward에서 soft_mask가 처리
                        mlp.soft_mask[idx_t] = 1.0    # 이제부터 서서히 감소
                    self.soft_mgr.register_fading(li, indices)
                actual_removed = 0  # soft_steps에서 actual hard prune은 아직 없음
            else:
                actual_removed = sum(ev["n_pruned"] for ev in events)
                self.total_removed += actual_removed

            if events and actual_removed > 0 and self.logger:
                base = get_base_model(model)
                laf = {i: (l.mlp.n_active, l.mlp.intermediate_size)
                       for i, l in enumerate(base.model.layers)
                       if isinstance(l.mlp, CaptureWrappedMLP)}
                self.logger.log_prune(state.global_step, state.epoch or 0.0,
                                      events, self.tracker, laf,
                                      self.total_removed, self.target_remove)
                active_now = self.tracker.total_active(model)
                total_n    = self.tracker.total_neurons(model)
                print(f"\n[Prune] step={state.global_step}  "
                      f"removed={actual_removed}  total={self.total_removed}/{self.target_remove}  "
                      f"active={active_now}/{total_n} ({100*active_now/total_n:.1f}%)")

        # DDP: prune_mask + soft_mask 동기화
        if dist.is_available() and dist.is_initialized():
            base = get_base_model(model)
            for layer in base.model.layers:
                if isinstance(layer.mlp, CaptureWrappedMLP):
                    dist.broadcast(layer.mlp.prune_mask.float(), src=0)
                    layer.mlp.prune_mask = layer.mlp.prune_mask.bool()
                    dist.broadcast(layer.mlp.soft_mask, src=0)


class StepMetricsCallback(TrainerCallback):
    def __init__(self, trainer, phase_ctrl, tracker, logger, prune_cb, log_interval=10):
        self.trainer = trainer; self.phase_ctrl = phase_ctrl
        self.tracker = tracker; self.logger = logger
        self.prune_cb = prune_cb; self.log_interval = log_interval

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or args.process_index != 0: return
        if state.global_step % self.log_interval != 0: return
        loss = logs.get("loss")
        if loss is None: return
        base = get_base_model(self.trainer.model)
        active = total = 0; layer_data = []; all_active_scores = []
        for i, layer in enumerate(base.model.layers):
            mlp = layer.mlp
            if not isinstance(mlp, CaptureWrappedMLP): continue
            n_active = mlp.n_active; n_total = mlp.intermediate_size
            active += n_active; total += n_total
            scores = self.tracker.scores.get(i)
            if scores is not None and self.tracker.initialized.get(i, False):
                active_idx = mlp.prune_mask.cpu().nonzero(as_tuple=True)[0]
                scores_active = scores[active_idx].numpy()
                all_active_scores.append(scores_active)
                soft_arr = mlp.soft_mask[active_idx].cpu().numpy()
            else:
                scores_active = soft_arr = None
            layer_data.append((i, n_active, n_total, scores_active, soft_arr))
        if all_active_scores:
            combined = np.concatenate(all_active_scores)
            ema_mean,ema_std,ema_min,ema_max = (float(f(combined)) for f in
                                                 [np.mean,np.std,np.min,np.max])
        else:
            ema_mean = ema_std = ema_min = ema_max = None
        phase = self.phase_ctrl.get_phase()
        tr = self.prune_cb.total_removed if self.prune_cb else 0
        tgt = self.prune_cb.target_remove if self.prune_cb else 0
        self.logger.log_step(state.global_step, state.epoch or 0.0,
                             self.trainer._last_ce_loss, self.trainer._last_reg_loss,
                             loss, logs.get("learning_rate"), logs.get("grad_norm"),
                             active, total, ema_mean, ema_std, ema_min, ema_max,
                             phase, tr, tgt)
        self.logger.log_layer_stats(state.global_step, state.epoch or 0.0, layer_data, phase)


class EvalAccCallback(TrainerCallback):
    def __init__(self, trainer, phase_ctrl, logger, prune_cb,
                 raw_eval, tokenizer, dataset_name, max_length=512, n_samples=400):
        self.trainer=trainer; self.phase_ctrl=phase_ctrl; self.logger=logger
        self.prune_cb=prune_cb; self.raw_eval=raw_eval; self.tokenizer=tokenizer
        self.dataset_name=dataset_name; self.max_length=max_length; self.n_samples=n_samples

    def on_evaluate(self, args, state, control, model=None, metrics=None, **kwargs):
        if args.process_index != 0 or model is None: return
        eval_loss = (metrics or {}).get("eval_loss")
        if eval_loss is None: return
        # recovery 진입 시 _recovery_start_step 설정 (S4 taper용)
        if self.phase_ctrl.is_recovery and self.phase_ctrl._recovery_start_step is None:
            self.phase_ctrl._recovery_start_step = state.global_step
        acc = compute_mc_accuracy(model, self.raw_eval, self.tokenizer,
                                  self.dataset_name, self.max_length, self.n_samples)
        base = get_base_model(model)
        active = total = 0
        for layer in base.model.layers:
            if isinstance(layer.mlp, CaptureWrappedMLP):
                active += layer.mlp.n_active; total += layer.mlp.intermediate_size
        phase = self.phase_ctrl.get_phase()
        tr = self.prune_cb.total_removed if self.prune_cb else 0
        tgt = self.prune_cb.target_remove if self.prune_cb else 0
        self.logger.log_eval(state.epoch or 0.0, state.global_step, phase,
                             eval_loss, acc, active, total, tr, tgt)
        print(f"\n[Eval] epoch={state.epoch:.1f}  acc={acc*100:.2f}%  "
              f"loss={eval_loss:.4f}  active={active}/{total} ({100*active/total:.1f}%)  "
              f"phase={phase}")


# ═══════════════════════════════════════════════════════════════════════════════
# 10. Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = HfArgumentParser((RegPruneArguments, TrainingArguments))
    rp_args, training_args = parser.parse_args_into_dataclasses()
    is_main = training_args.process_index == 0

    tokenizer = AutoTokenizer.from_pretrained(rp_args.model_name_or_path)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    raw_train, raw_eval = load_mc_dataset(rp_args.dataset)
    fmt_fn = FORMAT_FN[rp_args.dataset]; fields = DATASET_FIELDS[rp_args.dataset]
    train_ds = raw_train.map(lambda x: preprocess(x, tokenizer, rp_args.max_length, fmt_fn, fields),
                             batched=True, remove_columns=raw_train.column_names)
    eval_ds  = raw_eval.map( lambda x: preprocess(x, tokenizer, rp_args.max_length, fmt_fn, fields),
                             batched=True, remove_columns=raw_eval.column_names)

    model = AutoModelForCausalLM.from_pretrained(
        rp_args.model_name_or_path,
        torch_dtype=torch.float16 if not torch.cuda.is_bf16_supported() else torch.bfloat16,
    )
    use_grad = rp_args.scoring_method in ("grad_act", "grad_act_layer_norm")
    inject_capture_mlps(model, use_grad)

    total_epochs    = int(training_args.num_train_epochs)
    recovery_epochs = rp_args.recovery_epochs
    plateau_epochs  = rp_args.plateau_epochs
    prune_end_epoch = total_epochs - recovery_epochs - plateau_epochs

    total_neurons = sum(l.mlp.intermediate_size for l in model.model.layers
                        if isinstance(l.mlp, CaptureWrappedMLP))
    n_train = len(train_ds)
    steps_per_epoch = math.ceil(
        n_train / (training_args.per_device_train_batch_size *
                   max(1, training_args.world_size) *
                   training_args.gradient_accumulation_steps))
    prune_start_epoch = 1 if rp_args.method == "B" else rp_args.prune_start_epoch
    prune_window_steps = (prune_end_epoch - prune_start_epoch + 1) * steps_per_epoch

    if is_main:
        active_strats = []
        if rp_args.plateau_epochs:       active_strats.append(f"S1:plateau={rp_args.plateau_epochs}ep")
        if rp_args.recovery_lr_ratio:    active_strats.append(f"S2:rec_lr×{rp_args.recovery_lr_ratio}")
        if rp_args.rescale_at_recovery:  active_strats.append("S3:rescale")
        if rp_args.reg_taper_epochs:     active_strats.append(f"S4:taper={rp_args.reg_taper_epochs}ep")
        if rp_args.prune_schedule != "linear": active_strats.append(f"S5:{rp_args.prune_schedule}")
        if rp_args.lambda_warmup:        active_strats.append("S6:λ_warmup")
        if rp_args.soft_mode != "none":  active_strats.append(f"S7-10:{rp_args.soft_mode}")
        print(f"\n{'='*65}")
        print(f"  RegPrune v2 — 활성 전략: {', '.join(active_strats) or '없음 (v1 동일)'}")
        print(f"  dataset={rp_args.dataset}  method={rp_args.method}  "
              f"λ={rp_args.lambda_l1}  scoring={rp_args.scoring_method}  scan={rp_args.scan_method}")
        print(f"  target={rp_args.prune_target_ratio*100:.0f}%  "
              f"epochs={total_epochs}  recovery={recovery_epochs}  plateau={plateau_epochs}")
        print(f"  prune_end=epoch{prune_end_epoch}  prune_window≈{prune_window_steps}steps")
        print(f"{'='*65}\n")

    tracker = NeuronEMATracker(model, rp_args.ema_alpha, rp_args.scoring_method)
    pruner  = NeuronPruner()
    logger  = RegPruneLogger(training_args.output_dir) if is_main else None

    # SoftPruneManager (S7-S10)
    soft_mgr = None
    if rp_args.soft_mode != "none":
        soft_mgr = SoftPruneManager(
            mode=rp_args.soft_mode,
            scoring_method=rp_args.scoring_method,
            prune_target_ratio=rp_args.prune_target_ratio,
            soft_prune_steps=rp_args.soft_prune_steps,
            score_temp=rp_args.score_temp,
            ema_gate_thresh=rp_args.ema_gate_thresh,
            natural_patience=rp_args.natural_patience,
            natural_low_pct=rp_args.natural_low_pct,
            check_interval=rp_args.check_interval,
            target_n_remove=int(total_neurons * rp_args.prune_target_ratio),
        )

    # Scan 설정
    data_collate_fn = lambda batch: collate_fn(batch, tokenizer)
    scan_batches = []; scan_based_pruner = None
    if rp_args.scan_method != "none":
        scan_batches = collect_scan_batches(
            eval_ds, collate_fn=data_collate_fn,
            n_batches=rp_args.scan_n_batches,
            batch_size=training_args.per_device_eval_batch_size)
        scan_based_pruner = ScanBasedPruner(rp_args.scan_method, rp_args.scan3_fraction)

    trainer = RegPruneTrainer(
        model=model, args=training_args,
        train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=data_collate_fn, lambda_l1=rp_args.lambda_l1,
    )

    phase_ctrl = PhaseController(trainer, rp_args, total_epochs,
                                 soft_mgr=soft_mgr, tracker=tracker,
                                 pruner=pruner, logger=logger)
    # S6 lambda_warmup 초기 LR 전달 (optimizer는 첫 step 이후 생성되므로 schedule_info는 나중에)
    phase_ctrl.set_schedule_info(
        initial_lr=training_args.learning_rate,
        prune_window_steps=prune_window_steps,
        steps_per_epoch=steps_per_epoch,
    )

    prune_cb = ProgressivePruneCallback(
        trainer=trainer, phase_ctrl=phase_ctrl,
        tracker=tracker, pruner=pruner, logger=logger,
        total_neurons=total_neurons, rp_args=rp_args,
        total_prune_steps=prune_window_steps,
        scan_based_pruner=scan_based_pruner,
        scan_batches=scan_batches, soft_mgr=soft_mgr,
    )

    callbacks = [phase_ctrl, prune_cb]
    if is_main and logger:
        callbacks.append(StepMetricsCallback(trainer, phase_ctrl, tracker, logger, prune_cb,
                                             rp_args.log_interval_steps))
        callbacks.append(EvalAccCallback(trainer, phase_ctrl, logger, prune_cb,
                                         raw_eval, tokenizer, rp_args.dataset,
                                         rp_args.max_length, rp_args.n_eval_samples))
    for cb in callbacks: trainer.add_callback(cb)

    trainer.train()

    if is_main and logger:
        final_mask = {}
        for i, layer in enumerate(model.model.layers):
            if isinstance(layer.mlp, CaptureWrappedMLP):
                final_mask[str(i)] = {
                    "active_indices": layer.mlp.prune_mask.nonzero(as_tuple=True)[0].cpu().tolist(),
                    "n_active": layer.mlp.n_active, "n_total": layer.mlp.intermediate_size,
                }
        mask_path = Path(training_args.output_dir) / "reg_prune_metrics" / "final_prune_mask.json"
        with open(mask_path, "w") as f: json.dump(final_mask, f, indent=2)
        print(f"\n[Done] mask 저장: {mask_path}")
        logger.close()


if __name__ == "__main__":
    main()
