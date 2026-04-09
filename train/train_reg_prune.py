"""
train_reg_prune.py — Activation L1 Regularization + Progressive Neuron Pruning

방식 A (--method A):
  [Pure FT + L1 reg] → [reg + step-wise prune] → [recovery]
  reg은 epoch 1부터 항상 켜짐, pruning은 prune_start_epoch부터 시작

방식 B (--method B):
  [reg + step-wise prune from epoch 1] → [recovery]
  reg과 pruning 모두 epoch 1부터 시작

Loss (reg 구간):
  L = L_task + λ · (1/L) · Σ_l mean_{x,t} |z_i^(l)(x,t)|
  z^(l)(x) = SiLU(gate_proj(x)) ⊙ up_proj(x)  ← 실제 MLP intermediate activation

Loss (recovery 구간):
  L = L_task   (reg 꺼짐, pruning 없음)

Pruning (매 prune_interval_steps마다):
  - 각 neuron의 EMA(|z_i^(l)|) ranking
  - 현재 target 미만이면 하위 neuron 영구 제거 (zero-out + weight freeze)
  - 제거 스케줄: 선형 (전체 prune window에 걸쳐 균등하게)

Logging:
  {output_dir}/reg_prune_metrics/
    step_metrics.csv     ← 매 step: ce_loss, reg_loss, total_loss, lr, grad_norm,
                            active_neurons, ema_score_mean/min/max, phase
    layer_stats.csv      ← 매 step × layer: n_active, active_ratio, ema_mean/min/max/std
    eval_metrics.csv     ← epoch별: eval_loss, eval_acc, active_neurons
    prune_events.csv     ← pruning event × layer: n_pruned, score stats,
                            total_removed_so_far, target_total
    neuron_activity.csv  ← pruning event마다 전체 layer active 현황
    neuron_drop_map.csv  ← 제거된 개별 neuron: idx, score, ema_rank_in_layer, ema_rank_global
    plots/               ← 시각화 (학습 완료 후 자동 생성)

Usage:
  torchrun --nproc_per_node=4 train/train_reg_prune.py \\
    --dataset medmcqa \\
    --model_name_or_path models/Llama-3.2-1B \\
    --output_dir output/reg_prune/medmcqa_methodA \\
    --log_dir logs/reg_prune/medmcqa_methodA \\
    --method A \\
    --num_train_epochs 10 \\
    --recovery_epochs 3 \\
    --prune_start_epoch 4 \\
    --lambda_l1 1e-4 \\
    --prune_target_ratio 0.5 \\
    --prune_interval_steps 100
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
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from train_mc import (
    FORMAT_FN, DATASET_FIELDS, OPTION_MAP_4, OPTION_MAP_5,
    load_mc_dataset, preprocess, collate_fn,
)
from layer_scan import (
    collect_scan_batches, scan_layer_drop_costs, ScanBasedPruner,
)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Arguments
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class RegPruneArguments:
    dataset: str = field(default="medmcqa",
                         metadata={"help": "piqa | lex_glue | medmcqa"})
    model_name_or_path: str = field(default="models/Llama-3.2-1B")
    log_dir: str = field(default="logs/reg_prune/run")

    # Method
    method: str = field(default="A",
                        metadata={"help": "A: full FT 후 prune 시작 | B: 처음부터 prune"})
    # Epoch 구성
    recovery_epochs: int = field(default=3,
                                 metadata={"help": "마지막 N epoch: reg OFF, prune OFF"})
    prune_start_epoch: int = field(default=4,
                                   metadata={"help": "Method A: 이 epoch부터 pruning 시작"})

    # Regularization
    lambda_l1: float = field(default=1e-4,
                             metadata={"help": "L1 regularization 강도"})

    # Pruning
    prune_target_ratio: float = field(default=0.5,
                                      metadata={"help": "최종적으로 제거할 neuron 비율 (0~1)"})
    prune_interval_steps: int = field(default=100,
                                      metadata={"help": "몇 step마다 pruning 할지"})
    ema_alpha: float = field(default=0.9,
                             metadata={"help": "EMA decay rate for activation tracking"})
    scoring_method: str = field(default="act",
                                metadata={"help": "뉴런 중요도 scoring 방법: "
                                          "act(기본) | layer_norm(B) | grad_act(A) | grad_act_layer_norm(D)"})

    # Scan-based pruning
    scan_method: str = field(default="none",
                             metadata={"help": "scan 기반 neuron 선택: "
                                       "none(기본) | scan1(단일레이어) | scan2(가중분배) | scan3(공격적)"})
    scan_n_batches: int = field(default=8,
                                metadata={"help": "scan에 사용할 eval 배치 수 (배치당 ~4샘플)"})
    scan3_fraction: float = field(default=0.15,
                                  metadata={"help": "scan3: 선택 레이어에서 제거할 active neuron 비율"})

    # Logging
    log_interval_steps: int = field(default=5,
                                    metadata={"help": "step_metrics.csv 기록 주기 (1=매 step)"})
    n_eval_samples: int = field(default=400,
                                metadata={"help": "epoch별 MC accuracy 계산 샘플 수"})
    max_length: int = field(default=512)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. MLP Wrapper — z^(l) 캡처 + pruning mask 적용
# ═══════════════════════════════════════════════════════════════════════════════

class CaptureWrappedMLP(nn.Module):
    """
    LlamaMLP를 감싸서:
      1. z^(l) = SiLU(gate_proj(x)) ⊙ up_proj(x) 를 forward 중 캡처
      2. prune_mask (bool tensor) 적용하여 제거된 neuron을 0으로 만듦
      3. grad가 필요한 z_for_reg를 저장해 trainer가 L1 loss 계산에 사용

    prune_mask: [intermediate_size], True=활성, False=제거됨
    """

    def __init__(self, original_mlp: nn.Module, layer_idx: int,
                 use_grad_scoring: bool = False):
        super().__init__()
        self.gate_proj = original_mlp.gate_proj
        self.up_proj   = original_mlp.up_proj
        self.down_proj = original_mlp.down_proj
        self.act_fn    = original_mlp.act_fn
        self.layer_idx = layer_idx
        self.use_grad_scoring = use_grad_scoring

        d = self.gate_proj.out_features
        # bool mask: True = active, False = pruned (buffer이므로 gradient 없음)
        self.register_buffer("prune_mask", torch.ones(d, dtype=torch.bool))

        # Trainer가 compute_loss에서 접근할 텐서 (with grad)
        self._z_for_reg: Optional[torch.Tensor] = None
        # EMA 업데이트용 통계 (no grad)
        self._z_abs_mean: Optional[torch.Tensor] = None
        # grad × act EMA용 (grad_act scoring 방법)
        self._gz_abs_mean: Optional[torch.Tensor] = None

    @property
    def intermediate_size(self) -> int:
        return self.gate_proj.out_features

    @property
    def n_active(self) -> int:
        return int(self.prune_mask.sum().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.act_fn(self.gate_proj(x))  # [B, T, D]
        up   = self.up_proj(x)                  # [B, T, D]
        z    = gate * up                         # [B, T, D]

        # (a) reg loss 계산용 (grad 유지)
        self._z_for_reg = z

        # (b) EMA 통계용 (no grad, float32)
        with torch.no_grad():
            self._z_abs_mean = z.detach().float().abs().mean(dim=(0, 1))  # [D]

        # (c) grad×act scoring: backward hook으로 gradient 캡처
        if self.use_grad_scoring:
            z_det = z.detach()
            def _grad_hook(grad, _z=z_det):
                with torch.no_grad():
                    self._gz_abs_mean = (grad.float() * _z.float()).abs().mean(dim=(0, 1))
            z.register_hook(_grad_hook)

        # (d) pruning mask 적용 (제거된 neuron → 0)
        if not self.prune_mask.all():
            z = z * self.prune_mask.to(z.dtype)

        return self.down_proj(z)


def inject_capture_mlps(model: nn.Module, use_grad_scoring: bool = False) -> None:
    """모든 LlamaMLP를 CaptureWrappedMLP로 교체."""
    for i, layer in enumerate(model.model.layers):
        layer.mlp = CaptureWrappedMLP(layer.mlp, layer_idx=i,
                                      use_grad_scoring=use_grad_scoring)
    print(f"[RegPrune] CaptureWrappedMLP 주입 완료 ({len(model.model.layers)} layers), "
          f"grad_scoring={use_grad_scoring}")


def get_base_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Neuron EMA Tracker — 각 neuron의 중요도 추적
# ═══════════════════════════════════════════════════════════════════════════════

class NeuronEMATracker:
    """
    각 layer × neuron 의 mean |z_i^(l)| 을 EMA로 추적.
    score가 낮을수록 "덜 중요한 neuron" → pruning 후보.
    """

    def __init__(self, model: nn.Module, alpha: float = 0.9,
                 scoring_method: str = "act"):
        self.alpha = alpha
        self.scoring_method = scoring_method
        base = get_base_model(model)
        self.scores: Dict[int, torch.Tensor] = {}
        self.initialized: Dict[int, bool] = {}
        for i, layer in enumerate(base.model.layers):
            if isinstance(layer.mlp, CaptureWrappedMLP):
                d = layer.mlp.intermediate_size
                self.scores[i] = torch.zeros(d)
                self.initialized[i] = False

    def update(self, model: nn.Module) -> None:
        """forward (+ optional backward) 직후 호출. EMA 업데이트."""
        use_grad = self.scoring_method in ("grad_act", "grad_act_layer_norm")
        base = get_base_model(model)
        for i, layer in enumerate(base.model.layers):
            mlp = layer.mlp
            if not isinstance(mlp, CaptureWrappedMLP):
                continue
            if use_grad:
                if mlp._gz_abs_mean is None:
                    continue
                z_mean = mlp._gz_abs_mean.cpu()
            else:
                if mlp._z_abs_mean is None:
                    continue
                z_mean = mlp._z_abs_mean.cpu()
            if not self.initialized[i]:
                self.scores[i] = z_mean.clone()
                self.initialized[i] = True
            else:
                self.scores[i] = self.alpha * self.scores[i] + (1 - self.alpha) * z_mean

    def get_scores(self, layer_idx: int) -> torch.Tensor:
        return self.scores[layer_idx]

    def total_active(self, model: nn.Module) -> int:
        base = get_base_model(model)
        return sum(
            layer.mlp.n_active
            for layer in base.model.layers
            if isinstance(layer.mlp, CaptureWrappedMLP)
        )

    def total_neurons(self, model: nn.Module) -> int:
        base = get_base_model(model)
        return sum(
            layer.mlp.intermediate_size
            for layer in base.model.layers
            if isinstance(layer.mlp, CaptureWrappedMLP)
        )


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Neuron Pruner — 영구 제거 (zero + freeze)
# ═══════════════════════════════════════════════════════════════════════════════

class NeuronPruner:
    """
    EMA score 기반으로 하위 neuron을 영구 제거.
    제거 방법: prune_mask[i] = False + gate/up/down weight zero + freeze
    """

    def prune(
        self,
        model: nn.Module,
        tracker: NeuronEMATracker,
        target_n_remove: int,
        step: int,
    ) -> List[dict]:
        """
        전체 모델에서 target_n_remove개 neuron을 제거.
        각 layer에서 score 비례로 할당.
        Returns: list of prune event dicts (for logging)
        """
        base = get_base_model(model)
        events = []

        # 레이어별 남은 active neuron 수 파악
        layer_active = {}
        for i, layer in enumerate(base.model.layers):
            if isinstance(layer.mlp, CaptureWrappedMLP):
                layer_active[i] = layer.mlp.n_active

        total_active = sum(layer_active.values())
        if total_active == 0 or target_n_remove <= 0:
            return events

        # layer normalization 여부 결정
        use_layer_norm = tracker.scoring_method in ("layer_norm", "grad_act_layer_norm")

        # 전체 active neuron의 score를 모아 글로벌 랭킹
        all_scores = []   # [(layer_idx, neuron_idx, score)]
        for i, layer in enumerate(base.model.layers):
            mlp = layer.mlp
            if not isinstance(mlp, CaptureWrappedMLP):
                continue
            scores = tracker.get_scores(i)
            active_indices = mlp.prune_mask.nonzero(as_tuple=True)[0].cpu()
            if use_layer_norm and len(active_indices) > 0:
                active_scores = scores[active_indices]
                layer_mean = active_scores.mean().clamp(min=1e-8)
                # 레이어 내 평균으로 나눠서 스케일 통일
                norm_scores = scores / layer_mean
            else:
                norm_scores = scores
            for idx in active_indices:
                idx = idx.item()
                all_scores.append((i, idx, norm_scores[idx].item()))

        # score 오름차순 정렬 (낮은 게 덜 중요)
        all_scores.sort(key=lambda x: x[2])

        # 상위 target_n_remove개를 제거
        to_prune = all_scores[:target_n_remove]

        # 글로벌 랭크 기록 (1 = score 최하위 = 가장 먼저 제거됨)
        global_rank_map = {(li, ni): rank + 1
                           for rank, (li, ni, _) in enumerate(to_prune)}

        # 레이어 내 랭크를 위해 레이어별 score 오름차순 정렬
        layer_rank_map: Dict[int, Dict[int, int]] = {}
        for i, layer in enumerate(base.model.layers):
            mlp = layer.mlp
            if not isinstance(mlp, CaptureWrappedMLP):
                continue
            scores_l = tracker.get_scores(i)
            active_indices = mlp.prune_mask.nonzero(as_tuple=True)[0].cpu()
            sorted_active = sorted(active_indices.tolist(),
                                   key=lambda ni: scores_l[ni].item())
            layer_rank_map[i] = {ni: rank + 1
                                  for rank, ni in enumerate(sorted_active)}

        # 레이어별로 묶어서 처리
        by_layer: Dict[int, List] = {}
        for li, ni, sc in to_prune:
            by_layer.setdefault(li, []).append((ni, sc))

        for li, neuron_list in by_layer.items():
            layer = base.model.layers[li]
            mlp = layer.mlp
            indices = [n[0] for n in neuron_list]
            scores  = [n[1] for n in neuron_list]
            idx_tensor = torch.tensor(indices, dtype=torch.long)

            n_active_before = mlp.n_active  # prune 전 저장

            # prune_mask 업데이트
            mlp.prune_mask[idx_tensor] = False

            # 가중치 zero + freeze (gradient 차단)
            # gate_proj / up_proj : [intermediate_size, hidden_size] → neuron = row (dim 0)
            # down_proj           : [hidden_size, intermediate_size] → neuron = col (dim 1)
            with torch.no_grad():
                mlp.gate_proj.weight.data[idx_tensor, :] = 0.0
                mlp.up_proj.weight.data[idx_tensor, :]   = 0.0
                mlp.down_proj.weight.data[:, idx_tensor] = 0.0
                if mlp.gate_proj.bias is not None:
                    mlp.gate_proj.bias.data[idx_tensor] = 0.0
                if mlp.up_proj.bias is not None:
                    mlp.up_proj.bias.data[idx_tensor] = 0.0
                if mlp.down_proj.bias is not None:
                    mlp.down_proj.bias.data[idx_tensor] = 0.0

            event = {
                "layer": li,
                "n_pruned": len(indices),
                "n_active_before": n_active_before,
                "n_active_after": mlp.n_active,
                "n_total": mlp.intermediate_size,
                "neuron_indices": indices,
                "neuron_scores": scores,
                "scores_min":  float(min(scores)),
                "scores_max":  float(max(scores)),
                "scores_mean": float(np.mean(scores)),
                "scores_std":  float(np.std(scores)) if len(scores) > 1 else 0.0,
                "ranks_in_layer": [layer_rank_map[li].get(ni, "") for ni in indices],
                "ranks_global":   [global_rank_map.get((li, ni), "") for ni in indices],
            }
            events.append(event)

        return events

    def prune_layer(
        self,
        model: nn.Module,
        tracker: NeuronEMATracker,
        layer_idx: int,
        target_n_remove: int,
        step: int,
    ) -> List[dict]:
        """
        단일 레이어(layer_idx)에서만 target_n_remove개 neuron을 제거.
        scan_method가 scan1/scan2/scan3일 때 ScanBasedPruner에서 호출.
        """
        base = get_base_model(model)
        layer = base.model.layers[layer_idx]
        mlp = layer.mlp
        if not isinstance(mlp, CaptureWrappedMLP):
            return []

        active_indices = mlp.prune_mask.nonzero(as_tuple=True)[0].cpu().tolist()
        if not active_indices:
            return []

        target_n_remove = min(target_n_remove, len(active_indices))
        scores = tracker.get_scores(layer_idx)

        # 오름차순 정렬 (낮은 score = 덜 중요)
        sorted_active = sorted(active_indices, key=lambda ni: scores[ni].item())
        to_remove = sorted_active[:target_n_remove]
        scores_removed = [scores[ni].item() for ni in to_remove]

        layer_rank_map = {ni: r + 1 for r, ni in enumerate(sorted_active)}
        global_rank_map = {ni: r + 1 for r, ni in enumerate(to_remove)}

        n_active_before = mlp.n_active
        idx_tensor = torch.tensor(to_remove, dtype=torch.long)

        mlp.prune_mask[idx_tensor] = False
        with torch.no_grad():
            mlp.gate_proj.weight.data[idx_tensor, :] = 0.0
            mlp.up_proj.weight.data[idx_tensor, :]   = 0.0
            mlp.down_proj.weight.data[:, idx_tensor] = 0.0
            if mlp.gate_proj.bias is not None:
                mlp.gate_proj.bias.data[idx_tensor] = 0.0
            if mlp.up_proj.bias is not None:
                mlp.up_proj.bias.data[idx_tensor] = 0.0
            if mlp.down_proj.bias is not None:
                mlp.down_proj.bias.data[idx_tensor] = 0.0

        return [{
            "layer": layer_idx,
            "n_pruned": len(to_remove),
            "n_active_before": n_active_before,
            "n_active_after": mlp.n_active,
            "n_total": mlp.intermediate_size,
            "neuron_indices": to_remove,
            "neuron_scores": scores_removed,
            "scores_min":  float(min(scores_removed)),
            "scores_max":  float(max(scores_removed)),
            "scores_mean": float(np.mean(scores_removed)),
            "scores_std":  float(np.std(scores_removed)) if len(scores_removed) > 1 else 0.0,
            "ranks_in_layer": [layer_rank_map.get(ni, "") for ni in to_remove],
            "ranks_global":   [global_rank_map.get(ni, "") for ni in to_remove],
        }]


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Loggers
# ═══════════════════════════════════════════════════════════════════════════════

class RegPruneLogger:
    """
    output_dir/reg_prune_metrics/ 하위에 모든 CSV 저장.

    reg_prune_metrics/
      step_metrics.csv    — 매 step: loss 3종, LR, EMA 통계, active neuron 현황, phase
      layer_stats.csv     — 매 step × layer: EMA 분포 (mean/std/min/p10/p25/p75/p90/max)
      eval_metrics.csv    — epoch별: eval_loss, eval_acc, active 현황, phase
      prune_events.csv    — pruning event × layer: drop 수, score 통계, before/after 현황
      neuron_activity.csv — pruning event 직후 전체 layer 활성화 현황 + EMA 분포
      neuron_drop_map.csv — 제거된 개별 neuron 위치·점수·랭크·비율
      plots/              — 시각화
    """

    def __init__(self, output_dir: str):
        from datetime import datetime as _dt
        self._dt = _dt
        self.metrics_dir = Path(output_dir) / "reg_prune_metrics"
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        (self.metrics_dir / "plots").mkdir(exist_ok=True)
        self._prune_event_id = 0   # pruning event 일련번호

        # ── step_metrics.csv ──────────────────────────────────────────────────
        # 매 log_interval step마다 기록
        # loss 3종, EMA score 통계 (mean/std/min/max), active neuron 현황, phase
        self._step_f = open(self.metrics_dir / "step_metrics.csv", "w", newline="")
        self._step_w = csv.DictWriter(self._step_f, fieldnames=[
            "step", "epoch", "phase", "timestamp",
            "ce_loss", "reg_loss", "total_loss",
            "learning_rate", "grad_norm",
            "active_neurons", "total_neurons", "active_ratio",
            "ema_score_mean", "ema_score_std", "ema_score_min", "ema_score_max",
            "total_removed", "target_removed", "prune_progress",
        ], lineterminator='\n')
        self._step_w.writeheader()

        # ── layer_stats.csv ───────────────────────────────────────────────────
        # 매 step × layer: EMA score 분포 (percentile 포함)
        self._lstats_f = open(self.metrics_dir / "layer_stats.csv", "w", newline="")
        self._lstats_w = csv.DictWriter(self._lstats_f, fieldnames=[
            "step", "epoch", "phase", "layer",
            "n_active", "n_total", "active_ratio",
            "ema_mean", "ema_std", "ema_min",
            "ema_p10", "ema_p25", "ema_p75", "ema_p90", "ema_max",
        ], lineterminator='\n')
        self._lstats_w.writeheader()

        # ── eval_metrics.csv ──────────────────────────────────────────────────
        # epoch별 eval 결과
        self._eval_f = open(self.metrics_dir / "eval_metrics.csv", "w", newline="")
        self._eval_w = csv.DictWriter(self._eval_f, fieldnames=[
            "epoch", "step", "phase",
            "eval_loss", "eval_acc",
            "active_neurons", "total_neurons", "active_ratio",
            "total_removed", "target_removed", "prune_progress",
        ], lineterminator='\n')
        self._eval_w.writeheader()

        # ── prune_events.csv ──────────────────────────────────────────────────
        # pruning event 발생 시, layer별 요약
        self._prune_f = open(self.metrics_dir / "prune_events.csv", "w", newline="")
        self._prune_w = csv.DictWriter(self._prune_f, fieldnames=[
            "prune_event_id", "step", "epoch", "layer",
            "n_pruned",
            "n_active_before", "n_active_after", "n_total",
            "active_ratio_before", "active_ratio_after",
            "score_min", "score_mean", "score_std", "score_max",
            "total_removed_so_far", "target_total", "prune_progress",
        ], lineterminator='\n')
        self._prune_w.writeheader()

        # ── neuron_activity.csv ───────────────────────────────────────────────
        # pruning event 직후 전체 layer 현황 (active 수 + EMA 분포)
        self._activity_f = open(self.metrics_dir / "neuron_activity.csv", "w", newline="")
        self._activity_w = csv.DictWriter(self._activity_f, fieldnames=[
            "prune_event_id", "step", "epoch", "layer",
            "n_active", "n_total", "active_ratio",
            "ema_mean", "ema_std", "ema_min", "ema_max",
        ], lineterminator='\n')
        self._activity_w.writeheader()

        # ── neuron_drop_map.csv ───────────────────────────────────────────────
        # 제거된 개별 neuron 정보
        self._dropmap_f = open(self.metrics_dir / "neuron_drop_map.csv", "w", newline="")
        self._dropmap_w = csv.DictWriter(self._dropmap_f, fieldnames=[
            "prune_event_id", "step", "epoch", "layer", "neuron_idx",
            "ema_score", "ema_rank_in_layer", "ema_rank_global",
            "n_active_before_in_layer", "pct_removed_this_event_in_layer",
        ], lineterminator='\n')
        self._dropmap_w.writeheader()

    def _r(self, v, n=8):
        """None-safe round."""
        return round(float(v), n) if v is not None else ""

    def log_step(self, step: int, epoch: float,
                 ce_loss: float, reg_loss: float, total_loss: float,
                 lr, grad_norm,
                 active_neurons: int, total_neurons: int,
                 ema_mean, ema_std, ema_min, ema_max,
                 phase: str,
                 total_removed: int = 0, target_removed: int = 0) -> None:
        ratio    = round(active_neurons / total_neurons, 6) if total_neurons > 0 else 0.0
        progress = round(total_removed / target_removed, 6) if target_removed > 0 else 0.0
        self._step_w.writerow({
            "step": step, "epoch": round(epoch, 4), "phase": phase,
            "timestamp": self._dt.now().strftime("%H:%M:%S"),
            "ce_loss":    self._r(ce_loss,    6),
            "reg_loss":   self._r(reg_loss,   6),
            "total_loss": self._r(total_loss, 6),
            "learning_rate": lr,
            "grad_norm":  self._r(grad_norm, 6) if grad_norm is not None else "",
            "active_neurons": active_neurons, "total_neurons": total_neurons,
            "active_ratio": ratio,
            "ema_score_mean": self._r(ema_mean),
            "ema_score_std":  self._r(ema_std),
            "ema_score_min":  self._r(ema_min),
            "ema_score_max":  self._r(ema_max),
            "total_removed": total_removed,
            "target_removed": target_removed,
            "prune_progress": progress,
        })
        self._step_f.flush()

    def log_layer_stats(self, step: int, epoch: float,
                        layer_data: list, phase: str) -> None:
        """layer_data: [(layer_idx, n_active, n_total, ema_scores_active_np)]"""
        ep = round(epoch, 4)
        for li, n_active, n_total, scores_arr in layer_data:
            ratio = round(n_active / n_total, 6) if n_total > 0 else 0.0
            if scores_arr is not None and len(scores_arr) > 0:
                row = {
                    "ema_mean": self._r(np.mean(scores_arr)),
                    "ema_std":  self._r(np.std(scores_arr)),
                    "ema_min":  self._r(np.min(scores_arr)),
                    "ema_p10":  self._r(np.percentile(scores_arr, 10)),
                    "ema_p25":  self._r(np.percentile(scores_arr, 25)),
                    "ema_p75":  self._r(np.percentile(scores_arr, 75)),
                    "ema_p90":  self._r(np.percentile(scores_arr, 90)),
                    "ema_max":  self._r(np.max(scores_arr)),
                }
            else:
                row = {k: "" for k in ["ema_mean","ema_std","ema_min",
                                        "ema_p10","ema_p25","ema_p75","ema_p90","ema_max"]}
            self._lstats_w.writerow({
                "step": step, "epoch": ep, "phase": phase, "layer": li,
                "n_active": n_active, "n_total": n_total, "active_ratio": ratio,
                **row,
            })
        self._lstats_f.flush()

    def log_eval(self, epoch: float, step: int, phase: str,
                 eval_loss: float, eval_acc: float,
                 active_neurons: int, total_neurons: int,
                 total_removed: int = 0, target_removed: int = 0) -> None:
        ratio    = round(active_neurons / total_neurons, 6) if total_neurons > 0 else 0.0
        progress = round(total_removed / target_removed, 6) if target_removed > 0 else 0.0
        self._eval_w.writerow({
            "epoch": round(epoch, 4), "step": step, "phase": phase,
            "eval_loss": self._r(eval_loss, 6), "eval_acc": self._r(eval_acc, 6),
            "active_neurons": active_neurons, "total_neurons": total_neurons,
            "active_ratio": ratio,
            "total_removed": total_removed,
            "target_removed": target_removed,
            "prune_progress": progress,
        })
        self._eval_f.flush()

    def log_prune(self, step: int, epoch: float,
                  events: list, tracker: "NeuronEMATracker",
                  layer_active_after: Dict[int, tuple],
                  total_removed_so_far: int = 0, target_total: int = 0) -> None:
        """
        events            : NeuronPruner.prune() 반환 리스트
        tracker           : EMA score 접근용
        layer_active_after: {layer_idx: (n_active, n_total)}  — prune 후 현황
        """
        self._prune_event_id += 1
        eid = self._prune_event_id
        ep  = round(epoch, 4)
        prog = round(total_removed_so_far / target_total, 6) if target_total > 0 else 0.0

        for ev in events:
            n_tot    = ev["n_total"]
            n_before = ev["n_active_before"]
            n_after  = ev["n_active_after"]
            self._prune_w.writerow({
                "prune_event_id": eid, "step": step, "epoch": ep,
                "layer": ev["layer"], "n_pruned": ev["n_pruned"],
                "n_active_before": n_before, "n_active_after": n_after,
                "n_total": n_tot,
                "active_ratio_before": round(n_before / n_tot, 6),
                "active_ratio_after":  round(n_after  / n_tot, 6),
                "score_min":  self._r(ev["scores_min"]),
                "score_mean": self._r(ev["scores_mean"]),
                "score_std":  self._r(ev["scores_std"]),
                "score_max":  self._r(ev["scores_max"]),
                "total_removed_so_far": total_removed_so_far,
                "target_total": target_total,
                "prune_progress": prog,
            })

            # neuron_drop_map
            ranks_in_layer = ev.get("ranks_in_layer", [])
            ranks_global   = ev.get("ranks_global",   [])
            n_pruned_this  = ev["n_pruned"]
            pct_removed    = round(n_pruned_this / n_before * 100, 4) if n_before > 0 else 0.0
            for k, (ni, sc) in enumerate(zip(ev.get("neuron_indices", []),
                                             ev.get("neuron_scores",  []))):
                self._dropmap_w.writerow({
                    "prune_event_id": eid, "step": step, "epoch": ep,
                    "layer": ev["layer"], "neuron_idx": ni,
                    "ema_score": self._r(sc),
                    "ema_rank_in_layer": ranks_in_layer[k] if k < len(ranks_in_layer) else "",
                    "ema_rank_global":   ranks_global[k]   if k < len(ranks_global)   else "",
                    "n_active_before_in_layer": n_before,
                    "pct_removed_this_event_in_layer": pct_removed,
                })
        self._prune_f.flush()
        self._dropmap_f.flush()

        # neuron_activity: prune 후 전체 layer 현황 + EMA 분포
        for li, (n_active, n_total) in sorted(layer_active_after.items()):
            scores_arr = None
            if tracker is not None and li in tracker.scores and tracker.initialized.get(li, False):
                # active neuron의 EMA scores
                from torch import tensor as _t
                # layer_active_after의 mlp는 이미 prune된 상태이므로 tracker에서 직접 가져옴
                scores_all = tracker.scores[li].numpy()
                # active mask는 여기서 재구성 불가 → 전체 score 사용 (비제거 neuron도 포함)
                scores_arr = scores_all
            if scores_arr is not None and len(scores_arr) > 0:
                act_row = {
                    "ema_mean": self._r(np.mean(scores_arr)),
                    "ema_std":  self._r(np.std(scores_arr)),
                    "ema_min":  self._r(np.min(scores_arr)),
                    "ema_max":  self._r(np.max(scores_arr)),
                }
            else:
                act_row = {"ema_mean": "", "ema_std": "", "ema_min": "", "ema_max": ""}
            self._activity_w.writerow({
                "prune_event_id": eid, "step": step, "epoch": ep,
                "layer": li, "n_active": n_active, "n_total": n_total,
                "active_ratio": round(n_active / n_total, 6),
                **act_row,
            })
        self._activity_f.flush()

    def close(self) -> None:
        for f in (self._step_f, self._lstats_f, self._eval_f,
                  self._prune_f, self._activity_f, self._dropmap_f):
            f.close()


# ═══════════════════════════════════════════════════════════════════════════════
# 6. MC Accuracy (eval 콜백용)
# ═══════════════════════════════════════════════════════════════════════════════

EVAL_CONFIGS = {
    "piqa": {
        "format": lambda d: (
            f"Question: {d['goal']}\nChoices:\nA. {d['sol1']}\nB. {d['sol2']}\nAnswer:"
        ),
        "gold": lambda d: "A" if d["label"] == 0 else "B",
        "options": ["A", "B"],
    },
    "lex_glue": {
        "format": lambda d: (
            f"Question: {d['context']}\nChoices:\n"
            f"A. {d['endings'][0]}\nB. {d['endings'][1]}\n"
            f"C. {d['endings'][2]}\nD. {d['endings'][3]}\nE. {d['endings'][4]}\nAnswer:"
        ),
        "gold": lambda d: OPTION_MAP_5[d["label"]],
        "options": ["A", "B", "C", "D", "E"],
    },
    "medmcqa": {
        "format": lambda d: (
            f"Question: {d['question']}\nChoices:\n"
            f"A. {d['opa']}\nB. {d['opb']}\nC. {d['opc']}\nD. {d['opd']}\nAnswer:"
        ),
        "gold": lambda d: OPTION_MAP_4[d["cop"]],
        "options": ["A", "B", "C", "D"],
    },
}


def compute_mc_accuracy(model, raw_eval, tokenizer, dataset_name,
                         max_length=512, n_samples=400) -> float:
    cfg = EVAL_CONFIGS[dataset_name]
    base = get_base_model(model)
    device = next(base.parameters()).device
    option_ids = {
        o: tokenizer(f" {o}", add_special_tokens=False).input_ids[-1]
        for o in cfg["options"]
    }
    correct = total = 0
    base.eval()
    with torch.no_grad():
        for doc in raw_eval:
            if total >= n_samples:
                break
            prompt = cfg["format"](doc)
            gold   = cfg["gold"](doc)
            inputs = tokenizer(prompt, return_tensors="pt",
                               truncation=True, max_length=max_length)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = base(**inputs).logits[0, -1, :]
            pred = max(cfg["options"], key=lambda o: logits[option_ids[o]].item())
            correct += pred == gold
            total += 1
    base.train()
    return correct / total if total > 0 else 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Custom Trainer
# ═══════════════════════════════════════════════════════════════════════════════

class RegPruneTrainer(Trainer):
    """
    compute_loss에서:
      - reg 구간: L = CE + λ · mean over layers of mean(|z^(l)|)
      - recovery 구간: L = CE
    """

    def __init__(self, *args,
                 lambda_l1: float = 1e-4,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_l1 = lambda_l1
        self.use_reg = True          # 콜백이 제어
        self._last_ce_loss  = 0.0
        self._last_reg_loss = 0.0

    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):
        outputs = model(**inputs)
        ce_loss = outputs.loss

        reg_loss = ce_loss.new_zeros(())
        if self.use_reg:
            base = get_base_model(model)
            n_layers = 0
            for layer in base.model.layers:
                mlp = layer.mlp
                if isinstance(mlp, CaptureWrappedMLP) and mlp._z_for_reg is not None:
                    # L1 on active neurons only
                    z = mlp._z_for_reg
                    if not mlp.prune_mask.all():
                        z = z * mlp.prune_mask.to(z.dtype)
                    reg_loss = reg_loss + z.abs().mean()
                    n_layers += 1
            if n_layers > 0:
                reg_loss = reg_loss / n_layers

        total_loss = ce_loss + self.lambda_l1 * reg_loss

        self._last_ce_loss  = ce_loss.item()
        self._last_reg_loss = reg_loss.item()

        return (total_loss, outputs) if return_outputs else total_loss


# ═══════════════════════════════════════════════════════════════════════════════
# 8. Callbacks
# ═══════════════════════════════════════════════════════════════════════════════

class PhaseController(TrainerCallback):
    """
    epoch에 따라 reg / pruning 활성화 여부 제어.

    Method A: reg는 항상 ON, pruning은 prune_start_epoch부터
    Method B: reg + pruning 모두 epoch 1부터 ON
    Recovery: reg OFF, pruning OFF (마지막 recovery_epochs)
    """

    def __init__(self, trainer: RegPruneTrainer, method: str,
                 total_epochs: int, recovery_epochs: int,
                 prune_start_epoch: int):
        self.trainer = trainer
        self.method = method
        self.recovery_start_epoch = total_epochs - recovery_epochs + 1
        self.prune_start_epoch = 1 if method == "B" else prune_start_epoch
        self.is_pruning_active = False
        self.is_recovery = False

    def on_epoch_begin(self, args, state, control, **kwargs):
        current_epoch = int(state.epoch) + 1   # 1-indexed

        # Recovery 구간 진입
        if current_epoch >= self.recovery_start_epoch:
            if not self.is_recovery:
                self.is_recovery = True
                self.trainer.use_reg = False
                self.is_pruning_active = False
                if args.local_rank in (-1, 0):
                    print(f"\n[Phase] Epoch {current_epoch}: "
                          f"Recovery 시작 (reg OFF, prune OFF)")
            return

        # Pruning 구간 진입
        if current_epoch >= self.prune_start_epoch:
            if not self.is_pruning_active:
                self.is_pruning_active = True
                if args.local_rank in (-1, 0):
                    print(f"\n[Phase] Epoch {current_epoch}: "
                          f"Pruning 시작 (reg ON + step prune ON)")

    def get_phase(self) -> str:
        if self.is_recovery:
            return "recovery"
        if self.is_pruning_active:
            return "reg+prune"
        return "reg_only"


class ProgressivePruneCallback(TrainerCallback):
    """
    매 prune_interval_steps마다 EMA score 기반으로 neuron 영구 제거.
    선형 스케줄: 전체 prune window에 걸쳐 균등하게 target 달성.
    """

    def __init__(self, trainer: RegPruneTrainer,
                 phase_ctrl: PhaseController,
                 tracker: NeuronEMATracker,
                 pruner: NeuronPruner,
                 logger: RegPruneLogger,
                 total_neurons: int,
                 prune_target_ratio: float,
                 prune_interval_steps: int,
                 total_prune_steps: int,       # 전체 prune window 스텝 수
                 scan_based_pruner=None,       # ScanBasedPruner | None
                 scan_batches=None):           # list of batch dicts
        self.trainer = trainer
        self.phase_ctrl = phase_ctrl
        self.tracker = tracker
        self.pruner = pruner
        self.logger = logger
        self.scan_based_pruner = scan_based_pruner
        self.scan_batches = scan_batches or []
        self.target_remove = int(total_neurons * prune_target_ratio)
        self.prune_interval = prune_interval_steps
        # 전체 prune 이벤트 횟수 (몇 번에 나눠 제거할지)
        n_events = max(1, total_prune_steps // prune_interval_steps)
        self.per_event = max(1, self.target_remove // n_events)
        self.total_removed = 0
        print(f"[PruneSchedule] target={self.target_remove} neurons, "
              f"per_event={self.per_event}, n_events≈{n_events}, "
              f"scan={'OFF' if scan_based_pruner is None else scan_based_pruner.scan_method}")

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is None:
            return

        # EMA 업데이트 (global rank 0만)
        if args.process_index in (-1, 0):
            self.tracker.update(model)

        # pruning 구간이 아니면 스킵
        if not self.phase_ctrl.is_pruning_active or self.phase_ctrl.is_recovery:
            return

        # prune_interval마다 pruning
        if state.global_step % self.prune_interval != 0:
            return

        # 아직 제거할 게 남아있으면
        remaining_to_remove = self.target_remove - self.total_removed
        if remaining_to_remove <= 0:
            return

        n_this_event = min(self.per_event, remaining_to_remove)

        if args.process_index == 0:
            device = next(get_base_model(model).parameters()).device

            if self.scan_based_pruner is not None and self.scan_batches:
                _, drop_costs = scan_layer_drop_costs(
                    model, self.scan_batches, device)
                events = self.scan_based_pruner.prune(
                    model=model,
                    tracker=self.tracker,
                    pruner=self.pruner,
                    n_this_event=n_this_event,
                    step=state.global_step,
                    drop_costs=drop_costs,
                    remaining_to_remove=remaining_to_remove,
                )
            else:
                events = self.pruner.prune(
                    model=model,
                    tracker=self.tracker,
                    target_n_remove=n_this_event,
                    step=state.global_step,
                )

            actual_removed = sum(ev["n_pruned"] for ev in events)
            self.total_removed += actual_removed
            active_now = self.tracker.total_active(model)
            total = self.tracker.total_neurons(model)

            _base = get_base_model(model)
            layer_active_after = {}
            for i, layer in enumerate(_base.model.layers):
                if isinstance(layer.mlp, CaptureWrappedMLP):
                    layer_active_after[i] = (layer.mlp.n_active, layer.mlp.intermediate_size)
            self.logger.log_prune(
                step=state.global_step,
                epoch=state.epoch or 0.0,
                events=events,
                tracker=self.tracker,
                layer_active_after=layer_active_after,
                total_removed_so_far=self.total_removed,
                target_total=self.target_remove,
            )

            layer_summary = {ev["layer"]: ev["n_pruned"] for ev in events}
            print(f"\n[Prune] step={state.global_step}  "
                  f"removed={actual_removed}  total_removed={self.total_removed}/{self.target_remove}  "
                  f"active={active_now}/{total} ({100*active_now/total:.1f}%)")
            for li, n in sorted(layer_summary.items()):
                print(f"         layer{li:2d}: -{n:4d} neurons")

        # DDP: mask 동기화 (rank 0 → 나머지)
        if dist.is_available() and dist.is_initialized():
            base = get_base_model(model)
            for layer in base.model.layers:
                if isinstance(layer.mlp, CaptureWrappedMLP):
                    dist.broadcast(layer.mlp.prune_mask.float(), src=0)
                    # float로 broadcast 후 bool로 변환
                    layer.mlp.prune_mask = layer.mlp.prune_mask.bool()


class StepMetricsCallback(TrainerCallback):
    """step_metrics.csv + layer_stats.csv 기록."""

    def __init__(self, trainer: RegPruneTrainer,
                 phase_ctrl: PhaseController,
                 tracker: NeuronEMATracker,
                 logger: RegPruneLogger,
                 prune_cb: "ProgressivePruneCallback",
                 log_interval: int = 10):
        self.trainer = trainer
        self.phase_ctrl = phase_ctrl
        self.tracker = tracker
        self.logger = logger
        self.prune_cb = prune_cb
        self.log_interval = log_interval

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or args.process_index != 0:
            return
        if state.global_step % self.log_interval != 0:
            return
        loss = logs.get("loss")
        if loss is None:
            return

        base = get_base_model(self.trainer.model)
        active = total = 0
        layer_data = []
        all_active_scores = []

        for i, layer in enumerate(base.model.layers):
            mlp = layer.mlp
            if not isinstance(mlp, CaptureWrappedMLP):
                continue
            n_active = mlp.n_active
            n_total  = mlp.intermediate_size
            active += n_active
            total  += n_total

            scores = self.tracker.scores.get(i)
            if scores is not None and self.tracker.initialized.get(i, False):
                active_idx = mlp.prune_mask.cpu().nonzero(as_tuple=True)[0]
                scores_active = scores[active_idx].numpy()
                all_active_scores.append(scores_active)
            else:
                scores_active = None
            layer_data.append((i, n_active, n_total, scores_active))

        # global EMA stats
        if all_active_scores:
            combined = np.concatenate(all_active_scores)
            ema_mean = float(np.mean(combined))
            ema_std  = float(np.std(combined))
            ema_min  = float(np.min(combined))
            ema_max  = float(np.max(combined))
        else:
            ema_mean = ema_std = ema_min = ema_max = None

        phase = self.phase_ctrl.get_phase()
        total_removed = self.prune_cb.total_removed if self.prune_cb else 0
        target_removed = self.prune_cb.target_remove if self.prune_cb else 0

        self.logger.log_step(
            step=state.global_step,
            epoch=state.epoch or 0.0,
            ce_loss=self.trainer._last_ce_loss,
            reg_loss=self.trainer._last_reg_loss,
            total_loss=loss,
            lr=logs.get("learning_rate"),
            grad_norm=logs.get("grad_norm"),
            active_neurons=active,
            total_neurons=total,
            ema_mean=ema_mean, ema_std=ema_std,
            ema_min=ema_min,   ema_max=ema_max,
            phase=phase,
            total_removed=total_removed,
            target_removed=target_removed,
        )
        self.logger.log_layer_stats(
            step=state.global_step,
            epoch=state.epoch or 0.0,
            layer_data=layer_data,
            phase=phase,
        )


class EvalAccCallback(TrainerCallback):
    """epoch 종료 시 MC accuracy 계산."""

    def __init__(self, trainer: RegPruneTrainer,
                 phase_ctrl: PhaseController,
                 logger: RegPruneLogger,
                 prune_cb: "ProgressivePruneCallback",
                 raw_eval, tokenizer, dataset_name,
                 max_length=512, n_samples=400):
        self.trainer = trainer
        self.phase_ctrl = phase_ctrl
        self.logger = logger
        self.prune_cb = prune_cb
        self.raw_eval = raw_eval
        self.tokenizer = tokenizer
        self.dataset_name = dataset_name
        self.max_length = max_length
        self.n_samples = n_samples

    def on_evaluate(self, args, state, control, model=None, metrics=None, **kwargs):
        if args.process_index != 0 or model is None:
            return
        eval_loss = (metrics or {}).get("eval_loss")
        if eval_loss is None:
            return

        acc = compute_mc_accuracy(model, self.raw_eval, self.tokenizer,
                                  self.dataset_name, self.max_length, self.n_samples)
        base = get_base_model(model)
        active = total = 0
        for layer in base.model.layers:
            if isinstance(layer.mlp, CaptureWrappedMLP):
                active += layer.mlp.n_active
                total  += layer.mlp.intermediate_size

        phase = self.phase_ctrl.get_phase()
        total_removed  = self.prune_cb.total_removed  if self.prune_cb else 0
        target_removed = self.prune_cb.target_remove  if self.prune_cb else 0

        self.logger.log_eval(
            epoch=state.epoch or 0.0,
            step=state.global_step,
            phase=phase,
            eval_loss=eval_loss,
            eval_acc=acc,
            active_neurons=active,
            total_neurons=total,
            total_removed=total_removed,
            target_removed=target_removed,
        )

        print(f"\n[Eval] epoch={state.epoch:.1f}  "
              f"acc={acc*100:.2f}%  loss={eval_loss:.4f}  "
              f"active={active}/{total} ({100*active/total:.1f}%)  "
              f"phase={phase}")

# 10. Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = HfArgumentParser((RegPruneArguments, TrainingArguments))
    rp_args, training_args = parser.parse_args_into_dataclasses()

    is_main = training_args.process_index == 0

    # ── 데이터 로드 ──────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(rp_args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_train, raw_eval = load_mc_dataset(rp_args.dataset)
    fmt_fn = FORMAT_FN[rp_args.dataset]
    fields = DATASET_FIELDS[rp_args.dataset]
    train_ds = raw_train.map(
        lambda x: preprocess(x, tokenizer, rp_args.max_length, fmt_fn, fields),
        batched=True, remove_columns=raw_train.column_names,
    )
    eval_ds = raw_eval.map(
        lambda x: preprocess(x, tokenizer, rp_args.max_length, fmt_fn, fields),
        batched=True, remove_columns=raw_eval.column_names,
    )

    # ── 모델 로드 + MLP 주입 ─────────────────────────────────────────────────
    model = AutoModelForCausalLM.from_pretrained(
        rp_args.model_name_or_path,
        torch_dtype=torch.float16 if not torch.cuda.is_bf16_supported() else torch.bfloat16,
    )
    use_grad_scoring = rp_args.scoring_method in ("grad_act", "grad_act_layer_norm")
    inject_capture_mlps(model, use_grad_scoring=use_grad_scoring)

    # ── Phase 설정 계산 ───────────────────────────────────────────────────────
    total_epochs    = int(training_args.num_train_epochs)
    recovery_epochs = rp_args.recovery_epochs
    prune_end_epoch = total_epochs - recovery_epochs   # 마지막 pruning epoch

    # 총 neuron 수
    total_neurons = sum(
        layer.mlp.intermediate_size
        for layer in model.model.layers
        if isinstance(layer.mlp, CaptureWrappedMLP)
    )

    # prune window step 수 추정 (대략)
    n_train = len(train_ds)
    steps_per_epoch = math.ceil(
        n_train / (training_args.per_device_train_batch_size *
                   max(1, training_args.world_size) *
                   training_args.gradient_accumulation_steps)
    )
    prune_start_epoch = 1 if rp_args.method == "B" else rp_args.prune_start_epoch
    prune_window_steps = (prune_end_epoch - prune_start_epoch + 1) * steps_per_epoch

    if is_main:
        print(f"\n{'='*60}")
        print(f"  Reg-Prune Training")
        print(f"  method          : {rp_args.method}")
        print(f"  total_epochs    : {total_epochs}")
        print(f"  recovery_epochs : {recovery_epochs}  (epochs {prune_end_epoch+1}~{total_epochs})")
        print(f"  prune_start     : epoch {prune_start_epoch}")
        print(f"  lambda_l1       : {rp_args.lambda_l1}")
        print(f"  prune_target    : {rp_args.prune_target_ratio*100:.0f}%  "
              f"({int(total_neurons * rp_args.prune_target_ratio):,} / {total_neurons:,} neurons)")
        print(f"  scoring_method  : {rp_args.scoring_method}")
        print(f"  scan_method     : {rp_args.scan_method}")
        print(f"  prune_interval  : every {rp_args.prune_interval_steps} steps")
        print(f"  steps/epoch     : ~{steps_per_epoch}")
        print(f"  prune_window    : ~{prune_window_steps} steps")
        print(f"{'='*60}\n")

    # ── Helper 인스턴스 생성 ──────────────────────────────────────────────────
    tracker = NeuronEMATracker(model, alpha=rp_args.ema_alpha,
                              scoring_method=rp_args.scoring_method)
    pruner  = NeuronPruner()
    logger  = RegPruneLogger(training_args.output_dir) if is_main else None

    # ── Scan 설정 ─────────────────────────────────────────────────────────────
    data_collate_fn = lambda batch: collate_fn(batch, tokenizer)
    if rp_args.scan_method != "none":
        scan_batches = collect_scan_batches(
            eval_ds,
            collate_fn=data_collate_fn,
            n_batches=rp_args.scan_n_batches,
            batch_size=training_args.per_device_eval_batch_size,
        )
        scan_based_pruner = ScanBasedPruner(
            scan_method=rp_args.scan_method,
            scan3_fraction=rp_args.scan3_fraction,
        )
        if is_main:
            print(f"[Scan] {len(scan_batches)} batches 수집 완료 "
                  f"(method={rp_args.scan_method}, "
                  f"n_batches={rp_args.scan_n_batches})")
    else:
        scan_batches = []
        scan_based_pruner = None

    # ── Trainer 생성 ─────────────────────────────────────────────────────────
    trainer = RegPruneTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collate_fn,
        lambda_l1=rp_args.lambda_l1,
    )

    # ── Callbacks 등록 ────────────────────────────────────────────────────────
    phase_ctrl = PhaseController(
        trainer=trainer,
        method=rp_args.method,
        total_epochs=total_epochs,
        recovery_epochs=recovery_epochs,
        prune_start_epoch=rp_args.prune_start_epoch,
    )

    prune_cb = ProgressivePruneCallback(
        trainer=trainer,
        phase_ctrl=phase_ctrl,
        tracker=tracker,
        pruner=pruner,
        logger=logger,
        total_neurons=total_neurons,
        prune_target_ratio=rp_args.prune_target_ratio,
        prune_interval_steps=rp_args.prune_interval_steps,
        total_prune_steps=prune_window_steps,
        scan_based_pruner=scan_based_pruner,
        scan_batches=scan_batches,
    )

    callbacks = [phase_ctrl, prune_cb]

    if is_main and logger:
        callbacks.append(StepMetricsCallback(
            trainer=trainer, phase_ctrl=phase_ctrl,
            tracker=tracker, logger=logger,
            prune_cb=prune_cb,
            log_interval=rp_args.log_interval_steps,
        ))
        callbacks.append(EvalAccCallback(
            trainer=trainer, phase_ctrl=phase_ctrl,
            logger=logger, prune_cb=prune_cb,
            raw_eval=raw_eval, tokenizer=tokenizer,
            dataset_name=rp_args.dataset,
            max_length=rp_args.max_length,
            n_samples=rp_args.n_eval_samples,
        ))

    for cb in callbacks:
        trainer.add_callback(cb)

    # ── 학습 ─────────────────────────────────────────────────────────────────
    trainer.train()

    # ── 최종 mask 저장 ────────────────────────────────────────────────────────
    if is_main and logger:
        final_mask = {}
        for i, layer in enumerate(model.model.layers):
            if isinstance(layer.mlp, CaptureWrappedMLP):
                final_mask[str(i)] = {
                    "active_indices": layer.mlp.prune_mask.nonzero(as_tuple=True)[0]
                                          .cpu().tolist(),
                    "n_active": layer.mlp.n_active,
                    "n_total": layer.mlp.intermediate_size,
                }
        mask_path = Path(training_args.output_dir) / "reg_prune_metrics" / "final_prune_mask.json"
        with open(mask_path, "w") as f:
            json.dump(final_mask, f, indent=2)
        print(f"\n[Done] 최종 mask 저장: {mask_path}")

        # ── 시각화 생성 ───────────────────────────────────────────────────────
        print("\n[Plot] 시각화 생성 중...")
        import subprocess
        _plot_script = Path(_HERE) / ".." / "viz" / "plot_reg_prune.py"
        subprocess.run(
            [sys.executable, str(_plot_script),
             "--output_dir", training_args.output_dir],
            check=False,
        )

        logger.close()


if __name__ == "__main__":
    main()
