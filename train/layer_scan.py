"""
layer_scan.py — TrimLLM-style MLP layer importance scanning for neuron pruning.

각 transformer layer의 MLP를 임시로 zero-out 하고 eval loss 증가량을 측정.
drop_cost가 낮은 레이어 = "제거해도 덜 아픈" 레이어 → neuron 제거를 집중.

scan_method:
  scan1  이벤트 전체 budget → drop_cost 최소 레이어 하나에 집중
  scan2  budget을 1/drop_cost 비례로 전체 레이어에 분배
  scan3  drop_cost 최소 레이어에서 max(budget, scan3_fraction×n_active) 공격적 제거

이 파일은 train_reg_prune.py와 순환 import 없이 독립적으로 동작.
(CaptureWrappedMLP를 import하지 않고 duck-typing으로 감지)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple


# ── duck-typing 헬퍼 ─────────────────────────────────────────────────────────

def _is_capture_mlp(mlp) -> bool:
    """CaptureWrappedMLP 인스턴스인지 duck-typing으로 확인."""
    return hasattr(mlp, "prune_mask") and hasattr(mlp, "_z_abs_mean")


def _get_base(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


# ── 임시 weight 조작 ─────────────────────────────────────────────────────────

def _zero_mlp(mlp) -> dict:
    """MLP weight를 0으로 만들고 원본을 저장해 반환."""
    saved: dict = {}
    for name in ("gate_proj", "up_proj", "down_proj"):
        proj = getattr(mlp, name)
        saved[f"{name}_w"] = proj.weight.data.clone()
        proj.weight.data.zero_()
        if proj.bias is not None:
            saved[f"{name}_b"] = proj.bias.data.clone()
            proj.bias.data.zero_()
    return saved


def _restore_mlp(mlp, saved: dict) -> None:
    """저장된 weight를 MLP에 복원."""
    for name in ("gate_proj", "up_proj", "down_proj"):
        proj = getattr(mlp, name)
        proj.weight.data.copy_(saved[f"{name}_w"])
        if proj.bias is not None:
            proj.bias.data.copy_(saved[f"{name}_b"])


# ── eval loss 계산 ───────────────────────────────────────────────────────────

def _eval_loss(model: nn.Module, batches: list, device) -> float:
    """사전 수집된 CPU batch 리스트에서 평균 loss 계산."""
    base = _get_base(model)
    base.eval()
    total = 0.0
    with torch.no_grad():
        for batch in batches:
            b = {k: v.to(device) for k, v in batch.items()}
            total += base(**b).loss.item()
    base.train()
    return total / len(batches) if batches else float("inf")


# ── 핵심 scan ────────────────────────────────────────────────────────────────

def scan_layer_drop_costs(
    model: nn.Module,
    eval_batches: list,
    device,
) -> Tuple[float, Dict[int, float]]:
    """
    각 레이어 MLP를 임시 zero-out → eval loss 측정 → 복원.

    Returns:
        baseline_loss  float
        drop_costs     {layer_idx: loss_increase}  낮을수록 제거 안전
    """
    base = _get_base(model)
    baseline = _eval_loss(model, eval_batches, device)

    drop_costs: Dict[int, float] = {}
    for i, layer in enumerate(base.model.layers):
        mlp = layer.mlp
        if not _is_capture_mlp(mlp):
            continue
        saved = _zero_mlp(mlp)
        loss = _eval_loss(model, eval_batches, device)
        _restore_mlp(mlp, saved)
        drop_costs[i] = max(0.0, loss - baseline)   # 음수 방지 (float 노이즈)

    return baseline, drop_costs


# ── scan 배치 수집 ───────────────────────────────────────────────────────────

def collect_scan_batches(
    eval_dataset,
    collate_fn,
    n_batches: int,
    batch_size: int = 4,
) -> list:
    """
    eval_dataset에서 n_batches개 배치 수집 (CPU tensor).
    scan 중 반복 사용할 용도이므로 작을수록 오버헤드가 적다.
    """
    from torch.utils.data import DataLoader
    loader = DataLoader(
        eval_dataset, batch_size=batch_size,
        shuffle=False, collate_fn=collate_fn,
    )
    batches = []
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        batches.append({k: v.cpu() for k, v in batch.items()})
    return batches


# ── scan 기반 pruner ─────────────────────────────────────────────────────────

class ScanBasedPruner:
    """
    NeuronPruner.prune_layer()를 scan drop_cost로 guided하여 호출.

    scan_method:
      scan1  전체 budget → drop_cost 최소 레이어 1개
      scan2  budget을 1/drop_cost 가중치로 레이어 분배
      scan3  drop_cost 최소 레이어에서 max(budget, fraction×n_active) 제거
    """

    def __init__(self, scan_method: str, scan3_fraction: float = 0.15):
        assert scan_method in ("scan1", "scan2", "scan3"), \
            f"Unknown scan_method: {scan_method!r}"
        self.scan_method = scan_method
        self.scan3_fraction = scan3_fraction

    def prune(
        self,
        model: nn.Module,
        tracker,                        # NeuronEMATracker (duck-typed)
        pruner,                         # NeuronPruner (duck-typed)
        n_this_event: int,
        step: int,
        drop_costs: Dict[int, float],
        remaining_to_remove: int,       # 전체 target 초과 방지용 hard cap
    ) -> list:
        if self.scan_method == "scan1":
            return self._scan1(model, tracker, pruner,
                               n_this_event, step, drop_costs)
        elif self.scan_method == "scan2":
            return self._scan2(model, tracker, pruner,
                               n_this_event, step, drop_costs)
        else:  # scan3
            return self._scan3(model, tracker, pruner,
                               n_this_event, step, drop_costs, remaining_to_remove)

    # ── scan1: 전체 budget → 가장 안전한 단일 레이어 ─────────────────────────

    def _scan1(self, model, tracker, pruner, n_this_event, step, drop_costs):
        base = _get_base(model)
        sorted_layers = sorted(drop_costs, key=lambda li: drop_costs[li])  # 오름차순

        # active neuron이 충분한 레이어 중 가장 안전한 것 선택
        best = None
        for li in sorted_layers:
            mlp = base.model.layers[li].mlp
            if _is_capture_mlp(mlp) and mlp.n_active >= n_this_event:
                best = li
                break
        if best is None:
            best = sorted_layers[0]   # fallback

        print(f"  [scan1] selected layer={best}  "
              f"drop_cost={drop_costs[best]:.4f}")

        return pruner.prune_layer(
            model=model, tracker=tracker,
            layer_idx=best,
            target_n_remove=n_this_event,
            step=step,
        )

    # ── scan2: budget을 1/drop_cost 비례로 분배 ──────────────────────────────

    def _scan2(self, model, tracker, pruner, n_this_event, step, drop_costs):
        base = _get_base(model)
        eps = 1e-6
        inv = {li: 1.0 / max(c, eps) for li, c in drop_costs.items()}
        total_inv = sum(inv.values())

        # 정수 budget 할당 (반올림 보정 포함)
        budgets: Dict[int, int] = {
            li: int(round(n_this_event * w / total_inv))
            for li, w in inv.items()
        }
        diff = n_this_event - sum(budgets.values())
        if diff != 0:
            top = max(inv, key=lambda li: inv[li])
            budgets[top] = max(0, budgets[top] + diff)

        top3 = sorted(drop_costs, key=lambda li: drop_costs[li])[:3]
        print(f"  [scan2] budget dist — "
              + ", ".join(f"L{li}:{budgets.get(li,0)}" for li in top3))

        events = []
        for li, budget in budgets.items():
            if budget <= 0:
                continue
            mlp = base.model.layers[li].mlp
            if not _is_capture_mlp(mlp) or mlp.n_active == 0:
                continue
            budget = min(budget, mlp.n_active)
            evs = pruner.prune_layer(
                model=model, tracker=tracker,
                layer_idx=li,
                target_n_remove=budget,
                step=step,
            )
            events.extend(evs)
        return events

    # ── scan3: 가장 안전한 레이어에서 공격적 제거 ────────────────────────────

    def _scan3(self, model, tracker, pruner, n_this_event, step,
               drop_costs, remaining_to_remove):
        base = _get_base(model)
        sorted_layers = sorted(drop_costs, key=lambda li: drop_costs[li])
        best = sorted_layers[0]
        mlp = base.model.layers[best].mlp

        # max(scheduled_budget, fraction × 남은 active neuron), but ≤ hard cap
        aggressive = max(n_this_event,
                         int(mlp.n_active * self.scan3_fraction))
        aggressive = min(aggressive, mlp.n_active, remaining_to_remove)

        print(f"  [scan3] selected layer={best}  "
              f"drop_cost={drop_costs[best]:.4f}  "
              f"removing={aggressive} (fraction={self.scan3_fraction})")

        return pruner.prune_layer(
            model=model, tracker=tracker,
            layer_idx=best,
            target_n_remove=aggressive,
            step=step,
        )
