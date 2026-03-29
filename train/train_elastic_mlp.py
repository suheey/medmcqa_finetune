"""
train_elastic_mlp.py — Elastic Block-Pruning (MLP Width Masking) 학습
────────────────────────────────────────────────────────────────────────────────
Phase 2: Soft Masking
  - MLP intermediate 차원마다 learnable scalar mask (α ≥ 0)
  - Loss = CE + λ × Σ|clamp(α, 0)|  (L1 penalty → 불필요 차원 → 0)
  - 학습 중 어떤 차원이 도메인에 불필요한지 자동으로 판별

Phase 3: Hard Masking  (--hard_threshold > 0)
  - Phase 2와 동일하지만, 매 step 후 α < threshold 인 차원을 0으로 고정
  - 더 공격적인 sparsity 유도

Phase 4: + Attention Head Masking  (--with_attn_mask)
  - MLP mask에 더해 attention head별 mask 추가
  - o_proj 입력에 pre-hook으로 per-head mask 적용

출력:
  {output_dir}/
    checkpoint-*/              HF 체크포인트 (mask 파라미터 포함)
    elastic_metrics/
      step_metrics.csv
      mask_stats.csv
      eval_metrics.csv
      epoch_masks/epoch_{N}.json
      mask_final.json          ← Phase 5 pruning 기준

사용법 (run_elastic_phase23.sh 참조):
  torchrun --nproc_per_node=4 train/train_elastic_mlp.py \\
    --dataset medmcqa --model_name_or_path models/Llama-3.2-1B \\
    --output_dir elastic_results/phase2_medmcqa_l0.01 \\
    --num_train_epochs 3 --lambda_l1 0.01 \\
    --hard_threshold 0.0          # Phase 2: 0.0 (soft only)
    # --hard_threshold 0.05       # Phase 3: hard mask
    # --with_attn_mask            # Phase 4: + attention heads
"""

import json
import os
import sys
import shutil
import types

import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from torch.utils.data import DataLoader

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
    FORMAT_FN, DATASET_FIELDS,
    load_mc_dataset, preprocess, collate_fn,
    OPTION_MAP_4, OPTION_MAP_5,
)

sys.path.insert(0, os.path.join(_HERE, "..", "elastic"))
from elastic_metrics_logger import ElasticMetricsLogger


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Elastic MLP — learnable mask on intermediate dimension
# ═══════════════════════════════════════════════════════════════════════════════

class ElasticLlamaMLP(nn.Module):
    """
    LlamaMLP 를 그대로 이어받되, intermediate dimension 에 learnable mask 추가.

    forward:
        gate  = act_fn(gate_proj(x))              [B, T, intermediate]
        up    = up_proj(x)                         [B, T, intermediate]
        inter = gate * up * clamp(mask, 0)         ← mask 적용
        out   = down_proj(inter)

    mask 초기화: 1.0 (모두 활성)
    L1 regularization 이 mask 를 0 으로 유도.
    clamp(min=0) 으로 음수 → 0 처리 (ReLU-style soft gate).
    """

    def __init__(self, original_mlp, group_size: int = 1):
        super().__init__()
        # 원본 파라미터 그대로 참조 (copy 아님)
        self.gate_proj = original_mlp.gate_proj
        self.up_proj   = original_mlp.up_proj
        self.down_proj = original_mlp.down_proj
        self.act_fn    = original_mlp.act_fn

        # config 보존 (외부 접근 대비)
        if hasattr(original_mlp, "config"):
            self.config = original_mlp.config

        intermediate_size = original_mlp.gate_proj.out_features
        assert intermediate_size % group_size == 0, (
            f"intermediate_size({intermediate_size}) % group_size({group_size}) != 0"
        )
        self.intermediate_size = intermediate_size
        self.group_size = group_size
        n_groups = intermediate_size // group_size

        # learnable mask: 초기값 1.0, 학습으로 0 으로 유도됨
        self.elastic_mask = nn.Parameter(torch.ones(n_groups))

    def get_effective_mask(self) -> torch.Tensor:
        """clamp 후 group 확장한 [intermediate_size] 마스크."""
        mask = self.elastic_mask.clamp(min=0.0)         # ReLU
        if self.group_size > 1:
            mask = mask.repeat_interleave(self.group_size)
        return mask                                       # [intermediate]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate  = self.act_fn(self.gate_proj(x))           # [B, T, intermediate]
        up    = self.up_proj(x)                           # [B, T, intermediate]
        inter = gate * up                                 # [B, T, intermediate]

        # mask 적용
        mask_eff = self.get_effective_mask().to(inter.dtype)
        inter = inter * mask_eff.view(1, 1, -1)

        return self.down_proj(inter)


def inject_elastic_mlp_masks(model: nn.Module, group_size: int = 1) -> None:
    """모델의 모든 LlamaMLP 를 ElasticLlamaMLP 로 교체."""
    for i, layer in enumerate(model.model.layers):
        elastic = ElasticLlamaMLP(layer.mlp, group_size=group_size)
        layer.mlp = elastic
    print(f"[Elastic] MLP mask 주입 완료 ({len(model.model.layers)} layers, "
          f"group_size={group_size})")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Attention Head Masking (Phase 4)  — o_proj pre-hook
# ═══════════════════════════════════════════════════════════════════════════════

_attn_hooks = []   # 전역으로 관리 (제거 가능하도록)


def inject_attn_head_masks(model: nn.Module) -> None:
    """
    각 레이어의 self_attn.o_proj 에 pre-hook 으로 head mask 적용.
    head_mask: [num_heads], clamp(min=0) 후 per-head 출력에 곱함.
    """
    global _attn_hooks
    cfg = model.config
    num_heads = cfg.num_attention_heads
    head_dim  = cfg.hidden_size // num_heads

    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        head_mask = nn.Parameter(torch.ones(num_heads))
        attn.register_parameter("elastic_head_mask", head_mask)

        def _make_hook(attn_ref, nh, hd):
            def hook(module, args):
                x = args[0]                          # [B, T, nh*hd]
                B, T, D = x.shape
                x = x.view(B, T, nh, hd)
                mask = attn_ref.elastic_head_mask.clamp(min=0.0).to(x.dtype)
                x = x * mask.view(1, 1, -1, 1)
                return (x.view(B, T, D),)
            return hook

        h = attn.o_proj.register_forward_pre_hook(_make_hook(attn, num_heads, head_dim))
        _attn_hooks.append(h)

    print(f"[Elastic] Attention head mask 주입 완료 "
          f"({num_heads} heads × {len(model.model.layers)} layers)")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. 유틸: 기본 모델 접근 / mask 수집
# ═══════════════════════════════════════════════════════════════════════════════

def get_base_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def collect_mlp_masks(model: nn.Module, clamp: bool = True) -> dict:
    """레이어별 elastic_mask 수집. {layer_idx: numpy array}"""
    base = get_base_model(model)
    result = {}
    for i, layer in enumerate(base.model.layers):
        if hasattr(layer.mlp, "elastic_mask"):
            m = layer.mlp.elastic_mask.detach()
            if clamp:
                m = m.clamp(min=0.0)
            result[i] = m.float().cpu().numpy()
    return result


def collect_attn_masks(model: nn.Module) -> dict:
    base = get_base_model(model)
    result = {}
    for i, layer in enumerate(base.model.layers):
        if hasattr(layer.self_attn, "elastic_head_mask"):
            result[i] = (
                layer.self_attn.elastic_head_mask
                .detach().clamp(min=0.0).float().cpu().numpy()
            )
    return result


def count_active_dims(model: nn.Module, threshold: float = 0.0) -> int:
    masks = collect_mlp_masks(model)
    return sum(int((m > threshold).sum()) for m in masks.values())


# ═══════════════════════════════════════════════════════════════════════════════
# 4. MC Accuracy 계산 (훈련 중 eval 콜백용, 최대 n_samples 개)
# ═══════════════════════════════════════════════════════════════════════════════

EVAL_CONFIGS = {
    "piqa": {
        "format": lambda d: (
            f"Question: {d['goal']}\nChoices:\nA. {d['sol1']}\nB. {d['sol2']}\nAnswer:"
        ),
        "gold": lambda d: "A" if d["label"] == 0 else "B",
        "options": ["A", "B"],
    },
    "sciq": {
        "format": None,   # _sciq_format 아래서 처리
        "gold": None,
        "options": ["A", "B", "C", "D"],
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


import hashlib, random as _random

def _sciq_format(doc):
    seed = int(hashlib.md5(doc["question"].encode()).hexdigest(), 16) % (2 ** 32)
    rng  = _random.Random(seed)
    choices = [doc["distractor1"], doc["distractor2"],
               doc["distractor3"], doc["correct_answer"]]
    idx = list(range(4)); rng.shuffle(idx)
    shuffled = [choices[i] for i in idx]
    correct_pos = idx.index(3)
    prefix = f"{doc['support']}\n" if doc["support"].strip() else ""
    prompt = (f"{prefix}Question: {doc['question']}\nChoices:\n"
              f"A. {shuffled[0]}\nB. {shuffled[1]}\n"
              f"C. {shuffled[2]}\nD. {shuffled[3]}\nAnswer:")
    gold   = OPTION_MAP_4[correct_pos]
    return prompt, gold

EVAL_CONFIGS["sciq"]["format"] = lambda d: _sciq_format(d)[0]
EVAL_CONFIGS["sciq"]["gold"]   = lambda d: _sciq_format(d)[1]


def compute_mc_accuracy(model, raw_eval, tokenizer, dataset_name,
                         max_length=512, n_samples=400) -> float:
    cfg     = EVAL_CONFIGS[dataset_name]
    options = cfg["options"]
    base    = get_base_model(model)
    device  = next(base.parameters()).device
    option_ids = {
        o: tokenizer(f" {o}", add_special_tokens=False).input_ids[-1]
        for o in options
    }

    correct = total = 0
    base.eval()
    with torch.no_grad():
        for doc in raw_eval:
            if total >= n_samples:
                break
            prompt = cfg["format"](doc)
            gold   = cfg["gold"](doc)
            inputs = tokenizer(
                prompt, return_tensors="pt",
                truncation=True, max_length=max_length,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = base(**inputs).logits[0, -1, :]
            pred   = max(options, key=lambda o: logits[option_ids[o]].item())
            if pred == gold:
                correct += 1
            total += 1

    return correct / total if total > 0 else 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Custom Trainer — L1 sparsity loss
# ═══════════════════════════════════════════════════════════════════════════════

class ElasticTrainer(Trainer):
    """
    HuggingFace Trainer 에 L1 sparsity penalty 추가.
    compute_loss: total_loss = ce_loss + lambda_l1 * sum(clamp(mask, 0))
    """

    def __init__(self, *args, lambda_l1: float = 0.01,
                 with_attn_mask: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_l1    = lambda_l1
        self.with_attn_mask = with_attn_mask
        # step 로그용 내부 상태
        self._last_ce_loss       = 0.0
        self._last_sparsity_loss = 0.0

    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):
        outputs  = model(**inputs)
        ce_loss  = outputs.loss

        # MLP mask L1
        sparsity = ce_loss.new_zeros(())
        base = get_base_model(model)
        for layer in base.model.layers:
            if hasattr(layer.mlp, "elastic_mask"):
                sparsity = sparsity + layer.mlp.elastic_mask.clamp(min=0.0).sum()
            # Attention head mask L1 (Phase 4)
            if self.with_attn_mask and hasattr(layer.self_attn, "elastic_head_mask"):
                sparsity = sparsity + layer.self_attn.elastic_head_mask.clamp(min=0.0).sum()

        total_loss = ce_loss + self.lambda_l1 * sparsity

        # 로깅용 보관
        self._last_ce_loss       = ce_loss.item()
        self._last_sparsity_loss = sparsity.item()

        return (total_loss, outputs) if return_outputs else total_loss


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Callbacks
# ═══════════════════════════════════════════════════════════════════════════════

class HardMaskCallback(TrainerCallback):
    """
    Phase 3: 매 step 후 threshold 이하 mask → 0 으로 고정.
    (gradient는 이미 적용된 후이므로 next step에서 반영)
    """

    def __init__(self, threshold: float = 0.05):
        self.threshold = threshold

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is None or self.threshold <= 0.0:
            return
        base = get_base_model(model)
        with torch.no_grad():
            for layer in base.model.layers:
                if hasattr(layer.mlp, "elastic_mask"):
                    m = layer.mlp.elastic_mask
                    dead = m.clamp(min=0.0) < self.threshold
                    m.data[dead] = 0.0
                if hasattr(layer.self_attn, "elastic_head_mask"):
                    m = layer.self_attn.elastic_head_mask
                    dead = m.clamp(min=0.0) < self.threshold
                    m.data[dead] = 0.0


class MaskLoggingCallback(TrainerCallback):
    """
    step_metrics / mask_stats 로깅 + epoch 끝 mask 스냅샷 저장.
    """

    def __init__(self, metrics_logger: ElasticMetricsLogger,
                 trainer_ref,          # ElasticTrainer ref (ce/sparsity 접근)
                 mask_log_steps: int = 50,
                 hard_threshold: float = 0.0):
        self.logger           = metrics_logger
        self.trainer          = trainer_ref
        self.mask_log_steps   = mask_log_steps
        self.hard_threshold   = hard_threshold

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or args.local_rank not in (-1, 0):
            return
        loss = logs.get("loss")
        if loss is None:
            return
        # active dims 개수
        n_active = None
        if hasattr(self.trainer, "model"):
            try:
                n_active = count_active_dims(
                    self.trainer.model, self.hard_threshold
                )
            except Exception:
                pass
        self.logger.log_step(
            step=state.global_step,
            epoch=state.epoch or 0.0,
            ce_loss=self.trainer._last_ce_loss,
            sparsity_loss=self.trainer._last_sparsity_loss,
            total_loss=loss,
            learning_rate=logs.get("learning_rate"),
            grad_norm=logs.get("grad_norm"),
            n_active_dims_total=n_active,
        )

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if args.local_rank not in (-1, 0):
            return
        if state.global_step % self.mask_log_steps != 0:
            return
        if model is None:
            return
        masks = collect_mlp_masks(model)
        for li, m in masks.items():
            self.logger.log_mask_stats(
                step=state.global_step,
                epoch=state.epoch or 0.0,
                layer_idx=li,
                mask_np=m,
                threshold=self.hard_threshold,
            )

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if args.local_rank not in (-1, 0) or model is None:
            return
        masks = collect_mlp_masks(model)
        mask_dict = {k: v.tolist() for k, v in masks.items()}
        self.logger.save_epoch_masks(
            epoch=state.epoch or 0.0,
            mask_dict=mask_dict,
            threshold=self.hard_threshold,
        )


class EvalAccCallback(TrainerCallback):
    """
    on_evaluate: MC accuracy 계산 → eval_metrics.csv 기록.
    """

    def __init__(self, metrics_logger: ElasticMetricsLogger,
                 raw_eval_dataset, tokenizer, dataset_name: str,
                 max_length: int = 512, n_eval_samples: int = 400,
                 hard_threshold: float = 0.0):
        self.logger         = metrics_logger
        self.raw_eval       = raw_eval_dataset
        self.tokenizer      = tokenizer
        self.dataset_name   = dataset_name
        self.max_length     = max_length
        self.n_eval_samples = n_eval_samples
        self.hard_threshold = hard_threshold

    def on_evaluate(self, args, state, control,
                    model=None, metrics=None, **kwargs):
        if args.local_rank not in (-1, 0) or model is None:
            return
        eval_loss = (metrics or {}).get("eval_loss")
        if eval_loss is None:
            return

        # MC accuracy
        acc = compute_mc_accuracy(
            model, self.raw_eval, self.tokenizer,
            self.dataset_name, self.max_length, self.n_eval_samples,
        )

        # active dims per layer
        masks = collect_mlp_masks(model, clamp=True)
        n_active_per_layer = {
            str(li): int((m > self.hard_threshold).sum())
            for li, m in masks.items()
        }
        n_active_total = sum(n_active_per_layer.values())

        self.logger.log_eval(
            epoch=state.epoch or 0.0,
            step=state.global_step,
            eval_loss=eval_loss,
            eval_acc=acc,
            n_active_dims_total=n_active_total,
            n_active_per_layer=n_active_per_layer,
        )
        print(f"\n[EvalAcc] epoch={state.epoch:.1f}  "
              f"acc={acc * 100:.2f}%  "
              f"active_dims={n_active_total}", flush=True)


class SaveMasksCallback(TrainerCallback):
    """학습 종료 시 최종 mask 값을 mask_final.json 으로 저장."""

    def __init__(self, metrics_logger: ElasticMetricsLogger,
                 hard_threshold: float = 0.0):
        self.logger         = metrics_logger
        self.hard_threshold = hard_threshold

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if args.local_rank not in (-1, 0) or model is None:
            return
        masks = collect_mlp_masks(model)
        mask_dict = {k: v.tolist() for k, v in masks.items()}
        path = self.logger.save_final_masks(mask_dict, self.hard_threshold)
        print(f"\n[SaveMasks] 최종 mask 저장 완료: {path}")


class ProxGradMaskCallback(TrainerCallback):
    """
    Proximal gradient for L1: after each AdamW step, subtract mask_lr from
    every mask and clamp to 0.  This bypasses Adam's adaptive scaling so the
    shrinkage rate is deterministic.

    - Unimportant dims (CE gradient ≈ 0): mask decreases by mask_lr each step
      → reaches 0 in ~(1/mask_lr) steps if AdamW doesn't push back.
    - Important dims: AdamW raises mask via CE gradient; the net effect is a
      stable positive value above 0.

    mask_lr = 1 / total_steps  → unresisted dim reaches 0 in exactly one run.
    """

    def __init__(self, mask_lr: float = 1e-3):
        self.mask_lr = mask_lr

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is None:
            return
        base = get_base_model(model)
        with torch.no_grad():
            for layer in base.model.layers:
                if hasattr(layer.mlp, "elastic_mask"):
                    layer.mlp.elastic_mask.data -= self.mask_lr
                    layer.mlp.elastic_mask.data.clamp_(min=0.0)
                if hasattr(layer.self_attn, "elastic_head_mask"):
                    layer.self_attn.elastic_head_mask.data -= self.mask_lr
                    layer.self_attn.elastic_head_mask.data.clamp_(min=0.0)


class EarlyStepCheckpointCallback(TrainerCallback):
    """step 50, 100 체크포인트 보호 (삭제 방지)."""

    def __init__(self, save_steps=(50, 100)):
        self.save_steps = set(save_steps)
        self._protected = set()

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.save_steps:
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        step = state.global_step
        if step in self.save_steps and step not in self._protected:
            if args.local_rank in (-1, 0):
                src = os.path.join(args.output_dir, f"checkpoint-{step}")
                dst = os.path.join(args.output_dir, f"checkpoint-early-{step}")
                if os.path.exists(src) and not os.path.exists(dst):
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                    print(f"\n[EarlyCheckpoint] Protected: {dst}")
            self._protected.add(step)
        return control


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Arguments
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="models/Llama-3.2-1B")
    dataset: str = field(
        default="medmcqa",
        metadata={"help": "piqa | sciq | lex_glue | medmcqa"},
    )
    # Elastic mask 설정
    lambda_l1: float = field(
        default=0.01,
        metadata={"help": "L1 sparsity penalty 강도. 클수록 더 공격적 pruning."},
    )
    hard_threshold: float = field(
        default=0.0,
        metadata={"help": "Phase 3: > 0 이면 mask < threshold → 0 고정. 0=soft only."},
    )
    mask_group_size: int = field(
        default=1,
        metadata={"help": "MLP mask 그룹 크기. 1=per-dim, 64=64개씩 묶음."},
    )
    with_attn_mask: bool = field(
        default=False,
        metadata={"help": "Phase 4: True 이면 attention head mask 도 추가."},
    )
    mask_lr: float = field(
        default=0.0,
        metadata={"help": (
            "Proximal gradient shrinkage per step. "
            "0=off (L1-only mode). "
            "Recommended: 1/total_steps (e.g. 0.001 for ~1000 steps). "
            "Bypasses AdamW adaptive scaling so shrinkage is deterministic."
        )},
    )
    mask_log_steps: int = field(
        default=50,
        metadata={"help": "mask_stats.csv 기록 주기 (steps)."},
    )
    eval_acc_samples: int = field(
        default=400,
        metadata={"help": "훈련 중 MC accuracy 계산에 사용할 샘플 수."},
    )


@dataclass
class DataArguments:
    max_length: int = field(default=512)


# ═══════════════════════════════════════════════════════════════════════════════
# 8. main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    assert model_args.dataset in FORMAT_FN, \
        f"dataset 은 {list(FORMAT_FN.keys())} 중 하나여야 합니다."

    local_rank = training_args.local_rank

    # ── 토크나이저 ────────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── 모델 로드 ─────────────────────────────────────────────────────────────
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path, torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model.config._name_or_path = model_args.model_name_or_path

    # ── Elastic mask 주입 (gradient_checkpointing 전에 해야 함) ──────────────
    inject_elastic_mlp_masks(model, group_size=model_args.mask_group_size)
    if model_args.with_attn_mask:
        inject_attn_head_masks(model)

    # ── gradient checkpointing ───────────────────────────────────────────────
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    # 파라미터 요약
    total   = sum(p.numel() for p in model.parameters())
    mask_p  = sum(
        p.numel()
        for n, p in model.named_parameters()
        if "elastic_mask" in n or "elastic_head_mask" in n
    )
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if local_rank in (-1, 0):
        print(f"[Elastic] Total params   : {total:,} ({total / 1e9:.3f}B)")
        print(f"[Elastic] Mask params    : {mask_p:,}")
        print(f"[Elastic] Trainable      : {train_p:,}")
        print(f"[Elastic] λ_l1           : {model_args.lambda_l1}")
        print(f"[Elastic] hard_threshold : {model_args.hard_threshold}")
        print(f"[Elastic] with_attn_mask : {model_args.with_attn_mask}")

    # ── 데이터셋 ─────────────────────────────────────────────────────────────
    train_raw, eval_raw = load_mc_dataset(model_args.dataset)
    fmt_fn = FORMAT_FN[model_args.dataset]
    fields  = DATASET_FIELDS[model_args.dataset]

    train_dataset = train_raw.map(
        lambda x: preprocess(x, tokenizer, data_args.max_length, fmt_fn, fields),
        batched=True, remove_columns=train_raw.column_names,
    )
    eval_dataset = eval_raw.map(
        lambda x: preprocess(x, tokenizer, data_args.max_length, fmt_fn, fields),
        batched=True, remove_columns=eval_raw.column_names,
    )

    # ── metrics logger ────────────────────────────────────────────────────────
    metrics_logger = ElasticMetricsLogger(
        output_dir=training_args.output_dir,
        local_rank=local_rank,
    )

    # ── Trainer ──────────────────────────────────────────────────────────────
    trainer = ElasticTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=lambda batch: collate_fn(batch, tokenizer),
        lambda_l1=model_args.lambda_l1,
        with_attn_mask=model_args.with_attn_mask,
    )

    # ── Callbacks 등록 ────────────────────────────────────────────────────────
    mask_logger_cb = MaskLoggingCallback(
        metrics_logger=metrics_logger,
        trainer_ref=trainer,
        mask_log_steps=model_args.mask_log_steps,
        hard_threshold=model_args.hard_threshold,
    )
    eval_acc_cb = EvalAccCallback(
        metrics_logger=metrics_logger,
        raw_eval_dataset=eval_raw,
        tokenizer=tokenizer,
        dataset_name=model_args.dataset,
        max_length=data_args.max_length,
        n_eval_samples=model_args.eval_acc_samples,
        hard_threshold=model_args.hard_threshold,
    )
    save_masks_cb = SaveMasksCallback(
        metrics_logger=metrics_logger,
        hard_threshold=model_args.hard_threshold,
    )

    callbacks = [
        mask_logger_cb,
        eval_acc_cb,
        save_masks_cb,
        EarlyStepCheckpointCallback(save_steps=(50, 100)),
    ]
    if model_args.hard_threshold > 0.0:
        callbacks.append(HardMaskCallback(threshold=model_args.hard_threshold))
    if model_args.mask_lr > 0.0:
        callbacks.append(ProxGradMaskCallback(mask_lr=model_args.mask_lr))
        if local_rank in (-1, 0):
            print(f"[Elastic] ProxGrad mask_lr={model_args.mask_lr} "
                  f"(unresisted dim → 0 in ~{1/model_args.mask_lr:.0f} steps)")

    for cb in callbacks:
        trainer.add_callback(cb)

    # ── 학습 ─────────────────────────────────────────────────────────────────
    trainer.train()

    # ── 저장 ─────────────────────────────────────────────────────────────────
    if local_rank in (-1, 0):
        # 모델 (mask 파라미터 포함)
        trainer.save_model(training_args.output_dir)
        tokenizer.save_pretrained(training_args.output_dir)

        # mask 설정 메타데이터
        meta = {
            "model_name_or_path": model_args.model_name_or_path,
            "dataset": model_args.dataset,
            "lambda_l1": model_args.lambda_l1,
            "hard_threshold": model_args.hard_threshold,
            "mask_group_size": model_args.mask_group_size,
            "with_attn_mask": model_args.with_attn_mask,
            "mask_lr": model_args.mask_lr,
            "num_layers": model.config.num_hidden_layers,
            "intermediate_size": model.config.intermediate_size,
        }
        with open(os.path.join(training_args.output_dir, "elastic_config.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"\n[Elastic] 학습 완료. 결과: {training_args.output_dir}")
        print("  다음 단계: elastic/phase5_prune.py 로 물리적 pruning 진행")

    metrics_logger.close()


if __name__ == "__main__":
    main()
