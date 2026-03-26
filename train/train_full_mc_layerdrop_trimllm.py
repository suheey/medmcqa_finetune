"""
train_full_mc_layerdrop_trimllm.py — Full MC Fine-Tuning + TrimLLM-style Layer Drop

TrimLLM의 layer 선택 방법을 그대로 적용:
  - 매 epoch 완료 후, 아직 drop 안 된 각 MLP layer를 임시로 zero-out
  - eval subset에서 loss를 측정 후 원래 가중치 복원
  - loss 증가가 가장 적은 layer = argmax(-eval_loss) 를 선택하여 실제 drop
  - 결과: 나중 layer가 먼저 선택됨 (TrimLLM 논문 결과와 일치)

  * 이전 구현 문제점: activation Frobenius norm의 min을 사용하면
    초기 layer가 선택되는 경향이 있었음.
  * 본 구현의 핵심: 실제 eval loss impact 기반으로 layer를 선택하므로
    나중 layer(덜 중요한 layer)가 먼저 선택됨.

Drop 방식 (--drop_method):
  zerofreeze (기본값)
    - MLP 파라미터를 0으로 초기화 + freeze
    - forward: residual + 0 = residual  (진짜 skip)
    - 체크포인트에 모든 키 유지 → eval_mc.py 정상 동작
  identity
    - TrimLLM 방식: LlamaDecoderLayer.forward를 패치해 MLP 블록 전체 skip
    - 연산 자체를 bypass
    - 체크포인트에 MLP 키 없음 → eval_mc.py 로드 시 주의

지원 datasets: piqa | sciq | lex_glue | medmcqa
"""

import hashlib
import json
import os
import random
import shutil
import torch
import torch.nn as nn
import torch.distributed as dist
from dataclasses import dataclass, field
from datasets import load_dataset
from torch.utils.data import DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    HfArgumentParser,
    TrainerCallback,
    TrainerState,
    TrainerControl,
)

from train_mc import FORMAT_FN, DATASET_FIELDS, load_mc_dataset, preprocess, collate_fn

# TrimLLM-compatible CSV metrics logger
try:
    from metrics_logger import TrimLLMMetricsLogger
except ImportError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from metrics_logger import TrimLLMMetricsLogger


# ── medmcqa 데이터 처리 ───────────────────────────────────────────────────────

OPTION_MAP_4 = {0: "A", 1: "B", 2: "C", 3: "D"}
OPTION_MAP_5 = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}


# ── eval 전용 format 함수 (prompt string만 반환, eval_mc.py 방식과 동일) ────────

def _eval_format_piqa(doc):
    return (f"Question: {doc['goal']}\n"
            f"Choices:\nA. {doc['sol1']}\nB. {doc['sol2']}\nAnswer:")


def _eval_sciq_shuffle(doc):
    """question hash 기반 결정론적 shuffle (train_mc.py의 _sciq_shuffle과 동일)."""
    seed = int(hashlib.md5(doc['question'].encode()).hexdigest(), 16) % (2 ** 32)
    rng = random.Random(seed)
    choices = [doc['distractor1'], doc['distractor2'],
               doc['distractor3'], doc['correct_answer']]
    indices = list(range(4))
    rng.shuffle(indices)
    return [choices[i] for i in indices], indices.index(3)


def _eval_format_sciq(doc):
    shuffled, _ = _eval_sciq_shuffle(doc)
    prefix = f"{doc['support']}\n" if doc["support"].strip() else ""
    return (f"{prefix}Question: {doc['question']}\n"
            f"Choices:\nA. {shuffled[0]}\nB. {shuffled[1]}\n"
            f"C. {shuffled[2]}\nD. {shuffled[3]}\nAnswer:")


def _eval_get_gold_sciq(doc):
    _, correct_pos = _eval_sciq_shuffle(doc)
    return OPTION_MAP_4[correct_pos]


def _eval_format_lex_glue(doc):
    e = doc["endings"]
    return (f"Question: {doc['context']}\n"
            f"Choices:\nA. {e[0]}\nB. {e[1]}\nC. {e[2]}\nD. {e[3]}\nE. {e[4]}\nAnswer:")


def _eval_format_medmcqa(doc):
    return (f"Question: {doc['question']}\n"
            f"Choices:\nA. {doc['opa']}\nB. {doc['opb']}\n"
            f"C. {doc['opc']}\nD. {doc['opd']}\nAnswer:")


EVAL_DATASET_CONFIGS = {
    "piqa": {
        "format_prompt": _eval_format_piqa,
        "get_gold":      lambda doc: "A" if doc["label"] == 0 else "B",
        "options":       ["A", "B"],
    },
    "sciq": {
        "format_prompt": _eval_format_sciq,
        "get_gold":      _eval_get_gold_sciq,
        "options":       ["A", "B", "C", "D"],
    },
    "lex_glue": {
        "format_prompt": _eval_format_lex_glue,
        "get_gold":      lambda doc: OPTION_MAP_5[doc["label"]],
        "options":       ["A", "B", "C", "D", "E"],
    },
    "medmcqa": {
        "format_prompt": _eval_format_medmcqa,
        "get_gold":      lambda doc: OPTION_MAP_4[doc["cop"]],
        "options":       ["A", "B", "C", "D"],
    },
}


def format_medmcqa(doc):
    prompt = (
        f"Question: {doc['question']}\n"
        f"Choices:\nA. {doc['opa']}\nB. {doc['opb']}\nC. {doc['opc']}\nD. {doc['opd']}\nAnswer:"
    )
    answer = f" {OPTION_MAP_4[doc['cop']]}"
    return prompt, answer


def preprocess_medmcqa(examples, tokenizer, max_length):
    fields = ["question", "opa", "opb", "opc", "opd", "cop"]
    input_ids_list, labels_list = [], []
    for i in range(len(examples["question"])):
        doc = {k: examples[k][i] for k in fields}
        prompt, answer = format_medmcqa(doc)
        prompt_ids = tokenizer(prompt, add_special_tokens=True).input_ids
        answer_ids = tokenizer(answer, add_special_tokens=False).input_ids
        input_ids = (prompt_ids + answer_ids + [tokenizer.eos_token_id])[:max_length]
        labels    = ([-100] * len(prompt_ids) + answer_ids + [tokenizer.eos_token_id])[:max_length]
        input_ids_list.append(input_ids)
        labels_list.append(labels)
    return {"input_ids": input_ids_list, "labels": labels_list}


def load_all_datasets(name, tokenizer, max_length):
    if name == "medmcqa":
        ds = load_dataset("medmcqa")
        train_raw, eval_raw = ds["train"], ds["validation"]
        train_dataset = train_raw.map(
            lambda x: preprocess_medmcqa(x, tokenizer, max_length),
            batched=True, remove_columns=train_raw.column_names,
        )
        eval_dataset = eval_raw.map(
            lambda x: preprocess_medmcqa(x, tokenizer, max_length),
            batched=True, remove_columns=eval_raw.column_names,
        )
    else:
        train_raw, eval_raw = load_mc_dataset(name)
        fmt_fn = FORMAT_FN[name]
        fields  = DATASET_FIELDS[name]
        train_dataset = train_raw.map(
            lambda x: preprocess(x, tokenizer, max_length, fmt_fn, fields),
            batched=True, remove_columns=train_raw.column_names,
        )
        eval_dataset = eval_raw.map(
            lambda x: preprocess(x, tokenizer, max_length, fmt_fn, fields),
            batched=True, remove_columns=eval_raw.column_names,
        )
    return train_dataset, eval_dataset


# ── TrimLLM-style layer selection ────────────────────────────────────────────

def collect_eval_batches(eval_dataset, collate, scan_batches, device):
    """
    eval_dataset에서 배치를 pre-collect해 GPU로 올림.
    매 layer scan마다 DataLoader를 새로 만들지 않고 한 번만 수집해서 재사용.
    """
    dl = DataLoader(eval_dataset, batch_size=4, collate_fn=collate, shuffle=False)
    batches = []
    for step, batch in enumerate(dl):
        if step >= scan_batches:
            break
        batches.append(
            {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
        )
    return batches


def scan_mlp_drop_loss(base_model, batches, num_layers, already_dropped=None):
    """
    TrimLLM-style layer 중요도 스캔.

    각 MLP layer(이미 drop된 layer 제외)에 대해:
      1. MLP 파라미터를 임시로 0으로 만듦
      2. pre-collected batches에서 eval loss 측정
      3. 파라미터를 원래 값으로 복원

    Returns: {layer_idx: score}
      score = -avg_loss  (높을수록 = loss 증가가 적음 = drop해도 안전)

    선택 기준: argmax(score) = loss impact 최소 layer → 나중 layer 먼저 선택됨

    TrimLLM과 동일한 이유로 나중 layer가 먼저 선택됨:
      - 나중 layer는 residual stream에 대한 기여가 상대적으로 작아
        제거해도 loss 증가가 적음 → score 높음 → 선택됨
    """
    if already_dropped is None:
        already_dropped = set()

    scores = {}
    base_model.eval()

    for layer_idx in range(num_layers):
        if layer_idx in already_dropped:
            scores[layer_idx] = float('-inf')
            continue

        mlp = base_model.model.layers[layer_idx].mlp

        # 1. 파라미터 저장 & 임시 zero-out
        saved = {}
        for name, param in mlp.named_parameters():
            saved[name] = param.data.clone()
            param.data.zero_()

        # 2. eval loss 측정
        total_loss = 0.0
        n_batches = 0
        with torch.no_grad():
            for batch in batches:
                outputs = base_model(**batch)
                total_loss += outputs.loss.item()
                n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        # score가 높을수록 drop해도 안전 (loss 증가 적음)
        scores[layer_idx] = -avg_loss

        # 3. 파라미터 복원
        for name, param in mlp.named_parameters():
            param.data.copy_(saved[name])
        del saved

    return scores


# ── drop 방식 유틸리티 ────────────────────────────────────────────────────────

def zero_freeze_mlp(base_model, layer_idx):
    """MLP 파라미터를 0으로 초기화 + freeze.
    체크포인트 키 보존 → eval_mc.py 정상 동작."""
    mlp = base_model.model.layers[layer_idx].mlp
    for param in mlp.parameters():
        param.data.zero_()
        param.requires_grad = False


class _SkipMLP(nn.Module):
    """TrimLLM identity drop sentinel."""
    def forward(self, x):
        raise RuntimeError("_SkipMLP.forward should never be called directly")


def identity_drop_mlp(base_model, layer_idx):
    """TrimLLM 방식 진짜 skip: MLP + post_attention_layernorm 완전 제거.
    LlamaDecoderLayer.forward를 직접 패치해 MLP 블록 전체를 bypass."""
    import types

    layer = base_model.model.layers[layer_idx]
    layer.mlp = _SkipMLP()

    def _skipped_forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states

        # MLP 블록 완전 skip (TrimLLM identity drop)

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if use_cache:
            outputs += (present_key_value,)
        return outputs

    layer.forward = types.MethodType(_skipped_forward, layer)


def apply_drop(base_model, layer_idx, drop_method):
    if drop_method == "identity":
        identity_drop_mlp(base_model, layer_idx)
    else:
        zero_freeze_mlp(base_model, layer_idx)


# ── callbacks ─────────────────────────────────────────────────────────────────

class TrimLLMLoggingCallback(TrainerCallback):
    """
    TrimLLM-compatible CSV metrics logging callback.
    - on_log: step loss / grad_norm / lr → step_metrics.csv
    - on_evaluate: eval loss + MC accuracy + n_layers_remaining → eval_metrics.csv
    """

    def __init__(self, metrics_logger, drop_iter_ref,
                 raw_eval_dataset=None, tokenizer=None,
                 eval_format_fn=None, eval_get_gold_fn=None, eval_options=None,
                 already_dropped_ref=None, num_layers=None, max_length=512):
        self.logger            = metrics_logger
        self.drop_iter_ref     = drop_iter_ref
        self.raw_eval          = raw_eval_dataset
        self.tokenizer         = tokenizer
        self.eval_format_fn    = eval_format_fn
        self.eval_get_gold_fn  = eval_get_gold_fn
        self.eval_options      = eval_options or []
        self.already_dropped_ref = already_dropped_ref  # shared list with LayerDropCallback
        self.num_layers        = num_layers
        self.max_length        = max_length

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or args.local_rank not in (-1, 0):
            return
        loss = logs.get("loss")
        if loss is None:
            return
        self.logger.log_step(
            step=state.global_step,
            epoch=state.epoch or 0,
            loss=loss,
            grad_norm=logs.get("grad_norm"),
            learning_rate=logs.get("learning_rate"),
        )

    def on_evaluate(self, args, state, control, model=None, metrics=None, **kwargs):
        if metrics is None or args.local_rank not in (-1, 0):
            return
        eval_loss = metrics.get("eval_loss")
        if eval_loss is None:
            return

        # MC accuracy
        acc = None
        if (self.raw_eval is not None and self.tokenizer is not None
                and self.eval_format_fn is not None and model is not None):
            acc = self._compute_mc_acc(model)

        # n_layers_remaining
        n_remaining = None
        if self.already_dropped_ref is not None and self.num_layers is not None:
            n_remaining = self.num_layers - len(self.already_dropped_ref)

        self.logger.log_eval(
            epoch=state.epoch or 0,
            step=state.global_step,
            eval_loss=eval_loss,
            eval_acc=acc,
            drop_iter=self.drop_iter_ref[0],
            n_layers_remaining=n_remaining,
        )
        if acc is not None:
            print(f"\n[EvalMCAcc] epoch={state.epoch:.1f}  "
                  f"acc={acc * 100:.2f}%  layers_remaining={n_remaining}")

    def _compute_mc_acc(self, model):
        base_model = model.module if hasattr(model, 'module') else model
        device = next(base_model.parameters()).device

        option_ids = {
            opt: self.tokenizer(f" {opt}", add_special_tokens=False).input_ids[-1]
            for opt in self.eval_options
        }

        correct = 0
        total = 0
        base_model.eval()
        with torch.no_grad():
            for doc in self.raw_eval:
                prompt = self.eval_format_fn(doc)
                gold   = self.eval_get_gold_fn(doc)
                inputs = self.tokenizer(
                    prompt, return_tensors="pt",
                    truncation=True, max_length=self.max_length,
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}
                logits = base_model(**inputs).logits[0, -1, :]
                pred = max(self.eval_options,
                           key=lambda o: logits[option_ids[o]].item())
                if pred == gold:
                    correct += 1
                total += 1

        return correct / total if total > 0 else 0.0


class EarlyStepCheckpointCallback(TrainerCallback):
    def __init__(self, save_steps=(50, 100)):
        self.save_steps  = set(save_steps)
        self._protected  = set()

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


class LayerDropTrimLLMCallback(TrainerCallback):
    """
    TrimLLM-style MLP layer drop callback.

    start_drop_epoch 이후 매 epoch마다 MLP 1개씩 drop. 총 num_drops개.

    Layer 선택:
      - 각 MLP layer를 임시 zero-out → eval loss 측정 → 복원
      - score = -avg_loss (높을수록 drop해도 안전)
      - argmax(score) = loss impact 최소 layer 선택

    이 방식으로 TrimLLM과 동일하게 나중 layer가 먼저 선택됨.
    (이전 구현의 Frobenius norm min 방식과 달리, 실제 loss impact 기반)
    """

    def __init__(
        self,
        start_drop_epoch,
        num_drops,
        eval_dataset,
        data_collator,
        num_layers,
        scan_batches=50,
        output_dir=".",
        drop_method="zerofreeze",
        metrics_logger=None,
        drop_iter_ref=None,
        already_dropped=None,
        forced_drop_idxs="",
    ):
        self.start_drop_epoch    = start_drop_epoch
        self.num_drops           = num_drops
        self.eval_dataset        = eval_dataset
        self.data_collator       = data_collator
        self.num_layers          = num_layers
        self.scan_batches        = scan_batches
        self.output_dir          = output_dir
        self.drop_method         = drop_method
        self.metrics_logger      = metrics_logger
        self.drop_iter_ref       = drop_iter_ref  # mutable list shared with TrimLLMLoggingCallback
        # already_dropped: TrimLLMLoggingCallback과 공유하는 리스트 (n_layers_remaining 계산용)
        self.already_dropped     = already_dropped if already_dropped is not None else []
        self.already_dropped_set = set(self.already_dropped)
        # forced_drop_idxs: 지정 시 scan 없이 순서대로 drop
        if forced_drop_idxs and str(forced_drop_idxs).strip():
            self.forced_idxs = [int(x.strip()) for x in str(forced_drop_idxs).split(",") if x.strip()]
        else:
            self.forced_idxs = []

    def on_epoch_end(
        self,
        args,
        state: TrainerState,
        control: TrainerControl,
        model=None,
        **kwargs,
    ):
        epoch_done = int(state.epoch)
        n_dropped  = len(self.already_dropped)

        if epoch_done >= self.start_drop_epoch and n_dropped < self.num_drops:
            self._do_drop(args, state, model)

        return control

    def _do_drop(self, args, state, model):
        is_main   = args.local_rank in (-1, 0)
        base_model = model.module if hasattr(model, 'module') else model
        device    = next(base_model.parameters()).device

        drop_num = len(self.already_dropped) + 1

        # ── forced_drop_idxs 모드: scan 없이 미리 지정된 순서대로 drop ──────
        if self.forced_idxs:
            forced_pos = len(self.already_dropped)
            if forced_pos >= len(self.forced_idxs):
                if is_main:
                    print(f"\n[RandomDrop #{drop_num}] forced_idxs 소진 — drop 건너뜀")
                return
            drop_idx = self.forced_idxs[forced_pos]
            if is_main:
                print(
                    f"\n[RandomDrop #{drop_num}] Forced drop after epoch {int(state.epoch)}: "
                    f"layer {drop_idx}  (pre-specified order: {self.forced_idxs})"
                )
                print(f"  Already dropped layers: {self.already_dropped}")
                score_path = os.path.join(
                    self.output_dir,
                    f"layer_drop_scores_epoch{int(state.epoch)}.json",
                )
                with open(score_path, "w") as f:
                    json.dump(
                        {
                            "after_epoch": int(state.epoch),
                            "drop_num": drop_num,
                            "drop_idx": drop_idx,
                            "already_dropped": list(self.already_dropped),
                            "forced_order": self.forced_idxs,
                            "mode": "random_forced",
                        },
                        f,
                        indent=2,
                    )
                if self.metrics_logger is not None and self.drop_iter_ref is not None:
                    self.metrics_logger.log_drop_event(
                        drop_iter=drop_num,
                        epoch=state.epoch,
                        step=state.global_step,
                        drop_type='ffn',
                        dropped_layer_idx=drop_idx,
                        drop_acc=None,
                        total_attn_removed=0,
                        total_ffn_removed=drop_num,
                        attn_removed_list=[],
                        ffn_removed_list=list(self.already_dropped) + [drop_idx],
                        pre_drop_eval_acc=None,
                    )
                    self.drop_iter_ref[0] = drop_num
        else:
            # ── TrimLLM 모드: scan 기반 layer 선택 ───────────────────────────
            if is_main:
                print(
                    f"\n[TrimLLM-Drop #{drop_num}] Scanning MLP importance after epoch "
                    f"{int(state.epoch)} ({self.scan_batches} eval batches)..."
                )
                print(f"  Already dropped layers: {self.already_dropped}")

                batches = collect_eval_batches(
                    self.eval_dataset, self.data_collator, self.scan_batches, device
                )

                # baseline loss (전 layer 정상 상태)
                base_model.eval()
                baseline_total = 0.0
                with torch.no_grad():
                    for batch in batches:
                        baseline_total += base_model(**batch).loss.item()
                baseline_loss = baseline_total / max(len(batches), 1)
                acc_baseline = -baseline_loss

                scores = scan_mlp_drop_loss(
                    base_model, batches, self.num_layers, self.already_dropped_set
                )
                drop_idx = max(
                    (k for k in scores if k not in self.already_dropped_set),
                    key=scores.get,
                )

                print(f"\n[TrimLLM-Drop #{drop_num}] MLP Scan Results (-loss, 높을수록 drop 안전):")
                for i, v in sorted(scores.items(), key=lambda x: -x[1]):
                    if i in self.already_dropped_set:
                        marker = "  [already dropped]"
                    elif i == drop_idx:
                        marker = "  ← DROP"
                    else:
                        marker = ""
                    val_str = f"{v:.4f}" if v != float('-inf') else "  -inf"
                    print(f"  Layer {i:2d}: {val_str}{marker}")

                if self.metrics_logger is not None:
                    for layer_idx, score in scores.items():
                        if score == float('-inf'):
                            continue
                        self.metrics_logger.log_layer_scan(
                            drop_iter=drop_num,
                            epoch=state.epoch,
                            layer_idx=layer_idx,
                            layer_type='ffn',
                            acc=score,
                            acc_baseline=acc_baseline,
                        )

                score_path = os.path.join(
                    self.output_dir,
                    f"layer_drop_scores_epoch{int(state.epoch)}.json",
                )
                with open(score_path, "w") as f:
                    json.dump(
                        {
                            "after_epoch": int(state.epoch),
                            "drop_num": drop_num,
                            "drop_idx": drop_idx,
                            "already_dropped": list(self.already_dropped),
                            "baseline_loss": baseline_loss,
                            "scores": {
                                str(k): (v if v != float('-inf') else None)
                                for k, v in scores.items()
                            },
                        },
                        f,
                        indent=2,
                    )
            else:
                drop_idx = 0  # broadcast로 덮어씌워짐

        # 모든 rank에 drop_idx 동기화
        if dist.is_initialized():
            t = torch.tensor([drop_idx], dtype=torch.long, device=device)
            dist.broadcast(t, src=0)
            drop_idx = t.item()

        # 전 rank: drop 적용
        apply_drop(base_model, drop_idx, self.drop_method)
        self.already_dropped.append(drop_idx)
        self.already_dropped_set.add(drop_idx)

        if is_main:
            # drop event CSV logging (TrimLLM 모드만; forced 모드는 위에서 이미 처리)
            if not self.forced_idxs and self.metrics_logger is not None:
                drop_score = scores.get(drop_idx, None)
                self.metrics_logger.log_drop_event(
                    drop_iter=drop_num,
                    epoch=state.epoch,
                    step=state.global_step,
                    drop_type='ffn',
                    dropped_layer_idx=drop_idx,
                    drop_acc=drop_score,
                    total_attn_removed=0,
                    total_ffn_removed=len(self.already_dropped),
                    attn_removed_list=[],
                    ffn_removed_list=list(self.already_dropped),
                    pre_drop_eval_acc=acc_baseline,
                )
                if self.drop_iter_ref is not None:
                    self.drop_iter_ref[0] = drop_num

            tag = "RandomDrop" if self.forced_idxs else "TrimLLM-Drop"
            print(
                f"[{tag} #{len(self.already_dropped)}] "
                f"Dropped MLP at layer {drop_idx} ({self.drop_method}). "
                f"Total dropped: {self.already_dropped}\n"
            )


# ── main ─────────────────────────────────────────────────────────────────────

@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="meta-llama/Llama-3.2-1B")
    dataset: str = field(
        default="piqa",
        metadata={"help": "piqa | sciq | lex_glue | medmcqa"},
    )
    start_drop_epoch: int = field(
        default=1,
        metadata={"help": "이 epoch 완료 후 첫 번째 MLP drop 수행 (기본값 1). 이후 매 epoch마다 num_drops에 도달할 때까지 drop."},
    )
    num_drops: int = field(
        default=1,
        metadata={"help": "총 drop할 MLP layer 수 (기본값 1). start_drop_epoch부터 매 epoch 1개씩 drop."},
    )
    drop_method: str = field(
        default="zerofreeze",
        metadata={"help": "drop 방식: zerofreeze (기본, 진짜 skip) | identity (TrimLLM 방식)"},
    )
    scan_batches: int = field(
        default=50,
        metadata={"help": "importance scan에 사용할 eval 배치 수 (기본값 50)"},
    )
    forced_drop_idxs: str = field(
        default="",
        metadata={"help": "강제 drop 순서 (쉼표 구분 layer index, 예: '11,5,9'). 지정 시 scan 없이 순서대로 drop."},
    )


@dataclass
class DataArguments:
    max_length: int = field(default=512)


def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    assert model_args.dataset in ("piqa", "sciq", "lex_glue", "medmcqa"), \
        f"dataset은 piqa | sciq | lex_glue | medmcqa 중 하나여야 합니다."
    assert model_args.drop_method in ("zerofreeze", "identity"), \
        f"drop_method는 zerofreeze | identity 중 하나여야 합니다."
    assert model_args.num_drops >= 1, "num_drops는 1 이상이어야 합니다."

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path, torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model.config._name_or_path = model_args.model_name_or_path
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    num_layers   = model.config.num_hidden_layers
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,} ({total_params/1e9:.2f}B)")
    print(f"Num layers: {num_layers}")
    print(
        f"Dataset: {model_args.dataset}  |  "
        f"Start drop epoch: {model_args.start_drop_epoch}  |  "
        f"Num drops: {model_args.num_drops}  |  "
        f"Drop method: {model_args.drop_method}"
    )
    if model_args.forced_drop_idxs:
        forced_list = [int(x.strip()) for x in model_args.forced_drop_idxs.split(",") if x.strip()]
        print(f"Selection method: FORCED (random/pre-specified) → {forced_list}")
    else:
        print("Selection method: TrimLLM-style (argmax eval-loss impact) — 나중 layer 먼저 선택")

    train_dataset, eval_dataset = load_all_datasets(
        model_args.dataset, tokenizer, data_args.max_length
    )

    # raw eval dataset (tokenize 전) — MC accuracy 계산용
    _, raw_eval_dataset = load_mc_dataset(model_args.dataset)
    eval_cfg = EVAL_DATASET_CONFIGS[model_args.dataset]

    data_collator = lambda batch: collate_fn(batch, tokenizer)

    # TrimLLM-compatible metrics logger (CSV)
    # training_args.local_rank는 DDP 초기화 전엔 -1이므로 환경변수를 직접 읽는다
    import os as _os
    local_rank = int(_os.environ.get("LOCAL_RANK", -1))
    metrics_logger = TrimLLMMetricsLogger(
        output_dir=training_args.output_dir,
        task_name=model_args.dataset,
        local_rank=local_rank,
    )
    drop_iter_ref    = [0]   # mutable int ref: TrimLLMLoggingCallback ↔ LayerDropCallback
    already_dropped  = []    # mutable list ref: TrimLLMLoggingCallback ↔ LayerDropCallback

    callbacks = [
        EarlyStepCheckpointCallback(save_steps=(50, 100)),
        TrimLLMLoggingCallback(
            metrics_logger=metrics_logger,
            drop_iter_ref=drop_iter_ref,
            raw_eval_dataset=raw_eval_dataset,
            tokenizer=tokenizer,
            eval_format_fn=eval_cfg["format_prompt"],
            eval_get_gold_fn=eval_cfg["get_gold"],
            eval_options=eval_cfg["options"],
            already_dropped_ref=already_dropped,
            num_layers=num_layers,
            max_length=data_args.max_length,
        ),
        LayerDropTrimLLMCallback(
            start_drop_epoch=model_args.start_drop_epoch,
            num_drops=model_args.num_drops,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            num_layers=num_layers,
            scan_batches=model_args.scan_batches,
            output_dir=training_args.output_dir,
            drop_method=model_args.drop_method,
            metrics_logger=metrics_logger,
            drop_iter_ref=drop_iter_ref,
            already_dropped=already_dropped,
            forced_drop_idxs=model_args.forced_drop_idxs,
        ),
    ]

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    trainer.train()
    metrics_logger.close()
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    main()
