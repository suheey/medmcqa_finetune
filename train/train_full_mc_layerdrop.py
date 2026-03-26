"""
train_full_mc_layerdrop.py — Full MC Fine-Tuning + 1-layer MLP Drop

full FT (train_full_mc.py) 와 동일한 학습/평가 방식.
epoch drop_epoch 완료 후 activation Frobenius norm 기반으로
가장 덜 중요한 MLP 1개를 선택해 drop.

Drop 방식 (--drop_method):
  zerofreeze (기본값)
    - MLP 파라미터를 0으로 초기화 + freeze
    - forward: residual + MLP(LN(x)) = residual + 0 = residual  ← 진짜 skip
    - 체크포인트에 모든 키 유지 → eval_mc.py 정상 동작

  identity
    - TrimLLM 방식: LlamaDecoderLayer.forward를 패치해 MLP 블록 전체(LN 포함) skip
    - forward: hidden_states = hidden_states  ← 완전한 passthrough, 연산 없음
    - zerofreeze와 수치 결과 동일하지만 연산 자체를 bypass
    - 체크포인트에 MLP 키 없음 → eval_mc.py 로드 시 랜덤 초기화 주의

지원 datasets: piqa | sciq | lex_glue | medmcqa
"""

import json
import os
import shutil
import warnings
import torch

# huggingface-hub 버전 경고 suppress (transformers 5.x의 잘못된 상한 제약)
warnings.filterwarnings("ignore", message="huggingface-hub.*is required", category=UserWarning)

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

try:
    from metrics_logger import TrimLLMMetricsLogger
except ImportError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from metrics_logger import TrimLLMMetricsLogger


# ── medmcqa 데이터 처리 ───────────────────────────────────────────────────────

OPTION_MAP_4 = {0: "A", 1: "B", 2: "C", 3: "D"}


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


# ── layer drop 유틸리티 ────────────────────────────────────────────────────────

def scan_mlp_importance(base_model, eval_dataset, collate, num_layers, scan_batches, device):
    """
    rank 0 전용. eval_dataset의 일부로 MLP activation Frobenius norm 계산.
    Returns dict: {layer_idx: fro_norm}
    """
    dl = DataLoader(eval_dataset, batch_size=4, collate_fn=collate, shuffle=False)

    activation_sums   = {}
    activation_counts = {}
    hooks = []

    def make_hook(idx):
        def fn(module, inp, output):
            act = output.detach().float().cpu()
            mean_act = act.mean(dim=(0, 1))     # (hidden,) — batch·seq 평균, shape 고정
            if idx not in activation_sums:
                activation_sums[idx]   = mean_act
                activation_counts[idx] = 1
            else:
                activation_sums[idx]   += mean_act
                activation_counts[idx] += 1
        return fn

    layers = base_model.model.layers
    for i in range(num_layers):
        h = layers[i].mlp.register_forward_hook(make_hook(i))
        hooks.append(h)

    base_model.eval()
    with torch.no_grad():
        for step, batch in enumerate(dl):
            if step >= scan_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            base_model(**batch)

    for h in hooks:
        h.remove()

    scores = {}
    for i in range(num_layers):
        if activation_counts.get(i, 0) > 0:
            avg = activation_sums[i] / activation_counts[i]
            scores[i] = torch.norm(avg, p='fro').item()
        else:
            scores[i] = float('inf')

    return scores


def zero_freeze_mlp(base_model, layer_idx):
    """MLP 파라미터를 0으로 초기화 + freeze.
    forward: residual + 0 = residual  (진짜 skip connection)
    체크포인트 키 보존 → eval_mc.py 정상 동작."""
    mlp = base_model.model.layers[layer_idx].mlp
    for param in mlp.parameters():
        param.data.zero_()
        param.requires_grad = False


class _SkipMLP(nn.Module):
    """TrimLLM identity drop sentinel.
    layer.mlp 자리에 놓이지만 직접 호출되지 않음.
    대신 LlamaDecoderLayer.forward가 패치되어 MLP 블록 전체(LN 포함)를 skip."""
    def forward(self, x):
        raise RuntimeError("_SkipMLP.forward should never be called directly")


def identity_drop_mlp(base_model, layer_idx):
    """TrimLLM 방식 진짜 skip: MLP + post_attention_layernorm 완전 제거.
    TrimLLM modeling_llama.py와 동일:
        if isinstance(self.mlp, Identity): hidden_states = hidden_states
    → 레이어 인스턴스의 forward를 직접 패치해 MLP 블록 전체를 bypass."""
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
    """step loss/lr → step_metrics.csv,  eval loss → eval_metrics.csv"""

    def __init__(self, metrics_logger, drop_iter_ref):
        self.logger        = metrics_logger
        self.drop_iter_ref = drop_iter_ref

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

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None or args.local_rank not in (-1, 0):
            return
        eval_loss = metrics.get("eval_loss")
        if eval_loss is None:
            return
        self.logger.log_eval(
            epoch=state.epoch or 0,
            step=state.global_step,
            eval_loss=eval_loss,
            eval_acc=None,
            drop_iter=self.drop_iter_ref[0],
            n_layers_remaining=None,
        )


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
                    shutil.copytree(src, dst)
                    print(f"\n[EarlyCheckpoint] Protected: {dst}")
            self._protected.add(step)
        return control


class LayerDropCallback(TrainerCallback):
    """
    drop_epoch 완료 후 MLP를 drop.
    - forced_drop_idxs_list 지정 시: 순차적으로 각 drop epoch마다 1개씩 drop
    - 그 외: activation Frobenius norm 기반으로 1개 drop
    - rank 0 에서 결정 → drop_idx broadcast → 전 rank에 drop 적용
    - drop_method: 'zerofreeze' (기본) 또는 'identity'
    """

    def __init__(self, drop_epoch, eval_dataset, data_collator, num_layers,
                 scan_batches=50, output_dir=".", drop_method="zerofreeze",
                 forced_drop_idx=-1, forced_drop_idxs_list=None,
                 metrics_logger=None, drop_iter_ref=None):
        self.drop_epoch              = drop_epoch
        self.eval_dataset            = eval_dataset
        self.data_collator           = data_collator
        self.num_layers              = num_layers
        self.scan_batches            = scan_batches
        self.output_dir              = output_dir
        self.drop_method             = drop_method
        self.forced_drop_idx         = forced_drop_idx
        self.forced_drop_idxs_list   = forced_drop_idxs_list  # e.g. [-3, -4] or None
        self.metrics_logger          = metrics_logger
        self.drop_iter_ref           = drop_iter_ref
        self.drop_count              = 0
        self.already_dropped         = set()

    def on_epoch_end(self, args, state: TrainerState, control: TrainerControl,
                     model=None, **kwargs):
        epoch_done = int(state.epoch)
        if self.forced_drop_idxs_list is not None:
            # 다중 drop: drop_epoch, drop_epoch+1, ... 에서 순차적으로 drop
            target_epoch = self.drop_epoch + self.drop_count
            if epoch_done >= target_epoch and self.drop_count < len(self.forced_drop_idxs_list):
                self._do_drop(args, state, model)
        else:
            # 단일 drop (기존 동작)
            if epoch_done >= self.drop_epoch and self.drop_count == 0:
                self._do_drop(args, state, model)
        return control

    def _do_drop(self, args, state, model):
        is_main = args.local_rank in (-1, 0)

        # DDP wrapper 벗기기
        base_model = model.module if hasattr(model, 'module') else model
        device = next(base_model.parameters()).device

        # 이번 drop에 사용할 forced_idx 결정
        if self.forced_drop_idxs_list is not None:
            raw_idx = self.forced_drop_idxs_list[self.drop_count]
            is_forced = True
        else:
            raw_idx = self.forced_drop_idx
            is_forced = (raw_idx != -1)

        drop_num = self.drop_count + 1  # 1-based for display/logging
        json_fname = f"layer_drop_scores_drop{drop_num}.json" if self.forced_drop_idxs_list else "layer_drop_scores.json"

        if is_forced:
            if is_main:
                idx = raw_idx
                if idx < 0:
                    idx = self.num_layers + idx  # 음수 → 뒤에서부터
                drop_idx = idx
                print(f"\n[LayerDrop] Forced drop #{drop_num} at layer {drop_idx} "
                      f"(raw_idx={raw_idx}, num_layers={self.num_layers})")
                with open(os.path.join(self.output_dir, json_fname), "w") as f:
                    json.dump(
                        {"after_epoch": int(state.epoch),
                         "drop_num": drop_num,
                         "drop_idx": drop_idx,
                         "forced": True,
                         "scores": {}},
                        f, indent=2,
                    )
            else:
                drop_idx = 0  # broadcast로 덮어씌워짐
        else:
            # rank 0 에서 activation 스캔
            if is_main:
                print(f"\n[LayerDrop] Scanning MLP importance after epoch {int(state.epoch)} "
                      f"({self.scan_batches} eval batches)...")
                scores = scan_mlp_importance(
                    base_model, self.eval_dataset, self.data_collator,
                    self.num_layers, self.scan_batches, device,
                )
                # 이미 drop된 레이어 제외
                available = {k: v for k, v in scores.items() if k not in self.already_dropped}
                drop_idx = min(available, key=available.get)

                print("\n[LayerDrop] MLP Activation Frobenius Norms (ascending):")
                for i, v in sorted(scores.items(), key=lambda x: x[1]):
                    skip_marker  = " (already dropped)" if i in self.already_dropped else ""
                    drop_marker  = " ← DROP" if i == drop_idx else ""
                    print(f"  Layer {i:2d}: {v:.4f}{skip_marker}{drop_marker}")

                # 결과 저장
                with open(os.path.join(self.output_dir, json_fname), "w") as f:
                    json.dump(
                        {"after_epoch": int(state.epoch),
                         "drop_num": drop_num,
                         "drop_idx": drop_idx,
                         "scores": {str(k): v for k, v in scores.items()}},
                        f, indent=2,
                    )
            else:
                drop_idx = 0   # broadcast로 덮어씌워짐

        # CSV logging: scan results (scan 모드만, forced는 scores 없음)
        if is_main and self.metrics_logger is not None and not is_forced:
            acc_baseline = None  # Frobenius norm 기반은 acc_baseline 개념 없음
            for layer_idx, fro_norm in scores.items():
                if layer_idx in self.already_dropped:
                    continue
                # drop_cost = fro_norm (낮을수록 덜 중요 → 선택됨)
                self.metrics_logger.log_layer_scan(
                    drop_iter=drop_num,
                    epoch=state.epoch,
                    layer_idx=layer_idx,
                    layer_type='ffn',
                    acc=fro_norm,
                    acc_baseline=acc_baseline,
                )

        # 모든 rank에 drop_idx 동기화
        if dist.is_initialized():
            t = torch.tensor([drop_idx], dtype=torch.long, device=device)
            dist.broadcast(t, src=0)
            drop_idx = t.item()

        # 전 rank: drop 적용
        apply_drop(base_model, drop_idx, self.drop_method)
        self.already_dropped.add(drop_idx)
        self.drop_count += 1

        if is_main:
            # CSV drop event logging
            if self.metrics_logger is not None:
                drop_score = scores.get(drop_idx) if not is_forced else None
                self.metrics_logger.log_drop_event(
                    drop_iter=drop_num,
                    epoch=state.epoch,
                    step=state.global_step,
                    drop_type='ffn',
                    dropped_layer_idx=drop_idx,
                    drop_acc=drop_score,
                    total_attn_removed=0,
                    total_ffn_removed=self.drop_count,
                    attn_removed_list=[],
                    ffn_removed_list=list(self.already_dropped),
                )
                if self.drop_iter_ref is not None:
                    self.drop_iter_ref[0] = drop_num

            if self.drop_method == "identity":
                print(f"[LayerDrop] Dropped MLP at layer {drop_idx} "
                      f"(replaced with nn.Identity — TrimLLM style)\n")
            else:
                print(f"[LayerDrop] Dropped MLP at layer {drop_idx} "
                      f"(weights zeroed & frozen — true skip connection)\n")


# ── main ─────────────────────────────────────────────────────────────────────

@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="meta-llama/Llama-3.2-1B")
    dataset: str = field(
        default="piqa",
        metadata={"help": "piqa | sciq | lex_glue | medmcqa"},
    )
    drop_epoch: int = field(
        default=1,
        metadata={"help": "이 epoch 완료 후 MLP drop 수행 (기본값 1)"},
    )
    drop_method: str = field(
        default="zerofreeze",
        metadata={"help": "drop 방식: zerofreeze (기본, 진짜 skip) | identity (TrimLLM 방식)"},
    )
    scan_batches: int = field(
        default=50,
        metadata={"help": "importance scan에 사용할 eval 배치 수 (기본값 50)"},
    )
    forced_drop_idx: int = field(
        default=-1,
        metadata={"help": "scan 없이 고정 레이어 drop. 음수면 뒤에서부터 (예: -3 = 뒤에서 3번째). -1이면 scan 사용 (기본값)"},
    )
    forced_drop_idxs: str = field(
        default="",
        metadata={"help": "쉼표 구분 다중 drop 레이어 목록 (예: '-3,-4'). 지정 시 forced_drop_idx 무시. 비어있으면 단일 drop 모드"},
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

    # 다중 drop 리스트 파싱 (예: "-3,-4" → [-3, -4])
    forced_drop_idxs_list = None
    if model_args.forced_drop_idxs:
        forced_drop_idxs_list = [int(x.strip()) for x in model_args.forced_drop_idxs.split(",") if x.strip()]

    _tok_file = os.path.join(model_args.model_name_or_path, "tokenizer.json")
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        tokenizer_file=_tok_file if os.path.exists(_tok_file) else None,
    )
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

    num_layers = model.config.num_hidden_layers
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,} ({total_params/1e9:.2f}B)")
    print(f"Num layers: {num_layers}")
    print(f"Dataset: {model_args.dataset}  |  Drop epoch: {model_args.drop_epoch}  |  Drop method: {model_args.drop_method}")

    train_dataset, eval_dataset = load_all_datasets(
        model_args.dataset, tokenizer, data_args.max_length
    )

    data_collator = lambda batch: collate_fn(batch, tokenizer)

    local_rank = training_args.local_rank if hasattr(training_args, 'local_rank') else -1
    metrics_logger = TrimLLMMetricsLogger(
        output_dir=training_args.output_dir,
        task_name=model_args.dataset,
        local_rank=local_rank,
    )
    drop_iter_ref = [0]

    callbacks = [
        EarlyStepCheckpointCallback(save_steps=(50, 100)),
        TrimLLMLoggingCallback(metrics_logger=metrics_logger, drop_iter_ref=drop_iter_ref),
        LayerDropCallback(
            drop_epoch=model_args.drop_epoch,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            num_layers=num_layers,
            scan_batches=model_args.scan_batches,
            output_dir=training_args.output_dir,
            drop_method=model_args.drop_method,
            forced_drop_idx=model_args.forced_drop_idx,
            forced_drop_idxs_list=forced_drop_idxs_list,
            metrics_logger=metrics_logger,
            drop_iter_ref=drop_iter_ref,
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
