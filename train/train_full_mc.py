"""
train_full_mc.py — PIQA / MedMCQA / LexGLUE(case_hold) Full Fine-Tuning
train_full.py 구조 그대로, dataset만 교체 (EarlyStepCheckpoint 동일 적용)
"""

import glob
import os
import shutil
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from datasets import load_dataset

from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    HfArgumentParser,
    TrainerCallback,
    TrainerState,
    TrainerControl,
)


def _load_model_adaptive(model_path: str, torch_dtype=torch.bfloat16):
    """
    Adaptive pruning으로 레이어별 intermediate_size가 다른 모델을 올바르게 로드.
    config.mlp_intermediate_sizes 가 있으면 per-layer 크기로 MLP를 재구성한 뒤
    저장된 weights를 수동으로 로드.
    없으면 일반 from_pretrained 사용.
    """
    config = AutoConfig.from_pretrained(model_path)
    per_layer_sizes = getattr(config, "mlp_intermediate_sizes", None)

    if per_layer_sizes is None:
        return AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch_dtype)

    # 1) 원본 config (intermediate_size=8192) 로 기본 아키텍처 생성
    print(f"[load] Detected adaptive pruning: per-layer MLP sizes = {per_layer_sizes}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch_dtype, ignore_mismatched_sizes=True,
    )

    # 2) 각 레이어 MLP를 per-layer 크기로 재구성 (weights는 아직 로드 안 됨)
    for li, layer in enumerate(model.model.layers):
        n_keep = per_layer_sizes[li]
        if n_keep == config.intermediate_size:
            continue
        mlp = layer.mlp
        hidden = mlp.gate_proj.in_features
        out    = mlp.down_proj.out_features
        has_bias = mlp.gate_proj.bias is not None

        new_gate = nn.Linear(hidden, n_keep, bias=has_bias, dtype=torch_dtype)
        new_up   = nn.Linear(hidden, n_keep, bias=has_bias, dtype=torch_dtype)
        new_down = nn.Linear(n_keep, out,    bias=has_bias, dtype=torch_dtype)
        mlp.gate_proj = new_gate
        mlp.up_proj   = new_up
        mlp.down_proj  = new_down

    # 3) safetensors weights 수동 로드
    try:
        from safetensors.torch import load_file as st_load
        st_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
        state_dict = {}
        for sf in st_files:
            state_dict.update(st_load(sf, device="cpu"))
    except Exception:
        bin_files = sorted(glob.glob(os.path.join(model_path, "*.bin")))
        state_dict = {}
        for bf in bin_files:
            state_dict.update(torch.load(bf, map_location="cpu"))

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    non_elastic_unexpected = [k for k in unexpected if "elastic" not in k]
    if non_elastic_unexpected:
        print(f"[load] Unexpected keys: {non_elastic_unexpected[:5]}")
    if missing:
        print(f"[load] Missing keys: {missing[:5]}")
    print(f"[load] Adaptive pruned model loaded. "
          f"missing={len(missing)}, unexpected={len(unexpected)}")
    return model

from train_mc import (
    FORMAT_FN, DATASET_FIELDS, load_mc_dataset, preprocess, collate_fn,
)


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="meta-llama/Llama-3.2-1B")
    dataset: str = field(default="piqa", metadata={"help": "piqa | medmcqa | lex_glue"})


@dataclass
class DataArguments:
    max_length: int = field(default=512)


class EarlyStepCheckpointCallback(TrainerCallback):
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
            if state.is_local_process_zero:
                src = os.path.join(args.output_dir, f"checkpoint-{step}")
                dst = os.path.join(args.output_dir, f"checkpoint-early-{step}")
                if os.path.exists(src):
                    try:
                        shutil.copytree(src, dst, dirs_exist_ok=True,
                                        copy_function=shutil.copy)
                        print(f"\n[EarlyCheckpoint] Protected: {dst}")
                    except (shutil.Error, OSError) as e:
                        print(f"\n[EarlyCheckpoint] Warning: could not copy "
                              f"{src} → {dst}: {e}")
            self._protected.add(step)
        return control


def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    assert model_args.dataset in FORMAT_FN, \
        f"dataset은 {list(FORMAT_FN.keys())} 중 하나여야 합니다."

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = _load_model_adaptive(model_args.model_name_or_path, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.config._name_or_path = model_args.model_name_or_path
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,} ({total_params/1e9:.2f}B) — full fine-tuning")

    train_raw, eval_raw = load_mc_dataset(model_args.dataset)
    fmt_fn = FORMAT_FN[model_args.dataset]
    fields = DATASET_FIELDS[model_args.dataset]

    train_dataset = train_raw.map(
        lambda x: preprocess(x, tokenizer, data_args.max_length, fmt_fn, fields),
        batched=True, remove_columns=train_raw.column_names,
    )
    eval_dataset = eval_raw.map(
        lambda x: preprocess(x, tokenizer, data_args.max_length, fmt_fn, fields),
        batched=True, remove_columns=eval_raw.column_names,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=lambda batch: collate_fn(batch, tokenizer),
        callbacks=[EarlyStepCheckpointCallback(save_steps=(50, 100))],
    )

    trainer.train()
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    main()
