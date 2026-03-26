"""
train_full_mc.py — PIQA / SciQ / LexGLUE(case_hold) Full Fine-Tuning
train_full.py 구조 그대로, dataset만 교체 (EarlyStepCheckpoint 동일 적용)
"""

import os
import shutil
import torch
from dataclasses import dataclass, field
from datasets import load_dataset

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

from train_mc import (
    FORMAT_FN, DATASET_FIELDS, load_mc_dataset, preprocess, collate_fn,
)


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="meta-llama/Llama-3.2-1B")
    dataset: str = field(default="piqa", metadata={"help": "piqa | sciq | lex_glue"})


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
            if args.local_rank in (-1, 0):
                src = os.path.join(args.output_dir, f"checkpoint-{step}")
                dst = os.path.join(args.output_dir, f"checkpoint-early-{step}")
                if os.path.exists(src) and not os.path.exists(dst):
                    shutil.copytree(src, dst)
                    print(f"\n[EarlyCheckpoint] Protected: {dst}")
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

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path, torch_dtype=torch.bfloat16,
    )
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
