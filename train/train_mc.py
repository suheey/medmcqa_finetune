"""
train_mc.py — PIQA / SciQ / LexGLUE(case_hold) LoRA 학습
train.py 구조 그대로, dataset만 교체

Usage: run_train_mc.sh 로 실행 (직접 실행 시 아래 참고)
  torchrun --nproc_per_node=8 train_mc.py \
    --dataset piqa --model_name_or_path meta-llama/Llama-3.2-1B \
    --output_dir ./output_piqa_lora_1b ...
"""

import hashlib
import os
import random
import torch
from dataclasses import dataclass, field
from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    HfArgumentParser,
)
from peft import LoraConfig, get_peft_model, TaskType


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="meta-llama/Llama-3.2-1B")
    dataset: str = field(default="piqa", metadata={"help": "piqa | sciq | lex_glue"})
    lora_r: int = field(default=8)
    lora_alpha: int = field(default=16)
    lora_dropout: float = field(default=0.05)


@dataclass
class DataArguments:
    max_length: int = field(default=512)


# ── 데이터셋별 format_example ─────────────────────────────────────────────────

def format_piqa(doc):
    prompt = (
        f"Question: {doc['goal']}\n"
        f"Choices:\nA. {doc['sol1']}\nB. {doc['sol2']}\nAnswer:"
    )
    answer = " A" if doc["label"] == 0 else " B"
    return prompt, answer


def _sciq_shuffle(doc):
    seed = int(hashlib.md5(doc['question'].encode()).hexdigest(), 16) % (2**32)
    rng = random.Random(seed)
    choices = [doc['distractor1'], doc['distractor2'], doc['distractor3'], doc['correct_answer']]
    indices = list(range(4))
    rng.shuffle(indices)
    shuffled = [choices[i] for i in indices]
    correct_pos = indices.index(3)  # correct_answer was at index 3
    return shuffled, correct_pos


def format_sciq(doc):
    shuffled, correct_pos = _sciq_shuffle(doc)
    prefix = f"{doc['support']}\n" if doc["support"].strip() else ""
    prompt = (
        f"{prefix}Question: {doc['question']}\n"
        f"Choices:\nA. {shuffled[0]}\nB. {shuffled[1]}\n"
        f"C. {shuffled[2]}\nD. {shuffled[3]}\nAnswer:"
    )
    answer = f" {OPTION_MAP_4[correct_pos]}"
    return prompt, answer


OPTION_MAP_5 = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}

def format_lex_glue(doc):
    e = doc["endings"]
    prompt = (
        f"Question: {doc['context']}\n"
        f"Choices:\nA. {e[0]}\nB. {e[1]}\nC. {e[2]}\nD. {e[3]}\nE. {e[4]}\nAnswer:"
    )
    answer = f" {OPTION_MAP_5[doc['label']]}"
    return prompt, answer


OPTION_MAP_4 = {0: "A", 1: "B", 2: "C", 3: "D"}

def format_medmcqa(doc):
    prompt = (
        f"Question: {doc['question']}\n"
        f"Choices:\nA. {doc['opa']}\nB. {doc['opb']}\nC. {doc['opc']}\nD. {doc['opd']}\nAnswer:"
    )
    return prompt, f" {OPTION_MAP_4[doc['cop']]}"


FORMAT_FN = {
    "piqa":     format_piqa,
    "sciq":     format_sciq,
    "lex_glue": format_lex_glue,
    "medmcqa":  format_medmcqa,
}

DATASET_FIELDS = {
    "piqa":     ["goal", "sol1", "sol2", "label"],
    "sciq":     ["question", "distractor1", "distractor2", "distractor3", "correct_answer", "support"],
    "lex_glue": ["context", "endings", "label"],
    "medmcqa":  ["question", "opa", "opb", "opc", "opd", "cop"],
}


def load_mc_dataset(name):
    if name == "piqa":
        ds = load_dataset("piqa", trust_remote_code=True)
        return ds["train"], ds["validation"]
    elif name == "sciq":
        ds = load_dataset("sciq", trust_remote_code=True)
        return ds["train"], ds["validation"]
    elif name == "lex_glue":
        ds = load_dataset("lex_glue", "case_hold", trust_remote_code=True)
        return ds["train"], ds["validation"]
    elif name == "medmcqa":
        ds = load_dataset("medmcqa")
        return ds["train"], ds["validation"]
    else:
        raise ValueError(f"Unknown dataset: {name}")


def preprocess(examples, tokenizer, max_length, format_fn, fields):
    input_ids_list, labels_list = [], []
    n = len(examples[fields[0]])
    for i in range(n):
        doc = {k: examples[k][i] for k in fields}
        prompt, answer = format_fn(doc)

        prompt_ids = tokenizer(prompt, add_special_tokens=True).input_ids
        answer_ids = tokenizer(answer, add_special_tokens=False).input_ids

        input_ids = (prompt_ids + answer_ids + [tokenizer.eos_token_id])[:max_length]
        labels    = ([-100] * len(prompt_ids) + answer_ids + [tokenizer.eos_token_id])[:max_length]

        input_ids_list.append(input_ids)
        labels_list.append(labels)

    return {"input_ids": input_ids_list, "labels": labels_list}


def collate_fn(batch, tokenizer):
    input_ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(b["input_ids"]) for b in batch],
        batch_first=True, padding_value=tokenizer.pad_token_id,
    )
    labels = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(b["labels"]) for b in batch],
        batch_first=True, padding_value=-100,
    )
    return {"input_ids": input_ids, "labels": labels,
            "attention_mask": input_ids.ne(tokenizer.pad_token_id).long()}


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

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=model_args.lora_r,
        lora_alpha=model_args.lora_alpha,
        lora_dropout=model_args.lora_dropout,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()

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
    )

    trainer.train()
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    main()
