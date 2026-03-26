import os
import torch
from dataclasses import dataclass, field
from typing import Optional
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
    model_name_or_path: str = field(default="huggyllama/llama-7b")
    lora_r: int = field(default=8)
    lora_alpha: int = field(default=16)
    lora_dropout: float = field(default=0.05)


@dataclass
class DataArguments:
    max_length: int = field(default=512)


OPTION_MAP = {0: "A", 1: "B", 2: "C", 3: "D"}


def format_example(doc):
    prompt = (
        f"Question: {doc['question']}\n"
        f"Choices:\n"
        f"A. {doc['opa']}\n"
        f"B. {doc['opb']}\n"
        f"C. {doc['opc']}\n"
        f"D. {doc['opd']}\n"
        f"Answer:"
    )
    answer = f" {OPTION_MAP[doc['cop']]}"
    return prompt, answer


def preprocess(examples, tokenizer, max_length):
    input_ids_list = []
    labels_list = []

    for i in range(len(examples["question"])):
        doc = {k: examples[k][i] for k in ["question", "opa", "opb", "opc", "opd", "cop"]}
        prompt, answer = format_example(doc)

        prompt_ids = tokenizer(prompt, add_special_tokens=True).input_ids
        answer_ids = tokenizer(answer, add_special_tokens=False).input_ids

        input_ids = prompt_ids + answer_ids + [tokenizer.eos_token_id]
        labels = [-100] * len(prompt_ids) + answer_ids + [tokenizer.eos_token_id]

        input_ids = input_ids[:max_length]
        labels = labels[:max_length]

        input_ids_list.append(input_ids)
        labels_list.append(labels)

    return {"input_ids": input_ids_list, "labels": labels_list}


def collate_fn(batch, tokenizer):
    input_ids = [torch.tensor(b["input_ids"]) for b in batch]
    labels = [torch.tensor(b["labels"]) for b in batch]

    input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids, batch_first=True, padding_value=tokenizer.pad_token_id
    )
    labels = torch.nn.utils.rnn.pad_sequence(
        labels, batch_first=True, padding_value=-100
    )
    attention_mask = input_ids.ne(tokenizer.pad_token_id).long()

    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # model
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False

    # LoRA - 논문과 동일: q_proj, v_proj만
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

    # dataset
    dataset = load_dataset("medmcqa")
    train_dataset = dataset["train"]
    eval_dataset = dataset["validation"]

    train_dataset = train_dataset.map(
        lambda x: preprocess(x, tokenizer, data_args.max_length),
        batched=True,
        remove_columns=train_dataset.column_names,
    )
    eval_dataset = eval_dataset.map(
        lambda x: preprocess(x, tokenizer, data_args.max_length),
        batched=True,
        remove_columns=eval_dataset.column_names,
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
