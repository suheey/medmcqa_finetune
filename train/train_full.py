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


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="huggyllama/llama-7b")


@dataclass
class DataArguments:
    max_length: int = field(default=512)


OPTION_MAP = {0: "A", 1: "B", 2: "C", 3: "D"}


class EarlyStepCheckpointCallback(TrainerCallback):
    """step 50, 100에 강제 저장 + save_total_limit rotation으로부터 보호.

    checkpoint-50  → 저장 후 checkpoint-early-50 으로 복사 (rotation 대상 제외)
    checkpoint-100 → 저장 후 checkpoint-early-100 으로 복사
    """

    def __init__(self, save_steps=(50, 100)):
        self.save_steps = set(save_steps)
        self._protected = set()  # 이미 복사 완료한 step

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if state.global_step in self.save_steps:
            control.should_save = True
        return control

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        step = state.global_step
        if step in self.save_steps and step not in self._protected:
            # rank 0 에서만 복사 (DDP 환경)
            if args.local_rank in (-1, 0):
                src = os.path.join(args.output_dir, f"checkpoint-{step}")
                dst = os.path.join(args.output_dir, f"checkpoint-early-{step}")
                if os.path.exists(src) and not os.path.exists(dst):
                    shutil.copytree(src, dst)
                    print(f"\n[EarlyCheckpoint] Protected: {dst}")
            self._protected.add(step)
        return control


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

    # model (full fine-tuning, no LoRA)
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model.config._name_or_path = model_args.model_name_or_path  # 체크포인트에서 tokenizer 자동 탐색용
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,} ({total_params/1e9:.2f}B) — all trainable (full fine-tuning)")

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
        callbacks=[EarlyStepCheckpointCallback(save_steps=(50, 100))],
    )

    trainer.train()
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    main()
