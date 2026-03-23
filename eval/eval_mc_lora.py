"""
eval_mc_lora.py — PIQA / SciQ / LexGLUE(case_hold) 평가 (LoRA 어댑터)
기존 eval.py 방식 그대로: "Answer:" 다음 토큰 logit argmax

Usage:
  python eval_mc_lora.py --dataset piqa     --adapter output_1b/checkpoint-2858
  python eval_mc_lora.py --dataset sciq     --adapter output_1b/checkpoint-2858
  python eval_mc_lora.py --dataset lex_glue --adapter output_1b/checkpoint-2858
"""

import argparse
import json
import os

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def get_size_tag(model_path):
    p = model_path.lower()
    if "1b" in p: return "1b"
    if "3b" in p: return "3b"
    if "7b" in p: return "7b"
    return "unknown"
from datasets import load_dataset
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

from eval_mc import DATASET_CONFIGS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",    required=True, choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument("--adapter",    required=True, help="LoRA 어댑터 경로")
    parser.add_argument("--model",      default=None,  help="base 모델 경로 (미지정 시 adapter_config.json에서 자동 탐색)")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--limit",      type=int, default=None)
    args = parser.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]

    # base 모델 자동 탐색 (eval.py 방식 동일)
    model_path = args.model
    if model_path is None:
        adapter_cfg_file = os.path.join(args.adapter, "adapter_config.json")
        if os.path.exists(adapter_cfg_file):
            with open(adapter_cfg_file) as f:
                model_path = json.load(f).get("base_model_name_or_path")
            print(f"Base model (adapter_config.json): {model_path}")
    if model_path is None:
        raise ValueError("--model을 지정하거나 adapter_config.json에 base_model_name_or_path가 있어야 합니다.")

    print(f"Dataset   : {args.dataset}")
    print(f"Base model: {model_path}")
    print(f"Adapter   : {args.adapter}")
    print(f"Limit     : {args.limit or 'all'}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="auto",
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    options = cfg["options"]
    option_ids = {
        opt: tokenizer(f" {opt}", add_special_tokens=False).input_ids[-1]
        for opt in options
    }
    print(f"Option token ids: {option_ids}")
    assert len(set(option_ids.values())) == len(options), \
        f"옵션 토큰 중복: {option_ids}"

    dataset = cfg["load"]()
    if args.limit:
        dataset = dataset.select(range(args.limit))

    correct, total = 0, 0

    for doc in tqdm(dataset, desc=f"Evaluating [{args.dataset}]"):
        prompt = cfg["format_prompt"](doc)
        gold   = cfg["get_gold"](doc)

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=args.max_length)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits[0, -1, :]
        pred = max(options, key=lambda o: logits[option_ids[o]].item())

        if pred == gold:
            correct += 1
        total += 1

    acc = correct / total * 100
    result_str = (
        f"\n=== Results [{args.dataset}] ===\n"
        f"Base model: {model_path}\n"
        f"Adapter   : {args.adapter}\n"
        f"Correct   : {correct} / {total}\n"
        f"Accuracy  : {acc:.2f}%\n"
    )
    print(result_str)



if __name__ == "__main__":
    main()
