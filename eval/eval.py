import argparse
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
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm

OPTION_MAP = {0: "A", 1: "B", 2: "C", 3: "D"}

MODEL_DEFAULTS = {
    "1b": "meta-llama/Llama-3.2-1B",
    "3b": "meta-llama/Llama-3.2-3B",
    "7b": "huggyllama/llama-7b",
}


def format_prompt(doc):
    return (
        f"Question: {doc['question']}\n"
        f"Choices:\n"
        f"A. {doc['opa']}\n"
        f"B. {doc['opb']}\n"
        f"C. {doc['opc']}\n"
        f"D. {doc['opd']}\n"
        f"Answer:"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="LoRA 어댑터 경로 (checkpoint dir)")
    parser.add_argument("--model", default=None, help="base 모델 경로 (미지정 시 어댑터 경로에서 자동 추론)")
    parser.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None, help="빠른 테스트용 샘플 수 제한")
    args = parser.parse_args()

    # base 모델 자동 추론: adapter_config.json의 base_model_name_or_path
    model_path = args.model
    if model_path is None:
        adapter_config = os.path.join(args.adapter, "adapter_config.json")
        if os.path.exists(adapter_config):
            import json
            with open(adapter_config) as f:
                cfg = json.load(f)
            model_path = cfg.get("base_model_name_or_path")
            print(f"Base model (from adapter_config.json): {model_path}")
        if model_path is None:
            raise ValueError("--model을 지정하거나 adapter_config.json에 base_model_name_or_path가 있어야 합니다.")

    print(f"Base model : {model_path}")
    print(f"Adapter    : {args.adapter}")
    print(f"Split      : {args.split}")
    print(f"Limit      : {args.limit or 'all'}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    # 마지막 토큰 기준: " A" → [space, A] 두 토큰으로 분리되는 경우(llama-7b 등)에도 정확히 A 토큰을 가져옴
    option_ids = {
        opt: tokenizer(f" {opt}", add_special_tokens=False).input_ids[-1]
        for opt in ["A", "B", "C", "D"]
    }
    print(f"Option token ids: {option_ids}")
    assert len(set(option_ids.values())) == 4, f"옵션 토큰이 중복됩니다: {option_ids} — 평가 불가"

    dataset = load_dataset("medmcqa", split=args.split)
    if args.limit:
        dataset = dataset.select(range(args.limit))

    correct, total = 0, 0

    for doc in tqdm(dataset, desc="Evaluating"):
        prompt = format_prompt(doc)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=args.max_length)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits[0, -1, :]
        pred = max(["A", "B", "C", "D"], key=lambda o: logits[option_ids[o]].item())
        gold = OPTION_MAP[doc["cop"]]

        if pred == gold:
            correct += 1
        total += 1

    acc = correct / total * 100
    result_str = (
        f"\n=== Results ({args.split}) ===\n"
        f"Base model : {model_path}\n"
        f"Adapter    : {args.adapter}\n"
        f"Correct    : {correct} / {total}\n"
        f"Accuracy   : {acc:.2f}%\n"
    )
    print(result_str)

    # 결과 저장: eval_results/{size}_training/medmcqa/lora_step-{N}_{split}.txt
    size = get_size_tag(model_path)
    step = os.path.basename(args.adapter.rstrip("/")).split("-")[-1]
    out_dir = os.path.join(SCRIPT_DIR, "eval_results", f"{size}_training", "medmcqa")
    out_file = os.path.join(out_dir, f"lora_step-{step}_{args.split}.txt")
    os.makedirs(out_dir, exist_ok=True)
    with open(out_file, "w") as f:
        f.write(result_str)
    print(f"결과 저장: {out_file}")


if __name__ == "__main__":
    main()
