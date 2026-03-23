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


def build_bnb_config(quantization):
    from transformers import BitsAndBytesConfig
    if quantization == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    elif quantization == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    return None


from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

OPTION_MAP = {0: "A", 1: "B", 2: "C", 3: "D"}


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
    parser.add_argument("--model", default="huggyllama/llama-7b")
    parser.add_argument("--tokenizer", default=None, help="tokenizer 경로 (미지정 시 --model과 동일). full fine-tuning checkpoint처럼 tokenizer가 없을 때 base 모델 경로 지정")
    parser.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None, help="평가할 샘플 수 제한 (빠른 테스트용)")
    parser.add_argument("--quantization", default=None, choices=["8bit", "4bit"],
                        help="BitsAndBytes 양자화: 8bit | 4bit (미지정 시 bfloat16 full precision)")
    parser.add_argument("--tag", default=None,
                        help="저장 파일명 prefix (예: trimllm_full → trimllm_full-{step}_{split}.txt). 미지정 시 full_step-{step}_{split}.txt")
    args = parser.parse_args()

    # tokenizer 경로 결정: 명시 > config._name_or_path > model 경로 그대로
    tokenizer_path = args.tokenizer
    if tokenizer_path is None:
        config_file = os.path.join(args.model, "config.json")
        if os.path.isdir(args.model) and os.path.exists(config_file):
            import json
            with open(config_file) as f:
                cfg = json.load(f)
            name_or_path = cfg.get("_name_or_path")
            if name_or_path and name_or_path != "None":
                tokenizer_path = name_or_path
                print(f"Tokenizer : {tokenizer_path} (config._name_or_path에서 자동 탐색)")
        if tokenizer_path is None:
            tokenizer_path = args.model

    print(f"Model        : {args.model}")
    if tokenizer_path != args.model:
        print(f"Tokenizer    : {tokenizer_path}")
    print(f"Split        : {args.split}")
    print(f"Quantization : {args.quantization or 'none (bfloat16)'}")
    print(f"Limit        : {args.limit or 'all'}")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    tokenizer.pad_token = tokenizer.eos_token

    bnb_config = build_bnb_config(args.quantization)
    load_kwargs = dict(device_map="auto", local_files_only=os.path.isdir(args.model))
    if bnb_config:
        load_kwargs["quantization_config"] = bnb_config
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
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
        f"Model   : {args.model}\n"
        f"Correct : {correct} / {total}\n"
        f"Accuracy: {acc:.2f}%\n"
    )
    print(result_str)

    # 결과 저장: eval_results/{no_training|{size}_training}/medmcqa/
    quant_tag = f"_{args.quantization}" if args.quantization else ""
    if os.path.isdir(args.model):
        # full FT 체크포인트
        size = get_size_tag(tokenizer_path)
        step = os.path.basename(args.model.rstrip("/")).split("-")[-1]
        out_dir = os.path.join(SCRIPT_DIR, "eval_results", f"{size}_training", "medmcqa")
        prefix = args.tag if args.tag else "full"
        out_file = os.path.join(out_dir, f"{prefix}-{step}{quant_tag}_{args.split}.txt")
    else:
        # base 모델 (no training)
        size = get_size_tag(args.model)
        out_dir = os.path.join(SCRIPT_DIR, "eval_results", "no_training", "medmcqa")
        out_file = os.path.join(out_dir, f"llama-{size}{quant_tag}_{args.split}.txt")
    os.makedirs(out_dir, exist_ok=True)
    with open(out_file, "w") as f:
        f.write(result_str)
    print(f"결과 저장: {out_file}")


if __name__ == "__main__":
    main()
