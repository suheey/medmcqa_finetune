"""
eval_mc.py — PIQA / MedMCQA / LexGLUE(case_hold) 평가 (base 모델 / full FT 체크포인트)
기존 eval_base.py 방식 그대로: "Answer:" 다음 토큰 logit argmax

Usage:
  python eval_mc.py --dataset piqa    --model meta-llama/Llama-3.2-1B
  python eval_mc.py --dataset medmcqa --model meta-llama/Llama-3.2-1B
  python eval_mc.py --dataset lex_glue --model meta-llama/Llama-3.2-1B
  python eval_mc.py --dataset piqa    --model output_full_1b/checkpoint-1000 --tokenizer meta-llama/Llama-3.2-1B
"""

import argparse
import glob
import json
import os

import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_adaptive_model(model_path, load_kwargs):
    """
    config.mlp_intermediate_sizes 가 있는 adaptive pruned 모델을 올바르게 로드.
    train_full_mc.py 의 _load_model_adaptive 와 동일한 방식.
    해당 키가 없으면 None 반환 (일반 from_pretrained 사용).

    quantization 지원:
      BnB quantization은 레이어 교체 후 적용해야 하므로,
      full precision으로 올바른 아키텍처를 구성한 뒤 post-hoc으로 quantize.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    if not os.path.isdir(model_path):
        return None
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    per_layer_sizes = getattr(config, "mlp_intermediate_sizes", None)
    if per_layer_sizes is None:
        return None

    torch_dtype = load_kwargs.get("torch_dtype", torch.bfloat16)
    quant_cfg   = load_kwargs.get("quantization_config", None)

    # quantization_config / device_map 제외하고 full precision으로 로드
    # (레이어 교체 전에 quantize하면 교체 시 quantization이 날아가기 때문)
    init_kwargs = {k: v for k, v in load_kwargs.items()
                   if k not in ("device_map", "quantization_config")}
    print(f"[load] Detected adaptive pruning: per-layer MLP sizes = {per_layer_sizes}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, ignore_mismatched_sizes=True, **init_kwargs
    )

    for li, layer in enumerate(model.model.layers):
        n_keep = per_layer_sizes[li]
        if n_keep == config.intermediate_size:
            continue
        mlp = layer.mlp
        hidden   = mlp.gate_proj.in_features
        out      = mlp.down_proj.out_features
        has_bias = mlp.gate_proj.bias is not None
        mlp.gate_proj = nn.Linear(hidden, n_keep, bias=has_bias, dtype=torch_dtype)
        mlp.up_proj   = nn.Linear(hidden, n_keep, bias=has_bias, dtype=torch_dtype)
        mlp.down_proj  = nn.Linear(n_keep, out,   bias=has_bias, dtype=torch_dtype)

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
    print(f"[load] Adaptive model loaded. missing={len(missing)}, unexpected={len(unexpected)}")

    # post-hoc quantization: 올바른 아키텍처 + 가중치 로드 후 적용
    if quant_cfg is not None:
        try:
            from bitsandbytes.nn import Linear8bitLt, Linear4bit, Params4bit
            bits = 4 if getattr(quant_cfg, "load_in_4bit", False) else 8
            print(f"[load] Applying post-hoc {bits}bit quantization to MLP layers ...")
            for li, layer in enumerate(model.model.layers):
                mlp = layer.mlp
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    lin = getattr(mlp, attr)
                    if bits == 8:
                        q = Linear8bitLt(
                            lin.in_features, lin.out_features,
                            bias=lin.bias is not None,
                            has_fp16_weights=False,
                        )
                        q.weight = lin.weight
                        if lin.bias is not None:
                            q.bias = lin.bias
                    else:  # 4bit
                        q = Linear4bit(
                            lin.in_features, lin.out_features,
                            bias=lin.bias is not None,
                            compute_dtype=torch_dtype,
                            quant_type=getattr(quant_cfg, "bnb_4bit_quant_type", "nf4"),
                        )
                        q.weight = Params4bit(
                            lin.weight.data, requires_grad=False,
                            quant_type=getattr(quant_cfg, "bnb_4bit_quant_type", "nf4"),
                        )
                        if lin.bias is not None:
                            q.bias = lin.bias
                    setattr(mlp, attr, q)
            print(f"[load] {bits}bit quantization applied.")
        except Exception as e:
            print(f"[load] Quantization failed ({e}), falling back to full precision.")

    model.cuda()
    return model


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
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM


# ── 데이터셋 설정 ──────────────────────────────────────────────────────────────

OPTION_MAP_2 = {0: "A", 1: "B"}
OPTION_MAP_4 = {0: "A", 1: "B", 2: "C", 3: "D"}
OPTION_MAP_5 = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}


def format_piqa(doc):
    return (
        f"Question: {doc['goal']}\n"
        f"Choices:\n"
        f"A. {doc['sol1']}\n"
        f"B. {doc['sol2']}\n"
        f"Answer:"
    )

def format_medmcqa(doc):
    return (
        f"Question: {doc['question']}\n"
        f"Choices:\n"
        f"A. {doc['opa']}\n"
        f"B. {doc['opb']}\n"
        f"C. {doc['opc']}\n"
        f"D. {doc['opd']}\n"
        f"Answer:"
    )

def format_lex_glue(doc):
    e = doc["endings"]
    return (
        f"Question: {doc['context']}\n"
        f"Choices:\n"
        f"A. {e[0]}\n"
        f"B. {e[1]}\n"
        f"C. {e[2]}\n"
        f"D. {e[3]}\n"
        f"E. {e[4]}\n"
        f"Answer:"
    )

def format_pubmedqa(doc):
    ctx = " ".join(doc["context"]["contexts"])
    return (
        f"Context: {ctx}\n"
        f"Question: {doc['question']}\n"
        f"Choices:\n"
        f"A. yes\n"
        f"B. no\n"
        f"C. maybe\n"
        f"Answer:"
    )

DATASET_CONFIGS = {
    "piqa": {
        "load":          lambda: load_dataset("piqa", split="validation", trust_remote_code=True),
        "format_prompt": format_piqa,
        "option_map":    OPTION_MAP_2,
        "get_gold":      lambda doc: OPTION_MAP_2[doc["label"]],
        "options":       ["A", "B"],
    },
    "medmcqa": {
        "load":          lambda: load_dataset("medmcqa", split="validation", trust_remote_code=True),
        "format_prompt": format_medmcqa,
        "option_map":    OPTION_MAP_4,
        "get_gold":      lambda doc: OPTION_MAP_4[doc["cop"]],
        "options":       ["A", "B", "C", "D"],
    },
    "lex_glue": {
        "load":          lambda: load_dataset("lex_glue", "case_hold", split="validation", trust_remote_code=True),
        "format_prompt": format_lex_glue,
        "option_map":    OPTION_MAP_5,
        "get_gold":      lambda doc: OPTION_MAP_5[doc["label"]],
        "options":       ["A", "B", "C", "D", "E"],
    },
    "pubmedqa": {
        "load":          lambda: load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train", trust_remote_code=True),
        "format_prompt": format_pubmedqa,
        "option_map":    {"yes": "A", "no": "B", "maybe": "C"},
        "get_gold":      lambda doc: {"yes": "A", "no": "B", "maybe": "C"}[doc["final_decision"]],
        "options":       ["A", "B", "C"],
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",    required=True, choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument("--model",      required=True)
    parser.add_argument("--tokenizer",  default=None)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--limit",        type=int, default=None)
    parser.add_argument("--quantization", default=None, choices=["8bit", "4bit"],
                        help="BitsAndBytes 양자화: 8bit | 4bit (미지정 시 bfloat16 full precision)")
    parser.add_argument("--tag", default=None,
                        help="저장 파일명 prefix (예: trimllm_full → trimllm_full-{step}.txt). 미지정 시 full_step-{step}.txt")
    args = parser.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]

    # tokenizer 경로 자동 탐색 (eval_base.py 방식 동일)
    tok_path = args.tokenizer
    if tok_path is None:
        config_file = os.path.join(args.model, "config.json")
        if os.path.isdir(args.model) and os.path.exists(config_file):
            with open(config_file) as f:
                c = json.load(f)
            name = c.get("_name_or_path")
            if name and name not in (None, "None"):
                tok_path = name
                print(f"Tokenizer : {tok_path} (config에서 자동 탐색)")
    if tok_path is None:
        tok_path = args.model

    print(f"Dataset      : {args.dataset}")
    print(f"Model        : {args.model}")
    print(f"Quantization : {args.quantization or 'none (bfloat16)'}")
    print(f"Limit        : {args.limit or 'all'}")

    tokenizer = AutoTokenizer.from_pretrained(tok_path)
    tokenizer.pad_token = tokenizer.eos_token

    bnb_config = build_bnb_config(args.quantization)
    load_kwargs = dict(device_map="auto", local_files_only=os.path.isdir(args.model))
    if bnb_config:
        load_kwargs["quantization_config"] = bnb_config
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16

    # LoRA 체크포인트 감지: adapter_config.json이 있으면 PeftModel로 직접 로드
    adapter_cfg_path = os.path.join(args.model, "adapter_config.json")
    adaptive_model = _load_adaptive_model(args.model, load_kwargs)
    if adaptive_model is not None:
        model = adaptive_model
    elif os.path.exists(adapter_cfg_path):
        with open(adapter_cfg_path) as f:
            adapter_cfg = json.load(f)
        base_model_path = adapter_cfg.get("base_model_name_or_path", tok_path)
        from peft import PeftModel
        base_model = AutoModelForCausalLM.from_pretrained(base_model_path, **load_kwargs)
        model = PeftModel.from_pretrained(base_model, args.model)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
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
    quant_tag = f"_{args.quantization}" if args.quantization else ""
    result_str = (
        f"\n=== Results [{args.dataset}] ===\n"
        f"Model        : {args.model}\n"
        f"Quantization : {args.quantization or 'none (bfloat16)'}\n"
        f"Correct      : {correct} / {total}\n"
        f"Accuracy     : {acc:.2f}%\n"
    )
    print(result_str)



if __name__ == "__main__":
    main()
