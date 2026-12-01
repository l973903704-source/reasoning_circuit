"""运行目录中的数据格式、模型版本和有明确分母的统计量。"""
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def dump(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def fraction(n, d):
    return {"numerator": n, "denominator": d, "rate": n / d if d else None}


def model_ref(name, revision):
    cfg = AutoConfig.from_pretrained(name, revision=revision)
    if cfg.model_type != "qwen2":
        raise ValueError("Expected Qwen2 architecture")
    if Path(name).is_dir():
        name = str(Path(name).resolve())
    return {"name": name, "revision": getattr(cfg, "_commit_hash", None) or revision}


def tokenizer(ref):
    return AutoTokenizer.from_pretrained(ref["name"], revision=ref["revision"], use_fast=True)


def frozen_model(ref):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a BF16-capable CUDA GPU for this experiment.")
    model = AutoModelForCausalLM.from_pretrained(
        ref["name"], revision=ref["revision"], torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    return model.to("cuda").eval().requires_grad_(False)
