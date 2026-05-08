"""3-prompt generation smell test."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from quadrotor.affine import affine_quantize_groupwise, affine_dequantize_groupwise
from quadrotor.quantize import QuadRotorConfig, encode_tensor, decode_tensor
from quadrotor.state_dict import seed_for_tensor


_PROMPTS = [
    "The capital of France is",
    "Once upon a time, in a small village,",
    "User: How do I bake a sourdough loaf?\nAssistant:",
]


def _replace_linear_with_dequant(model: nn.Module, transform):
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and mod.weight.ndim == 2 and mod.weight.shape[-1] % 64 == 0:
            with torch.no_grad():
                mod.weight.data.copy_(transform(name, mod.weight.data))


def _affine_dequant(name, w):
    q, s, b = affine_quantize_groupwise(w.to(torch.float32), bits=4, group_size=64)
    return affine_dequantize_groupwise(q, s, b, group_size=64).to(w.dtype)


def _qr_dequant(name, w):
    cfg = QuadRotorConfig(variant="full", bits=4, group_size=64)
    seed = seed_for_tensor(name + ".weight", "sha256_name_truncated_32")
    e = encode_tensor(w.to(torch.float32), cfg, seed=seed)
    return decode_tensor(e, cfg, seed=seed).to(w.dtype)


def _generate(model, tokenizer, prompt, max_new: int, device: str) -> str:
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new, do_sample=False)
    return tokenizer.decode(out[0], skip_special_tokens=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model_id)
    samples: dict[str, list[dict]] = {"bf16": [], "affine_4bit": [], "quadrotor_full_4bit": []}
    for label, transform in [("bf16", None), ("affine_4bit", _affine_dequant), ("quadrotor_full_4bit", _qr_dequant)]:
        model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.float32).to(args.device)
        if transform is not None:
            _replace_linear_with_dequant(model, transform)
        for prompt in _PROMPTS:
            text = _generate(model, tok, prompt, args.max_new, args.device)
            samples[label].append({"prompt": prompt, "completion": text[len(prompt):]})
        del model
        if args.device == "mps":
            torch.mps.empty_cache()
    args.out.write_text(json.dumps({"model_id": args.model_id, "samples": samples}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
