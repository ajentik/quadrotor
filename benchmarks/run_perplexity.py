"""WikiText-2 perplexity evaluator.

Loads a HF model, applies one of {none, affine 4-bit, QuadRotor-Full 4-bit}
to all 2-D Linear weights whose last dim is divisible by 64, runs PPL
on wikitext-2-raw-v1 test split.

Apple Silicon MPS or CPU (no CUDA).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from quadrotor.affine import affine_quantize_groupwise, affine_dequantize_groupwise
from quadrotor.quantize import QuadRotorConfig, encode_tensor, decode_tensor
from quadrotor.state_dict import seed_for_tensor


def _replace_linear_with_dequant(model: nn.Module, transform) -> None:
    """For every nn.Linear with a 2-D weight whose last dim % 64 == 0,
    replace its weight in-place with transform(name, weight)."""
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and mod.weight.ndim == 2 and mod.weight.shape[-1] % 64 == 0:
            with torch.no_grad():
                mod.weight.data.copy_(transform(name, mod.weight.data))


def _ppl(model, tokenizer, dataset_text: str, seq_len: int, device: str) -> float:
    enc = tokenizer(dataset_text, return_tensors="pt").input_ids.to(device)
    n_tokens = enc.shape[1]
    nlls = []
    model.eval()
    with torch.no_grad():
        for begin in range(0, n_tokens - seq_len, seq_len):
            input_ids = enc[:, begin : begin + seq_len]
            target = input_ids.clone()
            outputs = model(input_ids, labels=target)
            nlls.append(outputs.loss.float() * seq_len)
    nll = torch.stack(nlls).sum() / (len(nlls) * seq_len)
    return torch.exp(nll).item()


def _affine_dequant_inplace(name: str, w: torch.Tensor) -> torch.Tensor:
    q, s, b = affine_quantize_groupwise(w.to(torch.float32), bits=4, group_size=64)
    return affine_dequantize_groupwise(q, s, b, group_size=64).to(w.dtype)


def _quadrotor_dequant_inplace(name: str, w: torch.Tensor) -> torch.Tensor:
    cfg = QuadRotorConfig(variant="full", bits=4, group_size=64)
    seed = seed_for_tensor(name + ".weight", "sha256_name_truncated_32")
    e = encode_tensor(w.to(torch.float32), cfg, seed=seed)
    return decode_tensor(e, cfg, seed=seed).to(w.dtype)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--device", default="mps")
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    results: dict[str, float] = {}

    for label, transform in [
        ("bf16", None),
        ("affine_4bit", _affine_dequant_inplace),
        ("quadrotor_full_4bit", _quadrotor_dequant_inplace),
    ]:
        model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.float32).to(args.device)
        if transform is not None:
            _replace_linear_with_dequant(model, transform)
        ppl = _ppl(model, tokenizer, text, args.seq_len, args.device)
        results[label] = ppl
        print(f"{label}: {ppl:.4f}")
        del model
        if args.device == "mps":
            torch.mps.empty_cache()

    args.out.write_text(json.dumps({"model_id": args.model_id, "ppl": results}, indent=2))


if __name__ == "__main__":
    main()
