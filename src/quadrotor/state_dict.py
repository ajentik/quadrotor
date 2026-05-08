"""State-dict-level QuadRotor: walks a HF model's state_dict, encodes
2-D linear weights, and emits a flat dict of tensor sub-keys plus a
small sidecar JSON-able dict.

Tensor named ``T`` produces sub-keys ``T.quantized``, ``T.scales``,
``T.biases``, ``T.rho``. 1-D tensors and embedding tables are passed
through unchanged.
"""
from __future__ import annotations

import hashlib
from typing import Any

import torch

from .quantize import QuadRotorConfig, encode_tensor, decode_tensor, EncodedTensor


_PASS_THROUGH_NAME_MARKERS = (
    "embed_tokens",
    "embed_positions",
    "lm_head",
    "layernorm",
    "layer_norm",
    "norm.weight",
    "norm.bias",
)


def seed_for_tensor(name: str, strategy: str) -> int:
    if strategy != "sha256_name_truncated_32":
        raise NotImplementedError(strategy)
    h = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big")


def _should_skip(name: str, t: torch.Tensor) -> bool:
    if t.ndim != 2:
        return True
    if any(m in name for m in _PASS_THROUGH_NAME_MARKERS):
        return True
    if t.shape[-1] % 64 != 0:
        return True
    return False


def encode_state_dict(
    state: dict[str, torch.Tensor], cfg: QuadRotorConfig,
    seed_strategy: str = "sha256_name_truncated_32",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    new_state: dict[str, torch.Tensor] = {}
    encoded_names: list[str] = []
    passthrough_names: list[str] = []
    for name, t in state.items():
        if _should_skip(name, t):
            new_state[name] = t
            passthrough_names.append(name)
            continue
        seed = seed_for_tensor(name, seed_strategy)
        e = encode_tensor(t, cfg, seed=seed)
        new_state[f"{name}.quantized"] = e.quantized
        new_state[f"{name}.scales"] = e.scales
        new_state[f"{name}.biases"] = e.biases
        new_state[f"{name}.rho"] = e.rho
        encoded_names.append(name)
    sidecar = {
        "seed_strategy": seed_strategy,
        "variant": cfg.variant,
        "bits": cfg.bits,
        "group_size": cfg.group_size,
        "encoded_tensors": encoded_names,
        "passthrough_tensors": passthrough_names,
    }
    return new_state, sidecar


def decode_state_dict(
    new_state: dict[str, torch.Tensor], cfg: QuadRotorConfig,
    sidecar: dict[str, Any],
) -> dict[str, torch.Tensor]:
    restored: dict[str, torch.Tensor] = {}
    for name in sidecar["passthrough_tensors"]:
        restored[name] = new_state[name]
    for name in sidecar["encoded_tensors"]:
        e = EncodedTensor(
            quantized=new_state[f"{name}.quantized"],
            scales=new_state[f"{name}.scales"],
            biases=new_state[f"{name}.biases"],
            rho=new_state[f"{name}.rho"],
        )
        seed = seed_for_tensor(name, sidecar["seed_strategy"])
        restored[name] = decode_tensor(e, cfg, seed=seed)
    return restored
