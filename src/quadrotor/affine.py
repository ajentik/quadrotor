"""Group-wise asymmetric (affine) integer quantization.

Reimplemented from the math (no copy from majek's mlx_direct_quantize) to
keep the quadrotor package self-contained.
"""
from __future__ import annotations

import torch


def affine_quantize_groupwise(
    x: torch.Tensor,
    bits: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-group affine quantize. Last dim of x must be a multiple of group_size.

    Returns (q, scales, biases):
      q: uint8 of same shape as x; codes in [0, 2^bits - 1].
         Stored unpacked (1 code per byte) — bit-packing to nibbles is
         a future optimization; uint8 already gives a 4x reduction over
         the int32 we'd default to from torch.round.
      scales: float32, (..., n_groups, 1) per-group scale
      biases: float32, (..., n_groups, 1) per-group bias (== group min)
    """
    assert 1 <= bits <= 8, f"bits={bits} out of range"
    assert x.shape[-1] % group_size == 0, \
        f"last dim {x.shape[-1]} not multiple of group_size={group_size}"
    levels = (1 << bits) - 1
    leading = x.shape[:-1]
    n_groups = x.shape[-1] // group_size
    grouped = x.reshape(*leading, n_groups, group_size)
    g_min = grouped.amin(dim=-1, keepdim=True)
    g_max = grouped.amax(dim=-1, keepdim=True)
    scales = (g_max - g_min).clamp(min=1e-8) / levels
    biases = g_min
    q = torch.round((grouped - biases) / scales).clamp(0, levels).to(torch.uint8)
    return (
        q.reshape(*leading, -1),
        scales.squeeze(-1).to(torch.float32),
        biases.squeeze(-1).to(torch.float32),
    )


def affine_dequantize_groupwise(
    q: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Inverse of affine_quantize_groupwise."""
    leading = q.shape[:-1]
    n_groups = q.shape[-1] // group_size
    grouped = q.reshape(*leading, n_groups, group_size).to(torch.float32)
    x = grouped * scales.unsqueeze(-1) + biases.unsqueeze(-1)
    return x.reshape(*leading, -1)
