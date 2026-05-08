"""End-to-end QuadRotor encode/decode for a single 2-D weight tensor.

Pipeline:
  1. Per-group: split norm rho from direction x_bar (= x/||x||_2)
  2. Reshape x_bar into 4D blocks
  3. Sample (q_L, q_R) per block from per-tensor seed
  4. Apply T(v) = q_L * v * conj(q_R)
  5. Group-wise affine quantize the rotated coords
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .affine import affine_quantize_groupwise, affine_dequantize_groupwise
from .transform import sample_haar_quaternions, encode_block, decode_block


@dataclass(frozen=True)
class QuadRotorConfig:
    variant: Literal["full"] = "full"
    bits: int = 4
    group_size: int = 64

    def __post_init__(self):
        assert self.variant == "full", f"unsupported variant {self.variant!r}"
        assert self.group_size % 4 == 0, "group_size must be multiple of 4"


@dataclass
class EncodedTensor:
    quantized: torch.Tensor   # uint8 (one code per byte; bit-packing TBD), shape == input shape
    scales: torch.Tensor      # float32, (*leading, n_groups)
    biases: torch.Tensor      # float32, (*leading, n_groups)
    rho: torch.Tensor         # float32, (*leading, n_groups)


def _split_norms(x: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (direction_flat, rho_per_group) where:
      direction_flat: shape == x.shape, each group divided by its L2 norm
      rho_per_group: shape (*leading, n_groups), the L2 norm per group
    """
    leading = x.shape[:-1]
    n_groups = x.shape[-1] // group_size
    grouped = x.reshape(*leading, n_groups, group_size)
    rho = grouped.norm(dim=-1).clamp(min=1e-12)  # (*leading, n_groups)
    direction = grouped / rho.unsqueeze(-1)
    return direction.reshape(*leading, -1), rho


def _restore_norms(
    direction: torch.Tensor, rho: torch.Tensor, group_size: int,
) -> torch.Tensor:
    leading = direction.shape[:-1]
    n_groups = direction.shape[-1] // group_size
    grouped = direction.reshape(*leading, n_groups, group_size)
    return (grouped * rho.unsqueeze(-1)).reshape(*leading, -1)


def encode_tensor(
    x: torch.Tensor, cfg: QuadRotorConfig, seed: int,
) -> EncodedTensor:
    assert x.shape[-1] % cfg.group_size == 0, \
        f"last dim {x.shape[-1]} not multiple of group_size={cfg.group_size}"
    direction, rho = _split_norms(x.to(torch.float32), cfg.group_size)
    quats = sample_haar_quaternions(
        seed=seed, n_blocks=cfg.group_size // 4, n_quats_per_block=2,
    ).to(direction.device)
    # The block transform applies the same per-block (q_L, q_R) to every group.
    # Reshape direction so each group is rotated by the same 16-block pattern.
    leading = direction.shape[:-1]
    n_groups = direction.shape[-1] // cfg.group_size
    grouped_direction = direction.reshape(*leading, n_groups, cfg.group_size)
    rotated_grouped = encode_block(grouped_direction, quats)
    rotated = rotated_grouped.reshape(*leading, -1)
    q, scales, biases = affine_quantize_groupwise(
        rotated, bits=cfg.bits, group_size=cfg.group_size,
    )
    return EncodedTensor(quantized=q, scales=scales, biases=biases, rho=rho.to(torch.float32))


def decode_tensor(e: EncodedTensor, cfg: QuadRotorConfig, seed: int) -> torch.Tensor:
    rotated = affine_dequantize_groupwise(
        e.quantized, e.scales, e.biases, group_size=cfg.group_size,
    )
    quats = sample_haar_quaternions(
        seed=seed, n_blocks=cfg.group_size // 4, n_quats_per_block=2,
    ).to(rotated.device)
    leading = rotated.shape[:-1]
    n_groups = rotated.shape[-1] // cfg.group_size
    grouped_rotated = rotated.reshape(*leading, n_groups, cfg.group_size)
    direction_grouped = decode_block(grouped_rotated, quats)
    direction = direction_grouped.reshape(*leading, -1)
    return _restore_norms(direction, e.rho, cfg.group_size)
