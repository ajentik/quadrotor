"""Blockwise SO(4) transform.

A 1-D vector of length d (multiple of 4) reshapes to ⌈d/4⌉ blocks of 4
coordinates. Each block is rotated by a per-block (q_L, q_R) pair via
the sandwich product.
"""
from __future__ import annotations

import numpy as np
import torch

from .quaternion import sandwich, quat_conj


def sample_haar_quaternions(
    seed: int,
    n_blocks: int,
    n_quats_per_block: int = 2,
) -> torch.Tensor:
    """Deterministic Haar-uniform sample on S³ from a 32-bit seed.

    Returns (n_blocks, n_quats_per_block, 4) of unit quaternions.
    Implementation: Gaussian-on-S³ — sample isotropic gaussian, L2-normalize.
    """
    rng = np.random.default_rng(seed)
    samples = rng.standard_normal((n_blocks, n_quats_per_block, 4)).astype(np.float32)
    qs = torch.from_numpy(samples)
    qs = qs / qs.norm(dim=-1, keepdim=True)
    return qs


def encode_block(x: torch.Tensor, quats: torch.Tensor) -> torch.Tensor:
    """Apply T(v) = q_L · v · q̄_R to each 4D block of x.

    x: (..., d) where d % 4 == 0.
    quats: (n_blocks, 2, 4) unit quaternions.
    """
    leading = x.shape[:-1]
    d = x.shape[-1]
    assert d % 4 == 0, f"d={d} must be multiple of 4"
    n_blocks = d // 4
    assert quats.shape == (n_blocks, 2, 4), \
        f"quats shape {quats.shape} != ({n_blocks}, 2, 4)"
    blocks = x.reshape(*leading, n_blocks, 4)
    q_L = quats[:, 0]
    q_R = quats[:, 1]
    rotated = sandwich(q_L, blocks, q_R)
    return rotated.reshape(*leading, d)


def decode_block(rotated: torch.Tensor, quats: torch.Tensor) -> torch.Tensor:
    """Apply T⁻¹(v) = q̄_L · v · q_R to each 4D block."""
    leading = rotated.shape[:-1]
    d = rotated.shape[-1]
    n_blocks = d // 4
    blocks = rotated.reshape(*leading, n_blocks, 4)
    q_L = quats[:, 0]
    q_R = quats[:, 1]
    restored = sandwich(quat_conj(q_L), blocks, q_R, _right_conj=False)
    return restored.reshape(*leading, d)
