"""Quaternion algebra for 4D blockwise rotations.

Quaternions are represented as a length-4 tensor in (w, x, y, z) order
where the unit quaternion q = w + x·i + y·j + z·k.

The SO(4) sandwich transform `T(v) = q_L · v · q̄_R` is what the
quantizer uses. Its inverse is `T⁻¹(v) = q̄_L · v · q_R` — note the
conjugate moves to the LEFT factor only.
"""
from __future__ import annotations

import torch


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product. Last dim of each input is the quaternion (4,).

    Broadcasting over leading dims is supported.
    """
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    w = aw * bw - ax * bx - ay * by - az * bz
    x = aw * bx + ax * bw + ay * bz - az * by
    y = aw * by - ax * bz + ay * bw + az * bx
    z = aw * bz + ax * by - ay * bx + az * bw
    return torch.stack([w, x, y, z], dim=-1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate: negate vector part."""
    out = q.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def sandwich(
    q_L: torch.Tensor,
    v: torch.Tensor,
    q_R: torch.Tensor,
    _right_conj: bool = True,
) -> torch.Tensor:
    """Apply T(v) = q_L · v · q̄_R for the forward transform.

    For the inverse T⁻¹(v) = q̄_L · v · q_R, callers pass the already-
    conjugated q_L and set ``_right_conj=False`` so q_R is used as-is.
    """
    right = quat_conj(q_R) if _right_conj else q_R
    return quat_mul(quat_mul(q_L.expand_as(v), v), right.expand_as(v))
