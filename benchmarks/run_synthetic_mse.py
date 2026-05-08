"""Reproduces the paper's stage-1 reconstruction-MSE comparison
(synthetic vectors only). Output is a markdown table.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from quadrotor.affine import affine_quantize_groupwise, affine_dequantize_groupwise
from quadrotor.quantize import QuadRotorConfig, encode_tensor, decode_tensor


def _mse(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).square().mean().item()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/synthetic_mse.md"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rows = ["| d | bits | affine MSE | QuadRotor-Full MSE | ratio |", "|---|---|---|---|---|"]
    for d in (128, 256, 512):
        for bits in (4,):
            cfg = QuadRotorConfig(variant="full", bits=bits, group_size=64)
            x = torch.randn(args.n, d)
            q_aff, s_aff, b_aff = affine_quantize_groupwise(x, bits=bits, group_size=64)
            mse_aff = _mse(x, affine_dequantize_groupwise(q_aff, s_aff, b_aff, group_size=64))
            e = encode_tensor(x, cfg, seed=args.seed)
            mse_qr = _mse(x, decode_tensor(e, cfg, seed=args.seed))
            rows.append(f"| {d} | {bits} | {mse_aff:.6f} | {mse_qr:.6f} | {mse_qr/mse_aff:.3f} |")

    args.out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
