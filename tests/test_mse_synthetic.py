import torch

from quadrotor.affine import affine_quantize_groupwise, affine_dequantize_groupwise
from quadrotor.quantize import QuadRotorConfig, encode_tensor, decode_tensor


def _affine_round_trip_mse(x, bits, group_size):
    q, s, b = affine_quantize_groupwise(x, bits=bits, group_size=group_size)
    return (x - affine_dequantize_groupwise(q, s, b, group_size=group_size)).square().mean().item()


def _quadrotor_round_trip_mse(x, cfg, seed):
    e = encode_tensor(x, cfg, seed=seed)
    return (x - decode_tensor(e, cfg, seed=seed)).square().mean().item()


def test_quadrotor_mse_at_most_1_5x_affine_for_d_128_256_512():
    """Smoke: QuadRotor MSE shouldn't be much worse than affine baseline.

    Plain affine is the lower bound — QuadRotor is plain affine PLUS a
    random rotation that should preserve isotropic noise. We allow up
    to 1.5x affine MSE.
    """
    torch.manual_seed(0)
    cfg = QuadRotorConfig(variant="full", bits=4, group_size=64)
    for d in (128, 256, 512):
        x = torch.randn(1000, d)
        affine_mse = _affine_round_trip_mse(x, bits=4, group_size=64)
        qr_mse = _quadrotor_round_trip_mse(x, cfg, seed=0)
        assert qr_mse <= 1.5 * affine_mse, (
            f"d={d}: QuadRotor MSE {qr_mse:.6f} > 1.5x affine {affine_mse:.6f}"
        )
