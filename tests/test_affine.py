import torch

from quadrotor.affine import affine_quantize_groupwise, affine_dequantize_groupwise


def test_affine_4bit_round_trip_low_error():
    """Quantize-then-dequantize on smooth data has bounded error."""
    torch.manual_seed(0)
    x = torch.randn(8, 64)
    q, scales, biases = affine_quantize_groupwise(x, bits=4, group_size=64)
    x_rec = affine_dequantize_groupwise(q, scales, biases, group_size=64)
    rel_err = (x - x_rec).square().mean().sqrt() / x.std()
    assert rel_err < 0.15, f"rel_err={rel_err.item():.4f} too high for affine 4-bit"


def test_affine_4bit_quantized_dtype_and_range():
    torch.manual_seed(1)
    x = torch.randn(2, 64)
    q, scales, biases = affine_quantize_groupwise(x, bits=4, group_size=64)
    assert q.dtype == torch.int32
    assert q.min() >= 0
    assert q.max() <= 15


def test_affine_scales_biases_shapes():
    torch.manual_seed(2)
    x = torch.randn(5, 64)
    q, scales, biases = affine_quantize_groupwise(x, bits=4, group_size=64)
    assert scales.shape == (5, 1)
    assert biases.shape == (5, 1)
    assert scales.dtype == torch.float32
    assert biases.dtype == torch.float32
