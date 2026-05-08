import torch

from quadrotor.quantize import (
    QuadRotorConfig,
    encode_tensor,
    decode_tensor,
)


def test_round_trip_recovers_input_within_quantization_error():
    torch.manual_seed(0)
    cfg = QuadRotorConfig(variant="full", bits=4, group_size=64)
    x = torch.randn(8, 256)
    encoded = encode_tensor(x, cfg, seed=42)
    x_rec = decode_tensor(encoded, cfg, seed=42)
    assert x_rec.shape == x.shape
    rel_err = (x - x_rec).square().mean().sqrt() / x.std()
    assert rel_err < 0.20


def test_seed_round_trip_determinism():
    cfg = QuadRotorConfig(variant="full", bits=4, group_size=64)
    torch.manual_seed(1)
    x = torch.randn(4, 64)
    a = decode_tensor(encode_tensor(x, cfg, seed=11), cfg, seed=11)
    b = decode_tensor(encode_tensor(x, cfg, seed=11), cfg, seed=11)
    assert torch.equal(a, b)


def test_different_seeds_produce_different_intermediates():
    cfg = QuadRotorConfig(variant="full", bits=4, group_size=64)
    torch.manual_seed(2)
    x = torch.randn(2, 64)
    e1 = encode_tensor(x, cfg, seed=1)
    e2 = encode_tensor(x, cfg, seed=2)
    assert not torch.equal(e1.quantized, e2.quantized)


def test_encoded_tensor_payload_fields():
    cfg = QuadRotorConfig(variant="full", bits=4, group_size=64)
    torch.manual_seed(3)
    x = torch.randn(2, 64)
    e = encode_tensor(x, cfg, seed=0)
    assert e.quantized.dtype == torch.int32
    assert e.scales.dtype == torch.float32
    assert e.biases.dtype == torch.float32
    assert e.rho.dtype == torch.float32
    # Per-group rho: shape (n_rows, n_groups). For x.shape=(2, 64), n_groups=1, so (2, 1).
    assert e.rho.shape == (2, 1)
