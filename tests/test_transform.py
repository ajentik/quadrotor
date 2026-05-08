import torch

from quadrotor.transform import (
    sample_haar_quaternions,
    encode_block,
    decode_block,
)


def test_haar_quaternions_unit_norm():
    qs = sample_haar_quaternions(seed=0, n_blocks=16, n_quats_per_block=2)
    assert qs.shape == (16, 2, 4)
    assert torch.allclose(qs.norm(dim=-1), torch.ones(16, 2), atol=1e-5)


def test_haar_deterministic_from_seed():
    a = sample_haar_quaternions(seed=42, n_blocks=16, n_quats_per_block=2)
    b = sample_haar_quaternions(seed=42, n_blocks=16, n_quats_per_block=2)
    assert torch.equal(a, b)


def test_encode_decode_block_round_trip():
    torch.manual_seed(7)
    n_groups = 3
    group_size = 64
    x = torch.randn(n_groups, group_size)
    quats = sample_haar_quaternions(seed=99, n_blocks=group_size // 4, n_quats_per_block=2)
    encoded = encode_block(x, quats)
    decoded = decode_block(encoded, quats)
    assert torch.allclose(decoded, x, atol=1e-5)


def test_encode_block_shape():
    torch.manual_seed(8)
    x = torch.randn(2, 64)
    quats = sample_haar_quaternions(seed=1, n_blocks=16, n_quats_per_block=2)
    encoded = encode_block(x, quats)
    assert encoded.shape == x.shape


def test_encode_block_norm_preserving_per_block():
    torch.manual_seed(9)
    x = torch.randn(1, 64)
    quats = sample_haar_quaternions(seed=2, n_blocks=16, n_quats_per_block=2)
    encoded = encode_block(x, quats)
    x_blocks = x.reshape(1, 16, 4)
    encoded_blocks = encoded.reshape(1, 16, 4)
    assert torch.allclose(
        x_blocks.norm(dim=-1), encoded_blocks.norm(dim=-1), atol=1e-5,
    )
