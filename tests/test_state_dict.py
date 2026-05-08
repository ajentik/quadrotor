import torch

from quadrotor.quantize import QuadRotorConfig
from quadrotor.state_dict import (
    encode_state_dict, decode_state_dict, seed_for_tensor,
)


def test_seed_for_tensor_deterministic():
    a = seed_for_tensor("model.layers.0.attention.weight", strategy="sha256_name_truncated_32")
    b = seed_for_tensor("model.layers.0.attention.weight", strategy="sha256_name_truncated_32")
    assert a == b
    c = seed_for_tensor("model.layers.0.attention.bias", strategy="sha256_name_truncated_32")
    assert a != c


def test_encode_skips_norms_and_embeddings():
    cfg = QuadRotorConfig(variant="full", bits=4, group_size=64)
    state = {
        "model.embed_tokens.weight": torch.randn(100, 64),
        "model.layers.0.input_layernorm.weight": torch.randn(64),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 128),
    }
    new_state, sidecar = encode_state_dict(state, cfg)
    assert "model.embed_tokens.weight" in new_state
    assert "model.layers.0.input_layernorm.weight" in new_state
    assert "model.layers.0.self_attn.q_proj.weight.quantized" in new_state
    assert "model.layers.0.self_attn.q_proj.weight.scales" in new_state
    assert "model.layers.0.self_attn.q_proj.weight.biases" in new_state
    assert "model.layers.0.self_attn.q_proj.weight.rho" in new_state


def test_round_trip_full_state_dict():
    cfg = QuadRotorConfig(variant="full", bits=4, group_size=64)
    torch.manual_seed(0)
    name = "model.layers.0.self_attn.q_proj.weight"
    state = {name: torch.randn(128, 256)}
    new_state, sidecar = encode_state_dict(state, cfg)
    restored = decode_state_dict(new_state, cfg, sidecar)
    rel_err = (state[name] - restored[name]).square().mean().sqrt() / state[name].std()
    assert rel_err < 0.20


def test_sidecar_minimal_size():
    cfg = QuadRotorConfig(variant="full", bits=4, group_size=64)
    state = {f"layers.{i}.weight": torch.randn(64, 64) for i in range(50)}
    _, sidecar = encode_state_dict(state, cfg)
    assert "seed_strategy" in sidecar
    assert "variant" in sidecar
    assert "bits" in sidecar
    assert "group_size" in sidecar
    assert "seeds" not in sidecar  # No raw seed list
