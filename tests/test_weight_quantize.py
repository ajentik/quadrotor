import json
from pathlib import Path

import torch

from quadrotor.weight_quantize import quantize_safetensors_dir
from quadrotor.quantize import QuadRotorConfig


def _make_tiny_model_dir(tmp_path: Path) -> Path:
    """Synthesize a 1-shard HF-like safetensors directory."""
    from safetensors.torch import save_file
    src = tmp_path / "src_model"
    src.mkdir()
    (src / "config.json").write_text('{"model_type":"fake"}')
    (src / "tokenizer.json").write_text("{}")
    state = {
        "model.embed_tokens.weight": torch.randn(64, 128),  # passthrough (name marker)
        "model.layers.0.self_attn.q_proj.weight": torch.randn(128, 128),
        "model.layers.0.self_attn.k_proj.weight": torch.randn(128, 128),
        "model.norm.weight": torch.randn(128),  # 1-D, passthrough
    }
    save_file(state, str(src / "model.safetensors"))
    return src


def test_quantize_directory_round_trip(tmp_path):
    src = _make_tiny_model_dir(tmp_path)
    out = tmp_path / "out_model"
    cfg = QuadRotorConfig(variant="full", bits=4, group_size=64)
    quantize_safetensors_dir(src, out, cfg)

    assert (out / "config.json").exists()
    assert (out / "tokenizer.json").exists()

    sidecar = json.loads((out / "quadrotor.json").read_text())
    assert sidecar["bits"] == 4
    assert "model.layers.0.self_attn.q_proj.weight" in sidecar["encoded_tensors"]
    assert "model.embed_tokens.weight" in sidecar["passthrough_tensors"]

    from safetensors.torch import load_file
    loaded = load_file(str(out / "model.safetensors"))
    assert "model.layers.0.self_attn.q_proj.weight.quantized" in loaded
    assert "model.embed_tokens.weight" in loaded


def test_quantize_directory_emits_compressed_size(tmp_path):
    src = _make_tiny_model_dir(tmp_path)
    out = tmp_path / "out_model"
    cfg = QuadRotorConfig(variant="full", bits=4, group_size=64)
    quantize_safetensors_dir(src, out, cfg)
    src_size = (src / "model.safetensors").stat().st_size
    out_size = (out / "model.safetensors").stat().st_size
    # Output should not blow up by more than 50% on this synthetic mix.
    assert out_size < src_size * 1.5, f"out {out_size} >> src {src_size}"
