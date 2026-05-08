"""End-to-end HF-model-directory quantization."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .quantize import QuadRotorConfig
from .state_dict import encode_state_dict


_AUX_PATTERNS = (
    "config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "chat_template.jinja",
    "generation_config.json", "preprocessor_config.json",
    "vocab.json", "merges.txt", "tokenizer.model",
)


def _gather_input_shards(src: Path) -> list[Path]:
    idx_path = src / "model.safetensors.index.json"
    if idx_path.exists():
        wm = json.loads(idx_path.read_text())["weight_map"]
        return [src / f for f in sorted(set(wm.values()))]
    single = src / "model.safetensors"
    if single.exists():
        return [single]
    raise FileNotFoundError(f"No safetensors found in {src}")


def quantize_safetensors_dir(
    src: Path, out: Path, cfg: QuadRotorConfig,
) -> dict:
    src = Path(src); out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    full_state: dict[str, torch.Tensor] = {}
    for shard in _gather_input_shards(src):
        full_state.update(load_file(str(shard)))
    new_state, sidecar = encode_state_dict(full_state, cfg)
    save_file(new_state, str(out / "model.safetensors"))
    (out / "quadrotor.json").write_text(json.dumps(sidecar, indent=2))
    for fname in _AUX_PATTERNS:
        p = src / fname
        if p.exists():
            shutil.copy2(p, out / fname)
    return sidecar


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, type=Path,
                   help="Local HF model directory")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--variant", default="full", choices=["full"])
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--group-size", type=int, default=64)
    a = p.parse_args()
    cfg = QuadRotorConfig(variant=a.variant, bits=a.bits, group_size=a.group_size)
    sidecar = quantize_safetensors_dir(a.src, a.out, cfg)
    print(f"wrote {a.out} ({len(sidecar['encoded_tensors'])} encoded, "
          f"{len(sidecar['passthrough_tensors'])} passthrough)")


if __name__ == "__main__":
    main()
