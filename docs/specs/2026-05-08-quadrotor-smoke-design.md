# QuadRotor Smoke — Design

**Date:** 2026-05-08
**Author:** Volodymyr Ajentik (vie@ajentik.ai)
**Status:** Design

## 1. Goal

Ship a clean-room, MIT-licensed reimplementation of the SO(4) blockwise
quaternion rotation quantizer described in *"Hardware-Aligned SO(4)
Isoclinic Rotations for LLM KV Cache Compression"* (Zhongping Ji, 2026,
arXiv:submit/7421151), applied to **weight quantization** of two small
LLMs, plus a smoke-grade evaluation report comparing it against a
plain affine 4-bit baseline.

The deliverable is named **QuadRotor** (no reference to the paper's
chosen name in our public package, repo, or model artifacts; this
internal design doc cites the paper for our own clarity only).

## 2. Non-goals

- Fast and 2D variants from the paper. Future iterations only.
- KV-cache integration (the paper's actual primary use case). Future
  spec — this one is weight-quant only.
- Bit widths other than 4. Future iterations only.
- MLX or Metal kernels. Pure PyTorch on MPS / CPU only.
- Calibration-based quaternion learning. We use Haar-random quaternions
  from a per-layer seed; storage overhead is one int32 per layer.
- Multi-task evaluation suites (MMLU, HellaSwag, etc.). One perplexity
  number on WikiText-2 plus a 3-prompt generation smell test is enough
  for "smoke."
- More than two models. Future iterations only.

## 3. Current state (2026-05-08)

We already ship `pipelines/mlx_direct_quantize.py` in the `majek` repo
which performs group-wise affine N-bit quantization with no rotation.
QuadRotor is the same pipeline shape with one additional pre-processing
step (rotate the group's coordinates) and one corresponding post-processing
step on load (rotate back). The new repo lives at `github.com/ajentik/
quadrotor`, MIT-licensed, **independent** of `majek` (no shared imports).

## 4. Algorithm (clean-room from paper §5)

### 4.1 Per-group quantize

For each contiguous group of 64 weight elements `x ∈ ℝ⁶⁴`:

1. **Norm-direction split** (paper §3, eq 3): `ρ = ‖x‖₂`,
   `x̄ = x / ρ`. Store `ρ` separately as BF16.
2. **Block partition** (paper §5.1): pad `x̄` to length `4g` where
   `g = ⌈64 / 4⌉ = 16`. Reinterpret as 16 quaternion-shaped blocks
   `v⁽¹⁾, …, v⁽¹⁶⁾ ∈ ℝ⁴`.
3. **Per-layer Haar quaternion sample** (paper §5.5, randomized variant):
   given a per-layer seed `s ∈ ℤ₃₂`, deterministically sample
   `(qL⁽¹⁾, qR⁽¹⁾), …, (qL⁽¹⁶⁾, qR⁽¹⁶⁾)` of unit quaternions on `S³` by
   drawing from a `seed=s` `numpy.random.default_rng().standard_normal`
   call shaped `(16, 2, 4)` and L2-normalizing along the last axis. The
   same seed regenerates the same quaternions on load.
4. **Sandwich rotation, "Full" variant** (paper §5.2, eq 22):
   `ṽ⁽ⁱ⁾ = qL⁽ⁱ⁾ · v⁽ⁱ⁾ · q̄R⁽ⁱ⁾` for each block `i`, using the standard
   quaternion multiplication and conjugate from §4 of the paper.
5. **Affine 4-bit quantize** the rotated coordinates of all blocks
   together (group of 64), reusing the same `(scales, biases)` scheme as
   `mx.quantize(mode="affine", bits=4, group_size=64)`.

### 4.2 Per-group dequantize (load-time)

1. Reconstruct rotated values from `(quantized, scales, biases)`.
2. Resample the 16 `(qL, qR)` pairs from the layer's stored seed.
3. **Inverse sandwich** (paper §4, eq 12): `v_rec⁽ⁱ⁾ = q̄L⁽ⁱ⁾ · ṽ⁽ⁱ⁾ · qR⁽ⁱ⁾`.
4. Concatenate, drop padding, restore norm: `x_rec = ρ · v_rec[:64]`.

### 4.3 Storage overhead vs. plain affine

| Per group of 64 | Plain affine 4-bit | QuadRotor-Full 4-bit |
|---|---|---|
| Quantized values | 64 × 4 bits = 32 B | 64 × 4 bits = 32 B |
| Scale (BF16) | 2 B | 2 B |
| Bias (BF16) | 2 B | 2 B |
| `ρ` (BF16) | — | 2 B |
| Per-layer seed share | — | 4 B / N_groups |

For a layer with N = 1024 groups, the seed share is `4/1024 = ~0.004 B
per group`. The dominant overhead is the per-group `ρ`: **+5.5 %**
storage at 4 bits (38 B vs 36 B per group).

## 5. Architecture

```
src/quadrotor/
  __init__.py              # public exports
  quaternion.py            # quat_mul, quat_conj, sandwich apply
  transform.py             # encode_block, decode_block; pure tensor ops
  quantize.py              # affine 4-bit on rotated tensors (mirrors mlx_direct_quantize)
  weight_quantize.py       # CLI: HF model dir in → HF model dir out
tests/
  test_quaternion.py       # quat algebra invariants
  test_transform.py        # T(T_inv(v)) ≈ v; orthogonality
  test_mse_synthetic.py    # reproduce paper Table 1 stage-1 MSE on synthetic vectors
  test_weight_quantize.py  # round-trip a tiny synthetic Linear layer
benchmarks/
  run_perplexity.py        # WikiText-2 perplexity sweep: BF16 / affine-4bit / quadrotor-4bit
  run_generation.py        # 3 fixed prompts × 3 quants → README table
docs/
  specs/2026-05-08-quadrotor-smoke-design.md   # this doc
  plans/                                       # implementation plan goes here
README.md                  # algorithm summary, smoke numbers, MIT license
LICENSE                    # MIT
pyproject.toml             # deps: torch>=2.4, numpy, transformers, datasets, evaluate, safetensors
.gitignore
```

**Module dependencies:** the only inter-module link is `transform.py`
imports `quaternion.py`. `quantize.py` imports `transform.py`.
`weight_quantize.py` imports `quantize.py` plus `transformers` /
`safetensors` for HF I/O. Every module fits in one file under 200 LOC.

## 6. Public Python API

```python
from quadrotor import (
    encode_tensor, decode_tensor,
    encode_state_dict, decode_state_dict,
    QuadRotorConfig,
)

cfg = QuadRotorConfig(variant="full", bits=4, group_size=64)

# Tensor-level — caller provides the per-tensor seed (deterministic,
# the same seed must be passed to decode_tensor for round-trip).
encoded = encode_tensor(weight_tensor, cfg, seed=42)
# encoded is a dataclass: .quantized, .scales, .biases, .rho
restored = decode_tensor(encoded, cfg, seed=42)

# State-dict-level — derives per-tensor seeds from a stable hash of the
# tensor name (e.g. SHA-256 truncated to 32 bits) so the sidecar
# contains only the hash strategy, not 1000+ raw seeds.
new_state, sidecar = encode_state_dict(
    model.state_dict(), cfg,
    seed_strategy="sha256_name_truncated_32",
)
restored_state = decode_state_dict(new_state, cfg, sidecar)
```

The sidecar is a small JSON dict with `{"seed_strategy": "...",
"variant": "full", "bits": 4, "group_size": 64}` plus per-tensor
overrides only when needed.

## 7. CLI

```
quadrotor-quantize \
    --model-id TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --out-dir ./out/tinyllama-quadrotor-full-4bit \
    --variant full --bits 4 --group-size 64
```

Behavior: `huggingface_hub.snapshot_download` the upstream model, walk
`model.safetensors` (or sharded `model-*-of-*.safetensors` via the
weight_map index), apply `encode_state_dict` to every 2-D tensor whose
name doesn't match an exclude pattern (norms, embeddings — same logic
as `mlx_direct_quantize`'s `should_quantize`), shard by 5 GB, copy aux
files (`config.json`, `tokenizer*.*`, `chat_template.jinja`).

## 8. Models

Exact upstream HF IDs:

| Model | Params | BF16 size | Output dir name |
|---|---|---|---|
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | 1.1 B | ~2.2 GB | `tinyllama-1.1b-chat-quadrotor-full-4bit` |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 1.7 B | ~3.4 GB | `smollm2-1.7b-instruct-quadrotor-full-4bit` |

Output HF repos under the canonical `majentik` org:

- `majentik/TinyLlama-1.1B-Chat-v1.0-QuadRotor-Full-4bit`
- `majentik/SmolLM2-1.7B-Instruct-QuadRotor-Full-4bit`

## 9. Evaluation

Three measurements, all run on Apple Silicon MPS:

### 9.1 Synthetic stage-1 MSE (paper Table 1 reproduction)

Sample `n=10000` vectors of dim `d ∈ {128, 256, 512}` from a unit-norm
isotropic distribution. Quantize round-trip with affine-4bit baseline
and QuadRotor-Full-4bit. Report mean squared reconstruction error per
dim. Pass criterion: QuadRotor MSE within 5 % of the paper's reported
numbers, or strictly lower than affine baseline at every `d`.

### 9.2 Real-model perplexity on WikiText-2

For each of the 2 models:

1. **BF16 baseline** — perplexity from the unmodified upstream model.
2. **Affine 4-bit** — quantize via group-wise affine logic
   (reimplemented from scratch inside `quadrotor/quantize.py`; the
   `mlx_direct_quantize` source we authored in `majek` is technically
   our own code and re-licensable to MIT, but reimplementing the ~30-line
   affine path keeps `quadrotor` strictly self-contained, with no cross-
   repo dependency). Perplexity.
3. **QuadRotor-Full 4-bit** — perplexity.

Use `wikitext-2-raw-v1` test split, seq length 2048, sliding-window
evaluation (standard PPL protocol). Report all three numbers in a 2 × 3
table in the README.

### 9.3 Generation smell test

3 fixed prompts (one factual, one creative, one chat-style), 64 tokens
each, greedy decoding. Dump verbatim outputs to README. Reader can
eyeball whether QuadRotor-4bit produces obvious garbage.

## 10. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Random Haar quaternions don't decorrelate weights enough to beat plain affine | Report it honestly; that's a publishable null result and informs whether calibration is needed. We do **not** suppress the report if results are bad. |
| MPS PyTorch operator gaps for quaternion multiplication | Quaternion multiplication is element-wise add/sub/mul; supported on MPS. If a gap surfaces, fall back to CPU for the rotation step (it's tiny vs. the main quantization work). |
| WikiText-2 perplexity protocol differences across `evaluate` / `transformers` versions producing non-comparable numbers | Pin `transformers`, `datasets`, `evaluate`, `torch` to specific versions in `pyproject.toml` (the plan picks them); reproduce baseline against published BF16 perplexity for both models within 1 % before trusting the QuadRotor delta. |
| HF upload large enough to bottleneck on bandwidth | Both models are <4 GB after quantization; expected upload < 5 min each on a typical home connection. |
| Storage of `ρ` per group breaks the safetensors layout expected by `transformers.AutoModelForCausalLM.from_pretrained` | Don't store `ρ` as a top-level safetensors entry. Pack it into the same per-tensor `.scales` arrangement (concat along the group axis), or use a sidecar `.quadrotor.json` with per-tensor metadata that our own loader consumes. Decision in plan; leaning toward the sidecar option for clarity. |

## 11. Out-of-scope follow-ups

- QuadRotor-Fast and QuadRotor-2D variants
- KV-cache compression (the paper's actual primary use case) for online
  inference, not weight quantization
- 2-bit, 3-bit, 8-bit widths
- MLX/Metal kernels for speed
- Calibration-based quaternion learning (drop random Haar in favor of
  data-derived rotations)
- Multi-task eval suite (MMLU, HellaSwag, ARC)
- Larger models (3 B – 10 B); RotorQuant-equivalent matrix
- Loading helper that monkeypatches `transformers` so users can
  `AutoModelForCausalLM.from_pretrained("majentik/...")` without our
  custom loader

## 12. Success criteria

- New public repo `github.com/ajentik/quadrotor` exists, MIT-licensed,
  with the directory layout in §5
- Unit tests pass: `quaternion`, `transform`, `mse_synthetic`,
  `weight_quantize`
- The synthetic stage-1 MSE measurement reproduces the paper's relative
  ordering (QuadRotor-Full ≤ affine-baseline MSE) for `d ∈ {128, 256,
  512}` at 4 bits
- 2 HF model repos live under `majentik/*`, each with a README that
  includes:
  - Algorithm description (paraphrased, no quoting paper)
  - Storage overhead vs. baseline
  - Perplexity numbers (BF16 / affine-4bit / QuadRotor-4bit)
  - 3 generation samples per quant
  - Link back to `github.com/ajentik/quadrotor`
- New repo's README has a results table aggregating both models
- All shipped artifacts are loadable round-trip — we can quantize, save,
  reload, and reproduce the same perplexity number to 3 decimal places
