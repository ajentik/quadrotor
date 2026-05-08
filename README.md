# QuadRotor

Blockwise 4D rotation quantization for LLM weights. Per-group SO(4) rotation
parameterized by two unit quaternions, applied as a decorrelating transform
before scalar quantization. MIT-licensed.

## Status

Smoke iteration in progress. Final results land here once the perplexity
sweep completes — see `docs/plans/2026-05-08-quadrotor-smoke.md` for the
implementation plan.

## License

MIT — see [LICENSE](LICENSE).
