# AGENTS.md

Guidance for coding agents working in **Twin Point Double Precision** (`twin-point-double-precision`, Python package `fp64_moe`).

## Overview

Twin Point Double Precision is an AGPL-3.0-licensed foundation for training, analyzing, and serving **FP64 (`float64`) Mixture-of-Experts (MoE)** language models paired with a **lossless speculative decoding server**.

## Repository Layout

- `csrc/fp64_kernels.cpp` — C++20 AVX2/FMA FP64 kernels (`_libfp64_kernels.so`): cache-blocked `fp64_gemm` / `fp64_gemm_nt`, Neumaier compensated summation (`fp64_neumaier_sum`), Ogita–Rump–Oishi `Dot2` error-free FMA dot product (`fp64_dot_compensated`), compensated `fp64_rmsnorm_forward` and `fp64_softmax_forward`, `fp64_swiglu_forward`, and half-split `fp64_rope_apply`.
- `src/fp64_moe/backend.py` — `ctypes` bridge (`_FP64NativeBackend` / `BACKEND`) with automatic NumPy `float64` fallback (toggleable via `FP64_MOE_DISABLE_NATIVE=1` or `BACKEND.set_force_fallback`).
- `src/fp64_moe/ops.py` — High-level FP64 ops (`linear_forward`, `rmsnorm_forward`, `softmax_forward`, `log_softmax_forward`, `cross_entropy_loss`, `swiglu_forward`, `precompute_rope_tables`, `apply_rope`) and `FP64PrecisionTracker`.
- `src/fp64_moe/config.py` — `MoEConfig`, `ModelConfig` (presets: `tiny_target`, `tiny_draft`, `small_target`, `small_draft`), `SpeculativeConfig`, and `ServerConfig`.
- `src/fp64_moe/kv_cache.py` — Pre-allocated `LayerKVCache` / `KVCache` in `float64` with $O(1)$ `truncate` and `rollback` for speculative verification.
- `src/fp64_moe/attention.py` — `GroupedQueryAttention` with FP64 RoPE, causal masking supporting multi-token speculative verification, and analytical backward pass.
- `src/fp64_moe/moe.py` — `SwiGLUFFN` and `FP64MoELayer` (Top-K routing, DeepSeekMoE-style `num_shared_experts`, optional `capacity_factor`, Switch auxiliary load-balancing loss, router z-loss, and analytical backward pass).
- `src/fp64_moe/model.py` — `TransformerBlock` and `FP64MoETransformer` (`forward`, `forward_with_loss`, `save_checkpoint` / `load_checkpoint` using `config.json` + `weights_fp64.npz`).
- `src/fp64_moe/train.py` — `FP64AdamW` (with Neumaier-compensated parameter updates), `train_step`, and `compute_kl_distillation_loss`.
- `src/fp64_moe/speculative.py` — `SpeculativeDecoder` (greedy exact verification, stochastic rejection sampling with `temperature` / `top_k` / `top_p`, adaptive `draft_steps`, chunked streaming) and `autoregressive_generate` baseline.
- `src/fp64_moe/tokenizer.py` — Dependency-free UTF-8 `ByteTokenizer` (`vocab_size >= 260`).
- `src/fp64_moe/server.py` — FastAPI + Uvicorn server (`create_app`) with `/health`, `/v1/models`, `/v1/completions` (JSON + SSE), `/v1/chat/completions` (JSON + SSE), `/v1/speculative/benchmark`, and `/v1/metrics`.
- `src/fp64_moe/cli.py` — CLI entry point (`twin-point-double-precision` / `fp64-moe`: `info`, `init-checkpoint`, `benchmark`, `serve`).
- `scripts/demo_benchmark.py` — End-to-end FP64 training + speculative vs autoregressive benchmark script.
- `tests/` — Pytest suite covering kernels (`test_fp64_kernels.py`), MoE model & gradients (`test_moe_model.py`), speculative decoding (`test_speculative.py`), and HTTP/SSE endpoints (`test_server.py`).

## Build, Test, and Run Commands

```bash
# Build native C++20 AVX2/FMA FP64 shared library
make kernels

# Install editable package without re-downloading deps
python3 -m pip install -e . --no-deps

# Run full test suite
pytest -v

# Run demo training + speculative decoding benchmark
python3 scripts/demo_benchmark.py

# CLI utilities
twin-point-double-precision info
twin-point-double-precision benchmark
twin-point-double-precision serve --host 0.0.0.0 --port 8000 --preset tiny
```

## Engineering Invariants & Conventions

1. **Model Precision**: FP64 is the default. Keep its model parameters, KV caches, activations, gradients, and optimizer states in `np.float64`, C-contiguous where passed to C++ kernels. The opt-in FP32 and FP16 modes use FP32 model math and optimizer state, with parameters and KV caches stored in the selected dtype. FP8, FP4, INT2, and INT1 emulate scaled quantization of weights and KV values in FP32 buffers. Speculative sampling and rejection probabilities remain FP64 in every mode.
2. **C++ Kernel Parity & Warnings**: `Makefile` compiles `csrc/fp64_kernels.cpp` with `-Wall -Wextra -Werror -mavx2 -mfma`. Any kernel changes must compile cleanly with zero warnings, match the NumPy fallback (`FP64_MOE_DISABLE_NATIVE=1`), and handle arbitrary unaligned dimensions (`M`, `N`, `K`, `dim`).
3. **Analytical Gradient Exactness**: Changes to forward/backward paths in `ops.py`, `attention.py`, `moe.py`, or `model.py` must pass `test_analytical_backward_matches_fp64_finite_differences` (central finite differences in FP64 with `rtol=1e-7`, `atol=1e-9`).
4. **Speculative Decoding Correctness**:
   - Greedy speculative decoding (`temperature=0.0`) must remain token-for-token identical to `autoregressive_generate`.
   - `t_cache` and `d_cache` sequence lengths must stay synchronized via `truncate()` on rejection and dual-token catch-up on full-round acceptance.
   - Stochastic rejection sampling must keep probability-sum drift `max_prob_sum_drift < 1e-14`.
5. **Artifact & License Hygiene**:
   - Do not commit compiled `.so` binaries (`src/fp64_moe/_libfp64_kernels.so`), `.npz` checkpoints, or Python caches (`.gitignore` excludes them).
   - Project license is **GNU Affero General Public License v3.0** (`AGPL-3.0`, see `LICENSE`).
6. **Code Comments**: When editing code, add additional code comments to explain changes, intent, and any non-obvious logic so future maintainers and reviewers can follow the modifications. Prefer clear, concise comments over leaving code undocumented.
