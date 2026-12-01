# `fp64-moe`: FP64 Mixture-of-Experts Language Model & Speculative Decoding Server

A modular foundation for training, analyzing, and serving **FP64 (`float64`) Mixture-of-Experts (MoE)** language models paired with a **lossless speculative decoding server**.

## Why FP64 Compute?

1. **Zero Catastrophic Cancellation in Long Reductions**: Native C++20 kernels implement Neumaier compensated summation (`fp64_neumaier_sum`) and Ogita-Rump-Oishi `Dot2` error-free FMA transformations (`fp64_dot_compensated`) for ~106-bit intermediate dot-product accuracy.
2. **Exact Softmax & Speculative Rejection Sampling**: Compensated FP64 softmax keeps $|\sum_i p_i - 1| \lesssim 10^{-15}$, eliminating probability-sum drift and residual-distribution artifacts in speculative rejection sampling.
3. **High-Dynamic-Range MoE Routing & RoPE**: Router logits, auxiliary load-balancing loss, router z-loss, and long-context RoPE trigonometric frequencies run strictly in `float64` with `rms_norm_eps = 1e-12`.
4. **Finite-Difference Verifiable Training**: Includes an exact analytical backward pass across RMSNorm, Grouped-Query Attention, RoPE, SwiGLU, and Top-K MoE routing + shared experts, verified against central finite differences in FP64 (`rtol=1e-7`), plus a Neumaier-compensated `FP64AdamW` optimizer.

## Architecture

- **`csrc/fp64_kernels.cpp`** (`_libfp64_kernels.so`): C++20 AVX2+FMA (`_mm256_fmadd_pd`) kernels for blocked `gemm` / `gemm_nt`, Neumaier sum, `Dot2`, compensated RMSNorm, compensated Softmax, SwiGLU, and half-split RoPE.
- **`src/fp64_moe/backend.py` & `ops.py`**: `ctypes` native kernel bridge with automatic NumPy `float64` fallback and `FP64PrecisionTracker`.
- **`src/fp64_moe/attention.py` & `kv_cache.py`**: Grouped-Query Attention with FP64 RoPE, causal masking for multi-token verification, and pre-allocated `KVCache` with $O(1)$ rollback (`truncate`).
- **`src/fp64_moe/moe.py`**: Sparse Top-K MoE layer with DeepSeekMoE-style always-active shared experts, optional capacity-factor dropping, Switch load-balancing auxiliary loss, and router z-loss.
- **`src/fp64_moe/model.py` & `train.py`**: `FP64MoETransformer` with checkpoint save/load (`weights_fp64.npz` + `config.json`), `FP64AdamW`, and KL distillation loss (`compute_kl_distillation_loss`).
- **`src/fp64_moe/speculative.py`**: `SpeculativeDecoder` supporting greedy exact verification, stochastic rejection sampling (`temperature`, `top_k`, `top_p`), adaptive speculation depth ($\gamma$), and chunked streaming.
- **`src/fp64_moe/server.py`**: FastAPI + Uvicorn OpenAI-compatible server (`/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/v1/speculative/benchmark`, `/v1/metrics`) with SSE streaming.

## Quick Start

```bash
# Build C++20 AVX2/FMA FP64 kernels
make kernels

# Run full test suite
pytest -v

# Run end-to-end FP64 training + speculative decoding benchmark
python3 scripts/demo_benchmark.py

# Launch the speculative decoding server
fp64-moe serve --host 0.0.0.0 --port 8000 --preset tiny
```

## License

Licensed under the **GNU Affero General Public License v3.0** (`AGPL-3.0`). See [LICENSE](LICENSE) for full details.

