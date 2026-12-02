from __future__ import annotations

import math
from typing import Any

import numpy as np

from .config import ModelConfig
from .kv_cache import KVCache
from .ops import FloatArray, Weight, apply_rope, linear_forward, matmul, softmax_forward

from .quantization import quantize, store_weight, unpack_weight


class GroupedQueryAttention:
    """Grouped-Query Attention in the configured precision with RoPE and KV-cache support."""

    def __init__(self, config: ModelConfig, rng: np.random.Generator) -> None:
        self.config = config
        assert config.head_dim is not None
        self.hidden_dim = config.hidden_dim
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.num_kv_groups = config.num_kv_groups
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        def weight(rows: int, columns: int) -> Weight:
            values = rng.normal(0.0, config.init_std, (rows, columns)).astype(config.parameter_dtype)
            return store_weight(values, config.precision)

        self.wq = weight(self.num_heads * self.head_dim, self.hidden_dim)
        self.wk = weight(self.num_kv_heads * self.head_dim, self.hidden_dim)
        self.wv = weight(self.num_kv_heads * self.head_dim, self.hidden_dim)
        self.wo = weight(self.hidden_dim, self.num_heads * self.head_dim)

    def parameters(self) -> dict[str, Weight]:
        return {
            "wq": self.wq,
            "wk": self.wk,
            "wv": self.wv,
            "wo": self.wo,
        }

    def forward(
        self,
        x: FloatArray,
        cos_tab: FloatArray,
        sin_tab: FloatArray,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
        return_state: bool = False,
    ) -> tuple[FloatArray, dict[str, Any] | None]:
        bsz, t_q, _ = x.shape

        q_proj = linear_forward(x, self.wq).reshape(bsz, t_q, self.num_heads, self.head_dim)
        k_proj = linear_forward(x, self.wk).reshape(bsz, t_q, self.num_kv_heads, self.head_dim)
        v_proj = linear_forward(x, self.wv).reshape(bsz, t_q, self.num_kv_heads, self.head_dim)

        cos_slice = cos_tab[start_pos : start_pos + t_q]
        sin_slice = sin_tab[start_pos : start_pos + t_q]

        q_rot = apply_rope(q_proj, cos_slice, sin_slice)
        k_rot = apply_rope(k_proj, cos_slice, sin_slice)

        # Quantize each token/head independently of cache use or chunk size.
        k_rot = quantize(k_rot, self.config.precision)
        v_proj = quantize(v_proj, self.config.precision)
        if kv_cache is not None:
            k_full, v_full = kv_cache.update(layer_idx, k_rot, v_proj)
        elif self.config.precision == "int4":
            # The full-sequence path uses the same per-token/head quantizer.
            k_full = unpack_weight(store_weight(k_rot, "int4"))
            v_full = unpack_weight(store_weight(v_proj, "int4"))
        else:
            # Match cached inference when keys and values are rounded for storage.
            k_full = k_rot.astype(self.config.parameter_dtype, copy=False)
            v_full = v_proj.astype(self.config.parameter_dtype, copy=False)

        t_k = k_full.shape[1]
        if self.num_kv_groups > 1:
            k_exp = np.repeat(k_full, self.num_kv_groups, axis=2)
            v_exp = np.repeat(v_full, self.num_kv_groups, axis=2)
        else:
            k_exp = k_full
            v_exp = v_full

        # Keep batch and head axes aligned so CUDA can submit one strided-batched GEMM.
        # [B, H, T_q, D] and [B, H, T_k, D]
        q_bh = np.transpose(q_rot, (0, 2, 1, 3))
        k_bh = np.transpose(k_exp, (0, 2, 1, 3))
        v_bh = np.transpose(v_exp, (0, 2, 1, 3))

        scores = matmul(q_bh, np.swapaxes(k_bh, -1, -2)) * self.scale

        # Causal mask supporting both prefill (start_pos=0, t_q=t_k) and
        # multi-token speculative verification (t_q = K+1, t_k = start_pos + K + 1).
        q_pos = start_pos + np.arange(t_q)[:, None]
        k_pos = np.arange(t_k)[None, :]
        causal_mask = k_pos > q_pos
        scores = np.where(causal_mask[None, None, :, :], -1e30, scores)

        probs = softmax_forward(scores)
        attn_out = matmul(probs, v_bh)  # [B, H, T_q, D]
        attn_flat = np.ascontiguousarray(
            np.transpose(attn_out, (0, 2, 1, 3)).reshape(bsz, t_q, self.num_heads * self.head_dim),
        )
        out = linear_forward(attn_flat, self.wo)

        if not return_state:
            return out, None

        state = {
            "x": x,
            "cos_slice": cos_slice,
            "sin_slice": sin_slice,
            "q_bh": q_bh,
            "k_bh": k_bh,
            "v_bh": v_bh,
            "probs": probs,
            "attn_flat": attn_flat,
        }
        return out, state

    def backward(
        self,
        d_out: FloatArray,
        state: dict[str, Any],
    ) -> tuple[FloatArray, dict[str, FloatArray]]:
        """Analytical backward pass (for uncached full-sequence training)."""
        x: FloatArray = state["x"]
        bsz, t_q, _ = x.shape
        cos_slice: FloatArray = state["cos_slice"]
        sin_slice: FloatArray = state["sin_slice"]
        q_bh: FloatArray = state["q_bh"]
        k_bh: FloatArray = state["k_bh"]
        v_bh: FloatArray = state["v_bh"]
        probs: FloatArray = state["probs"]
        attn_flat: FloatArray = state["attn_flat"]

        # Output projection: out = attn_flat @ wo.T
        d_out_2d = d_out.reshape(-1, self.hidden_dim)
        attn_2d = attn_flat.reshape(-1, self.num_heads * self.head_dim)
        d_wo = matmul(d_out_2d.T, attn_2d)
        d_attn_flat = matmul(d_out_2d, self.wo).reshape(bsz, t_q, self.num_heads, self.head_dim)
        d_attn_out = np.transpose(d_attn_flat, (0, 2, 1, 3))  # [B, H, T, D]

        # attn_out = probs @ v_bh
        d_probs = matmul(d_attn_out, np.swapaxes(v_bh, -1, -2))
        d_v_bh = matmul(np.swapaxes(probs, -1, -2), d_attn_out)

        # Softmax backward: d_scores = probs * (d_probs - sum(d_probs * probs, axis=-1, keepdims=True))
        dot = np.sum(d_probs * probs, axis=-1, keepdims=True)
        d_scores = probs * (d_probs - dot) * self.scale

        # scores = q_bh @ k_bh.T
        d_q_bh = matmul(d_scores, k_bh)
        d_k_bh = matmul(np.swapaxes(d_scores, -1, -2), q_bh)

        d_q_rot = np.transpose(d_q_bh, (0, 2, 1, 3))
        d_k_exp = np.transpose(d_k_bh, (0, 2, 1, 3))
        d_v_exp = np.transpose(d_v_bh, (0, 2, 1, 3))

        # GQA reduction across KV groups
        if self.num_kv_groups > 1:
            t_k = d_k_exp.shape[1]
            d_k_rot = d_k_exp.reshape(bsz, t_k, self.num_kv_heads, self.num_kv_groups, self.head_dim).sum(axis=3)
            d_v_proj = d_v_exp.reshape(bsz, t_k, self.num_kv_heads, self.num_kv_groups, self.head_dim).sum(axis=3)
        else:
            d_k_rot = d_k_exp
            d_v_proj = d_v_exp

        # Use straight-through gradients for KV rounding. Then apply the RoPE transpose.
        d_q_proj = apply_rope(d_q_rot, cos_slice, -sin_slice)
        d_k_proj = apply_rope(d_k_rot, cos_slice, -sin_slice)

        x_2d = x.reshape(-1, self.hidden_dim)
        d_q_2d = d_q_proj.reshape(-1, self.num_heads * self.head_dim)
        d_k_2d = d_k_proj.reshape(-1, self.num_kv_heads * self.head_dim)
        d_v_2d = d_v_proj.reshape(-1, self.num_kv_heads * self.head_dim)

        d_wq = matmul(d_q_2d.T, x_2d)
        d_wk = matmul(d_k_2d.T, x_2d)
        d_wv = matmul(d_v_2d.T, x_2d)

        d_x_2d = (
            matmul(d_q_2d, self.wq)
            + matmul(d_k_2d, self.wk)
            + matmul(d_v_2d, self.wv)
        )
        d_x = d_x_2d.reshape(bsz, t_q, self.hidden_dim)

        grads = {
            "wq": d_wq,
            "wk": d_wk,
            "wv": d_wv,
            "wo": d_wo,
        }
        return d_x, grads
