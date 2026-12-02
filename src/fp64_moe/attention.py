from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import ops
from .config import ModelConfig
from .kv_cache import KVCache
from .ops import FloatArray, Weight, apply_rope, linear_forward, matmul, softmax_forward

from .quantization import PackedInt4, quantize, store_weight, unpack_weight


_TRAINING_ATTENTION_TILE_BYTES = 32 * 1024**2


def training_attention_query_rows(config: ModelConfig, batch: int, length: int) -> int:
    """Limit the size of each training score or probability tensor."""
    # INT4 gradient products scale along the contracted query axis. Changing its
    # extent would change the quantization, so keep the full query axis there.
    if config.precision == "int4" or batch == 0 or length == 0:
        return length
    row_bytes = batch * config.num_heads * length * config.compute_dtype.itemsize
    return max(1, min(length, _TRAINING_ATTENTION_TILE_BYTES // row_bytes))


class GroupedQueryAttention:
    """Grouped-Query Attention in the configured precision with RoPE and KV-cache support."""

    def __init__(
        self,
        config: ModelConfig,
        rng: np.random.Generator,
        *,
        _init_weights: bool = True,
    ) -> None:
        self.config = config
        assert config.head_dim is not None
        self.hidden_dim = config.hidden_dim
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.num_kv_groups = config.num_kv_groups
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        def weight(rows: int, columns: int) -> Weight:
            if not _init_weights:
                if config.precision == "int4":
                    return PackedInt4((rows, columns))
                return np.empty((rows, columns), dtype=config.parameter_dtype)
            values = rng.normal(0.0, config.init_std, (rows, columns)).astype(config.parameter_dtype)
            return store_weight(values, config.precision)

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        if config.precision == "int4":
            self._w_qkv: FloatArray | None = None
            self.wq = weight(q_dim, self.hidden_dim)
            self.wk = weight(kv_dim, self.hidden_dim)
            self.wv = weight(kv_dim, self.hidden_dim)
        else:
            # Back wq, wk, wv as C-contiguous axis-0 slice views of a single contiguous
            # _w_qkv array so forward() computes Q, K, V in one GEMM while
            # named_parameters() still exposes live writeable views.
            self._w_qkv = np.empty(
                (q_dim + 2 * kv_dim, self.hidden_dim), dtype=config.parameter_dtype
            )
            self.wq = self._w_qkv[:q_dim]
            self.wk = self._w_qkv[q_dim : q_dim + kv_dim]
            self.wv = self._w_qkv[q_dim + kv_dim :]
            if _init_weights:
                # Preserve exact RNG sampling order: wq, wk, then wv.
                self.wq[...] = store_weight(
                    rng.normal(0.0, config.init_std, (q_dim, self.hidden_dim)).astype(
                        config.parameter_dtype
                    ),
                    config.precision,
                )
                self.wk[...] = store_weight(
                    rng.normal(0.0, config.init_std, (kv_dim, self.hidden_dim)).astype(
                        config.parameter_dtype
                    ),
                    config.precision,
                )
                self.wv[...] = store_weight(
                    rng.normal(0.0, config.init_std, (kv_dim, self.hidden_dim)).astype(
                        config.parameter_dtype
                    ),
                    config.precision,
                )
        self.wo = weight(self.hidden_dim, q_dim)

    def parameters(self) -> dict[str, Weight]:
        return {
            "wq": self.wq,
            "wk": self.wk,
            "wv": self.wv,
            "wo": self.wo,
        }

    def _probabilities(
        self,
        q: FloatArray,
        k: FloatArray,
        start_pos: int,
        k_start_pos: int = 0,
    ) -> FloatArray:
        scores = matmul(q, np.swapaxes(k, -1, -2))
        scores *= scores.dtype.type(self.scale)
        # During single-token decoding past all keys, every key is causally
        # visible so we can skip allocating the causal mask.
        if not (q.shape[-2] == 1 and start_pos >= k_start_pos + k.shape[-2] - 1):
            # Absolute query/key positions handle both cached multi-token verification
            # and uncached forward passes starting at start_pos > 0.
            # Row 0 always has k_pos=k_start_pos <= q_pos=start_pos, so softmax sees >= 1 finite logit.
            q_pos = start_pos + np.arange(q.shape[-2])[:, None]
            k_pos = k_start_pos + np.arange(k.shape[-2])[None, :]
            mask = k_pos > q_pos
            if np.any(mask):
                np.copyto(scores, scores.dtype.type(-np.inf), where=mask)
        return softmax_forward(scores)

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
        if return_state and kv_cache is not None:
            raise ValueError("return_state is not supported when kv_cache is provided")
        if kv_cache is not None and kv_cache.layers[layer_idx].seq_len != start_pos:
            raise ValueError(
                f"KV cache layer {layer_idx} seq_len ({kv_cache.layers[layer_idx].seq_len}) "
                f"!= start_pos ({start_pos})"
            )

        bsz, t_q, _ = x.shape

        if self._w_qkv is not None:
            q_dim = self.num_heads * self.head_dim
            kv_dim = self.num_kv_heads * self.head_dim
            qkv = linear_forward(x, self._w_qkv)
            q_proj = qkv[..., :q_dim].reshape(bsz, t_q, self.num_heads, self.head_dim)
            k_proj = qkv[..., q_dim : q_dim + kv_dim].reshape(
                bsz, t_q, self.num_kv_heads, self.head_dim
            )
            v_proj = qkv[..., q_dim + kv_dim :].reshape(
                bsz, t_q, self.num_kv_heads, self.head_dim
            )
        else:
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
            # LayerKVCache stores [B, H_kv, max_seq_len, D] and returns [B, H_kv, T_k, D].
            k_bh_kv, v_bh_kv = kv_cache.update(layer_idx, k_rot, v_proj)
            k_start_pos = 0
        else:
            if self.config.precision == "int4":
                # The full-sequence path uses the same per-token/head quantizer.
                k_full = unpack_weight(store_weight(k_rot, "int4"))
                v_full = unpack_weight(store_weight(v_proj, "int4"))
            else:
                # Match cached inference when keys and values are rounded for storage.
                k_full = k_rot.astype(self.config.parameter_dtype, copy=False)
                v_full = v_proj.astype(self.config.parameter_dtype, copy=False)
            k_bh_kv = np.transpose(k_full, (0, 2, 1, 3))
            v_bh_kv = np.transpose(v_full, (0, 2, 1, 3))
            k_start_pos = start_pos

        # Cast storage-dtype K/V (e.g. FP16) to compute_dtype once before tiled attention.
        compute_dtype = self.config.compute_dtype
        if k_bh_kv.dtype != compute_dtype:
            k_bh_kv = k_bh_kv.astype(compute_dtype, copy=False)
        if v_bh_kv.dtype != compute_dtype:
            v_bh_kv = v_bh_kv.astype(compute_dtype, copy=False)

        use_gqa_broadcast = (
            self.num_kv_groups > 1
            and ops.BACKEND._matrix_accelerator(compute_dtype) is None
        )
        if use_gqa_broadcast:
            # Broadcast [B, H_kv, G, T_q, D] against [B, H_kv, 1, T_k, D] on CPU to skip np.repeat copies.
            q_bh = np.transpose(
                q_rot.reshape(bsz, t_q, self.num_kv_heads, self.num_kv_groups, self.head_dim),
                (0, 2, 3, 1, 4),
            )
            k_bh = k_bh_kv[:, :, None, :, :]
            v_bh = v_bh_kv[:, :, None, :, :]
        else:
            # Keep batch and head axes aligned so CUDA/TPU can submit one strided-batched GEMM.
            q_bh = np.transpose(q_rot, (0, 2, 1, 3))
            if self.num_kv_groups > 1:
                k_bh = np.repeat(k_bh_kv, self.num_kv_groups, axis=1)
                v_bh = np.repeat(v_bh_kv, self.num_kv_groups, axis=1)
            else:
                k_bh = k_bh_kv
                v_bh = v_bh_kv

        # Tile uncached forward passes and multi-token cached prefills to cap score memory.
        rows = (
            training_attention_query_rows(self.config, bsz, k_bh.shape[-2])
            if (kv_cache is None or t_q > 1)
            else t_q
        )
        probs = None
        if rows < t_q:
            # Retain the projections and recompute each probability tile in backward.
            attn_out = np.empty(q_bh.shape, dtype=compute_dtype)
            for first in range(0, t_q, rows):
                block = slice(first, first + rows)
                # Queries in this tile cannot causally attend beyond start_pos + first + rows - 1.
                end = min(k_bh.shape[-2], (start_pos - k_start_pos) + first + rows)
                tile_probs = self._probabilities(
                    q_bh[..., block, :],
                    k_bh[..., :end, :],
                    start_pos + first,
                    k_start_pos=k_start_pos,
                )
                attn_out[..., block, :] = matmul(tile_probs, v_bh[..., :end, :])
        else:
            probs = self._probabilities(q_bh, k_bh, start_pos, k_start_pos=k_start_pos)
            attn_out = matmul(probs, v_bh)

        if use_gqa_broadcast:
            attn_flat = np.ascontiguousarray(
                np.transpose(attn_out, (0, 3, 1, 2, 4)).reshape(
                    bsz, t_q, self.num_heads * self.head_dim
                )
            )
        else:
            attn_flat = np.ascontiguousarray(
                np.transpose(attn_out, (0, 2, 1, 3)).reshape(
                    bsz, t_q, self.num_heads * self.head_dim
                )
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
            "query_rows": rows,
            "start_pos": start_pos,
            "k_start_pos": k_start_pos,
            "attn_flat": attn_flat,
        }
        return out, state

    def _attention_gradients(
        self, d_out: FloatArray, q: FloatArray, k: FloatArray, v: FloatArray, probs: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        d_probs = matmul(d_out, np.swapaxes(v, -1, -2))
        d_v = matmul(np.swapaxes(probs, -1, -2), d_out)
        # The softmax derivative reduces over the full key axis, even within a query tile.
        dot = np.sum(d_probs * probs, axis=-1, keepdims=True)
        # Compute d_scores in-place inside d_probs to avoid allocating extra score-sized buffers.
        d_scores = d_probs
        d_scores -= dot
        d_scores *= probs
        d_scores *= d_scores.dtype.type(self.scale)
        return matmul(d_scores, k), matmul(np.swapaxes(d_scores, -1, -2), q), d_v

    def _sum_kv_groups(self, grad: FloatArray, bsz: int, length: int) -> FloatArray:
        if self.num_kv_groups == 1:
            return grad
        if grad.ndim == 4:
            grad = np.ascontiguousarray(grad).reshape(
                bsz, self.num_kv_heads, self.num_kv_groups, length, self.head_dim
            )
        return grad.sum(axis=2)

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
        probs: FloatArray | None = state["probs"]
        attn_flat: FloatArray = state["attn_flat"]

        # Output projection: out = attn_flat @ wo.T
        d_out_2d = d_out.reshape(-1, self.hidden_dim)
        attn_2d = attn_flat.reshape(-1, self.num_heads * self.head_dim)
        d_wo = matmul(d_out_2d.T, attn_2d)
        d_attn_flat = matmul(d_out_2d, self.wo)

        use_gqa_broadcast = q_bh.ndim == 5
        if use_gqa_broadcast:
            d_attn_out = np.transpose(
                d_attn_flat.reshape(bsz, t_q, self.num_kv_heads, self.num_kv_groups, self.head_dim),
                (0, 2, 3, 1, 4),
            )
        else:
            d_attn_out = np.transpose(
                d_attn_flat.reshape(bsz, t_q, self.num_heads, self.head_dim),
                (0, 2, 1, 3),
            )

        k_start_pos = state.get("k_start_pos", 0)
        t_k = k_bh.shape[-2]
        if probs is None:
            rows = state["query_rows"]
            d_q_bh = np.empty(q_bh.shape, dtype=d_attn_out.dtype)
            # Accumulate K/V gradients directly into [B, H_kv, T_k, D] per tile to
            # avoid retaining a num_kv_groups-expanded buffer across the sequence.
            d_k_kv = np.zeros(
                (bsz, self.num_kv_heads, t_k, self.head_dim), dtype=d_attn_out.dtype
            )
            d_v_kv = np.zeros(
                (bsz, self.num_kv_heads, t_k, self.head_dim), dtype=d_attn_out.dtype
            )
            for first in range(0, t_q, rows):
                block = slice(first, first + rows)
                end = min(t_k, (state["start_pos"] - k_start_pos) + first + rows)
                queries = q_bh[..., block, :]
                k_tile = k_bh[..., :end, :]
                v_tile = v_bh[..., :end, :]
                tile_probs = self._probabilities(
                    queries, k_tile, state["start_pos"] + first, k_start_pos=k_start_pos
                )
                d_q, d_k, d_v = self._attention_gradients(
                    d_attn_out[..., block, :], queries, k_tile, v_tile, tile_probs
                )
                d_q_bh[..., block, :] = d_q
                # Only keys and values up to `end` are causally reachable by this query tile.
                d_k_kv[:, :, :end, :] += self._sum_kv_groups(d_k, bsz, end)
                d_v_kv[:, :, :end, :] += self._sum_kv_groups(d_v, bsz, end)
            d_k_rot = np.transpose(d_k_kv, (0, 2, 1, 3))
            d_v_proj = np.transpose(d_v_kv, (0, 2, 1, 3))
        else:
            d_q_bh, d_k_bh, d_v_bh = self._attention_gradients(d_attn_out, q_bh, k_bh, v_bh, probs)
            # GQA reduction across KV groups: reshape contiguous [B, H, T_k, D] before summing
            # over the group axis and transposing, avoiding full-tensor copies.
            d_k_rot = np.transpose(self._sum_kv_groups(d_k_bh, bsz, t_k), (0, 2, 1, 3))
            d_v_proj = np.transpose(self._sum_kv_groups(d_v_bh, bsz, t_k), (0, 2, 1, 3))

        if use_gqa_broadcast:
            d_q_rot = np.transpose(d_q_bh, (0, 3, 1, 2, 4)).reshape(
                bsz, t_q, self.num_heads, self.head_dim
            )
        else:
            d_q_rot = np.transpose(d_q_bh, (0, 2, 1, 3))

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
