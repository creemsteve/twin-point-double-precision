from __future__ import annotations

import numpy as np

from .ops import FloatArray
from .config import ModelConfig
from .quantization import PackedInt4


class LayerKVCache:
    """Pre-allocated KV cache for a single transformer layer."""

    def __init__(
        self,
        batch_size: int,
        max_seq_len: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: np.dtype | type = np.float64,
        *,
        packed: bool = False,
    ) -> None:
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        # Store KV cache in [B, H_kv, max_seq_len, D] layout so attention reads
        # [B, H_kv, T_k, D] prefixes directly without transposing the full cache.
        shape = (batch_size, num_kv_heads, max_seq_len, head_dim)
        self.k = PackedInt4(shape) if packed else np.zeros(shape, dtype=dtype)
        self.v = PackedInt4(shape) if packed else np.zeros(shape, dtype=dtype)
        # Grow unpacked FP32 shadow buffers lazily in power-of-2 chunks for INT4 caches
        # instead of eagerly allocating full max_seq_len buffers at initialization, while
        # still keeping decode O(T) by unpacking only newly appended tokens.
        if packed:
            init_cap = min(max_seq_len, 64)
            shadow_shape = (batch_size, num_kv_heads, init_cap, head_dim)
            self._unpacked_capacity = init_cap
            self._k_unpacked: FloatArray | None = np.zeros(shadow_shape, dtype=np.float32)
            self._v_unpacked: FloatArray | None = np.zeros(shadow_shape, dtype=np.float32)
        else:
            self._unpacked_capacity = 0
            self._k_unpacked = None
            self._v_unpacked = None
        self.seq_len = 0

    def _ensure_unpacked_capacity(self, required: int) -> None:
        if required <= self._unpacked_capacity:
            return
        new_cap = max(1, self._unpacked_capacity)
        while new_cap < required:
            new_cap *= 2
        new_cap = min(new_cap, self.max_seq_len)
        new_shape = (self.batch_size, self.num_kv_heads, new_cap, self.head_dim)
        new_k = np.zeros(new_shape, dtype=np.float32)
        new_v = np.zeros(new_shape, dtype=np.float32)
        if self.seq_len > 0:
            assert self._k_unpacked is not None and self._v_unpacked is not None
            new_k[:, :, : self.seq_len, :] = self._k_unpacked[:, :, : self.seq_len, :]
            new_v[:, :, : self.seq_len, :] = self._v_unpacked[:, :, : self.seq_len, :]
        self._k_unpacked = new_k
        self._v_unpacked = new_v
        self._unpacked_capacity = new_cap

    def append(self, k_new: FloatArray, v_new: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Append new K/V tokens of shape [B, T_new, H_kv, D] and return [B, H_kv, end, D]."""
        if k_new.shape != v_new.shape:
            raise ValueError(f"k_new shape {k_new.shape} != v_new shape {v_new.shape}")
        if (
            k_new.ndim != 4
            or k_new.shape[0] != self.batch_size
            or k_new.shape[2] != self.num_kv_heads
            or k_new.shape[3] != self.head_dim
        ):
            raise ValueError(
                f"Expected KV shape ({self.batch_size}, T_new, {self.num_kv_heads}, {self.head_dim}), "
                f"got {k_new.shape}"
            )
        t_new = k_new.shape[1]
        end = self.seq_len + t_new
        if end > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow: {end} > max_seq_len ({self.max_seq_len})"
            )
        k_bh = np.transpose(k_new, (0, 2, 1, 3))
        v_bh = np.transpose(v_new, (0, 2, 1, 3))
        if isinstance(self.k, PackedInt4) and isinstance(self.v, PackedInt4):
            self._ensure_unpacked_capacity(end)
            assert self._k_unpacked is not None and self._v_unpacked is not None
            rows = (slice(None), slice(None), slice(self.seq_len, end))
            self.k.update(k_bh, rows)
            self.v.update(v_bh, rows)
            # Unpack only the newly appended tokens into the persistent FP32 view.
            self._k_unpacked[:, :, self.seq_len : end, :] = self.k.unpack(rows)
            self._v_unpacked[:, :, self.seq_len : end, :] = self.v.unpack(rows)
            self.seq_len = end
            return self._k_unpacked[:, :, :end, :], self._v_unpacked[:, :, :end, :]
        self.k[:, :, self.seq_len : end, :] = k_bh
        self.v[:, :, self.seq_len : end, :] = v_bh
        self.seq_len = end
        return self.k[:, :, :end, :], self.v[:, :, :end, :]

    def truncate(self, new_len: int) -> None:
        if new_len < 0 or new_len > self.seq_len:
            raise ValueError(f"Invalid truncate length {new_len} for current seq_len {self.seq_len}")
        self.seq_len = new_len

    def reset(self) -> None:
        self.seq_len = 0


class KVCache:
    """Multi-layer KV cache supporting exact rollback for speculative decoding."""

    def __init__(self, config: ModelConfig, batch_size: int = 1) -> None:
        self.config = config
        self.batch_size = batch_size
        assert config.head_dim is not None
        self.layers = [
            LayerKVCache(
                batch_size=batch_size,
                max_seq_len=config.max_seq_len,
                num_kv_heads=config.num_kv_heads,
                head_dim=config.head_dim,
                dtype=config.parameter_dtype,
                packed=config.precision == "int4",
            )
            for _ in range(config.num_layers)
        ]

    @property
    def seq_len(self) -> int:
        return self.layers[0].seq_len if self.layers else 0

    def update(
        self,
        layer_idx: int,
        k_new: FloatArray,
        v_new: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        return self.layers[layer_idx].append(k_new, v_new)

    def truncate(self, new_len: int) -> None:
        """Exact rollback of all layers to new_len (O(1), zero-copy)."""
        if new_len < 0:
            raise ValueError(f"Invalid truncate length {new_len} (must be >= 0)")
        # Validate all layers before mutating any so partial-layer failures stay atomic.
        for idx, layer in enumerate(self.layers):
            if new_len > layer.seq_len:
                raise ValueError(
                    f"Invalid truncate length {new_len} for layer {idx} with seq_len {layer.seq_len}"
                )
        for layer in self.layers:
            layer.truncate(new_len)

    def rollback(self, n_tokens: int) -> None:
        if n_tokens < 0:
            raise ValueError(f"n_tokens must be >= 0, got {n_tokens}")
        if n_tokens == 0:
            return
        # Use max layer seq_len so rollback can recover if a forward pass failed mid-layer.
        base_len = max((layer.seq_len for layer in self.layers), default=0)
        target_len = base_len - n_tokens
        if target_len < 0:
            raise ValueError(f"Invalid rollback of {n_tokens} tokens from seq_len {base_len}")
        # Clamp per-layer target to layer.seq_len so layers that did not advance before
        # a mid-layer failure are not rejected by truncate().
        for layer in self.layers:
            layer.truncate(min(layer.seq_len, target_len))

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()
