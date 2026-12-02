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
        shape = (batch_size, max_seq_len, num_kv_heads, head_dim)
        self.k = PackedInt4(shape) if packed else np.zeros(shape, dtype=dtype)
        self.v = PackedInt4(shape) if packed else np.zeros(shape, dtype=dtype)
        self.seq_len = 0

    def append(self, k_new: FloatArray, v_new: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Append new K/V tokens of shape [B, T_new, H_kv, D] and return the full K/V prefix."""
        t_new = k_new.shape[1]
        end = self.seq_len + t_new
        if end > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow: {end} > max_seq_len ({self.max_seq_len})"
            )
        if isinstance(self.k, PackedInt4) and isinstance(self.v, PackedInt4):
            rows = (slice(None), slice(self.seq_len, end))
            self.k.update(k_new, rows)
            self.v.update(v_new, rows)
            self.seq_len = end
            prefix = (slice(None), slice(end))
            return self.k.unpack(prefix), self.v.unpack(prefix)
        self.k[:, self.seq_len : end, :, :] = k_new
        self.v[:, self.seq_len : end, :, :] = v_new
        self.seq_len = end
        return self.k[:, :end, :, :], self.v[:, :end, :, :]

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
        for layer in self.layers:
            layer.truncate(new_len)

    def rollback(self, n_tokens: int) -> None:
        if n_tokens <= 0:
            return
        self.truncate(self.seq_len - n_tokens)

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()
