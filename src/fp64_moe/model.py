from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .attention import GroupedQueryAttention
from .config import QUANTIZED_PRECISIONS, ModelConfig, Precision
from .kv_cache import KVCache
from .moe import FP64MoELayer, MoEForwardStats, SwiGLUFFN
from .ops import (
    FP64PrecisionTracker,
    FloatArray,
    Weight,
    cross_entropy_loss,
    int4_training_math,
    linear_forward,
    matmul,
    precompute_rope_tables,
    rmsnorm_forward,
)

from .quantization import PackedInt4, quantize, store_weight, unpack_weight


def _store_grad(grad: FloatArray, precision: Precision) -> Weight:
    """Store a gradient tensor in the configured precision, preserving non-finite FP32 grads for INT4."""
    if precision == "int4" and not np.isfinite(grad).all():
        # PackedInt4 cannot encode NaN/Inf; return raw FP32 so FP64AdamW.step()
        # can detect the non-finite norm and skip the step without crashing.
        return grad.astype(np.float32, copy=False)
    return store_weight(grad, precision)


def _rmsnorm_backward(
    d_out: FloatArray,
    x: FloatArray,
    weight: FloatArray,
    inv_rms: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Analytical backward for RMSNorm."""
    dim = x.shape[-1]
    x_2d = x.reshape(-1, dim)
    d_out_2d = d_out.reshape(-1, dim)
    inv_1d = inv_rms.reshape(-1, 1)

    x_norm = x_2d * inv_1d
    d_weight = np.sum(d_out_2d * x_norm, axis=0)

    d_x_norm = d_out_2d * weight[None, :]
    dot = np.sum(d_x_norm * x_norm, axis=-1, keepdims=True)
    d_x_2d = inv_1d * (d_x_norm - x_norm * (dot / float(dim)))
    return d_x_2d.reshape(x.shape), d_weight


@dataclass
class ModelOutput:
    logits: FloatArray
    aux_loss: float = 0.0
    z_loss: float = 0.0
    expert_counts: NDArray[np.int64] | None = None
    mean_router_entropy: float = 0.0
    dropped_tokens: int = 0


class TransformerBlock:
    """Single Transformer block with GQA and either MoE or Dense SwiGLU FFN."""

    def __init__(
        self,
        config: ModelConfig,
        layer_idx: int,
        rng: np.random.Generator,
        *,
        _init_weights: bool = True,
    ) -> None:
        self.config = config
        self.layer_idx = layer_idx

        def norm_weight() -> Weight:
            if not _init_weights:
                if config.precision == "int4":
                    return PackedInt4((config.hidden_dim,))
                return np.empty(config.hidden_dim, dtype=config.parameter_dtype)
            return store_weight(
                np.ones(config.hidden_dim, dtype=config.parameter_dtype), config.precision
            )

        self.norm1_w = norm_weight()
        self.attn = GroupedQueryAttention(config, rng, _init_weights=_init_weights)
        self.norm2_w = norm_weight()

        self.is_moe = config.moe is not None
        if config.moe is not None:
            self.ffn: FP64MoELayer | SwiGLUFFN = FP64MoELayer(
                config.hidden_dim, config.moe, config.init_std, rng,
                dtype=config.parameter_dtype, precision=config.precision,
                _init_weights=_init_weights,
            )
        else:
            self.ffn = SwiGLUFFN(
                config.hidden_dim, config.dense_intermediate_dim, config.init_std, rng,
                dtype=config.parameter_dtype, precision=config.precision,
                _init_weights=_init_weights,
            )

    def parameters(self) -> dict[str, Weight]:
        params: dict[str, Weight] = {
            "norm1_w": self.norm1_w,
            "norm2_w": self.norm2_w,
        }
        for k, v in self.attn.parameters().items():
            params[f"attn.{k}"] = v
        for k, v in self.ffn.parameters().items():
            params[f"ffn.{k}"] = v
        return params

    def forward(
        self,
        x: FloatArray,
        cos_tab: FloatArray,
        sin_tab: FloatArray,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
        training: bool = False,
        rng: np.random.Generator | None = None,
        return_state: bool = False,
    ) -> tuple[FloatArray, MoEForwardStats | None, dict[str, Any] | None]:
        h_norm1, inv_rms1 = rmsnorm_forward(x, self.norm1_w, self.config.rms_norm_eps)
        attn_out, attn_state = self.attn.forward(
            h_norm1,
            cos_tab,
            sin_tab,
            kv_cache=kv_cache,
            layer_idx=self.layer_idx,
            start_pos=start_pos,
            return_state=return_state,
        )
        h_mid = x + attn_out

        h_norm2, inv_rms2 = rmsnorm_forward(h_mid, self.norm2_w, self.config.rms_norm_eps)
        moe_stats: MoEForwardStats | None = None
        if isinstance(self.ffn, FP64MoELayer):
            ffn_out, moe_stats, ffn_state = self.ffn.forward(
                h_norm2, training=training, rng=rng, return_state=return_state
            )
        else:
            ffn_out, ffn_state = self.ffn.forward(h_norm2, return_state=return_state)

        out = h_mid + ffn_out

        if not return_state:
            return out, moe_stats, None

        state = {
            "x": x,
            "inv_rms1": inv_rms1,
            "attn_state": attn_state,
            "h_mid": h_mid,
            "inv_rms2": inv_rms2,
            "ffn_state": ffn_state,
        }
        return out, moe_stats, state

    def backward(
        self,
        d_out: FloatArray,
        state: dict[str, Any],
        include_aux_loss: bool = True,
    ) -> tuple[FloatArray, dict[str, FloatArray]]:
        grads: dict[str, FloatArray] = {}

        # Residual 2: out = h_mid + ffn_out
        if isinstance(self.ffn, FP64MoELayer):
            d_h_norm2, ffn_grads = self.ffn.backward(
                d_out, state["ffn_state"], include_aux_loss=include_aux_loss
            )
        else:
            d_h_norm2, ffn_grads = self.ffn.backward(d_out, state["ffn_state"])
        for k, v in ffn_grads.items():
            grads[f"ffn.{k}"] = v

        d_h_mid_from_norm2, d_norm2_w = _rmsnorm_backward(
            d_h_norm2, state["h_mid"], unpack_weight(self.norm2_w), state["inv_rms2"]
        )
        grads["norm2_w"] = d_norm2_w
        d_h_mid = d_out + d_h_mid_from_norm2

        # Residual 1: h_mid = x + attn_out
        d_h_norm1, attn_grads = self.attn.backward(d_h_mid, state["attn_state"])
        for k, v in attn_grads.items():
            grads[f"attn.{k}"] = v

        d_x_from_norm1, d_norm1_w = _rmsnorm_backward(
            d_h_norm1, state["x"], unpack_weight(self.norm1_w), state["inv_rms1"]
        )
        grads["norm1_w"] = d_norm1_w
        d_x = d_h_mid + d_x_from_norm1
        return d_x, grads


class FP64MoETransformer:
    """FP64-focused Mixture-of-Experts Decoder-Only Language Model."""

    def __init__(self, config: ModelConfig, *, _init_weights: bool = True) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        assert config.head_dim is not None

        def matrix_weight(rows: int, cols: int) -> Weight:
            if not _init_weights:
                if config.precision == "int4":
                    return PackedInt4((rows, cols))
                return np.empty((rows, cols), dtype=config.parameter_dtype)
            values = self.rng.normal(0.0, config.init_std, (rows, cols)).astype(
                config.parameter_dtype
            )
            return store_weight(values, config.precision)

        self.embed_tokens = matrix_weight(config.vocab_size, config.hidden_dim)
        self.blocks = [
            TransformerBlock(config, idx, self.rng, _init_weights=_init_weights)
            for idx in range(config.num_layers)
        ]
        if not _init_weights:
            self.norm_f_w: Weight = (
                PackedInt4((config.hidden_dim,))
                if config.precision == "int4"
                else np.empty(config.hidden_dim, dtype=config.parameter_dtype)
            )
        else:
            self.norm_f_w = store_weight(
                np.ones(config.hidden_dim, dtype=config.parameter_dtype), config.precision
            )
        if config.tie_word_embeddings:
            self.lm_head_w = self.embed_tokens
        else:
            self.lm_head_w = matrix_weight(config.vocab_size, config.hidden_dim)

        self.cos_tab, self.sin_tab = precompute_rope_tables(
            config.max_seq_len, config.head_dim, config.rope_theta
        )
        self.cos_tab = self.cos_tab.astype(config.compute_dtype, copy=False)
        self.sin_tab = self.sin_tab.astype(config.compute_dtype, copy=False)
        self.precision_tracker = FP64PrecisionTracker()
        if _init_weights and config.precision in QUANTIZED_PRECISIONS:
            for parameter in self.named_parameters().values():
                parameter[...] = quantize(parameter, config.precision)

    def named_parameters(self) -> dict[str, Weight]:
        params: dict[str, Weight] = {
            "embed_tokens": self.embed_tokens,
            "norm_f_w": self.norm_f_w,
        }
        for idx, blk in enumerate(self.blocks):
            for k, v in blk.parameters().items():
                params[f"blocks.{idx}.{k}"] = v
        if not self.config.tie_word_embeddings:
            params["lm_head_w"] = self.lm_head_w
        return params

    def parameter_count(self) -> int:
        return sum(int(p.size) for p in self.named_parameters().values())

    def active_parameter_count(self) -> int:
        """Return parameters activated per token (excluding inactive routed experts)."""
        total = self.parameter_count()
        if self.config.moe is None:
            return total
        inactive_experts = self.config.moe.num_experts - self.config.moe.num_experts_per_tok
        if inactive_experts <= 0:
            return total
        # Each expert has 3 matrices of size hidden_dim * expert_hidden_dim
        per_expert = 3 * self.config.hidden_dim * self.config.moe.expert_hidden_dim
        return total - self.config.num_layers * inactive_experts * per_expert

    def create_kv_cache(self, batch_size: int = 1) -> KVCache:
        return KVCache(self.config, batch_size=batch_size)

    def _embed(self, ids: NDArray[np.int64]) -> FloatArray:
        # Only unpack the requested embedding rows for the lookup.
        weight = self.embed_tokens
        rows = weight.unpack(ids) if isinstance(weight, PackedInt4) else weight[ids]
        return np.ascontiguousarray(rows, dtype=self.config.compute_dtype)

    def forward(
        self,
        input_ids: NDArray[np.int64] | list[list[int]] | list[int],
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
        training: bool = False,
        last_only: bool = False,
    ) -> ModelOutput:
        with int4_training_math(training and self.config.precision == "int4"):
            return self._forward(input_ids, kv_cache, start_pos, training, last_only)

    def _forward(
        self,
        input_ids: NDArray[np.int64] | list[list[int]] | list[int],
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
        training: bool = False,
        last_only: bool = False,
    ) -> ModelOutput:
        ids = np.asarray(input_ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None, :]
        if ids.ndim != 2:
            raise ValueError(f"Expected 1D or 2D input_ids, got shape {ids.shape}")
        bsz, seq_len = ids.shape
        if bsz <= 0 or seq_len <= 0:
            raise ValueError(f"input_ids must be non-empty, got shape {ids.shape}")
        if start_pos < 0:
            raise ValueError(f"start_pos must be >= 0, got {start_pos}")
        if start_pos + seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {start_pos + seq_len} exceeds max_seq_len {self.config.max_seq_len}"
            )
        if np.any(ids < 0) or np.any(ids >= self.config.vocab_size):
            raise ValueError(f"Token IDs must be in [0, {self.config.vocab_size})")

        h = self._embed(ids)
        total_aux = 0.0
        total_z = 0.0
        total_dropped = 0
        entropies: list[float] = []
        expert_counts_sum: NDArray[np.int64] | None = (
            np.zeros((self.config.moe.num_experts,), dtype=np.int64)
            if self.config.moe is not None
            else None
        )

        for blk in self.blocks:
            h, stats, _ = blk.forward(
                h,
                self.cos_tab,
                self.sin_tab,
                kv_cache=kv_cache,
                start_pos=start_pos,
                training=training,
                rng=self.rng,
                return_state=False,
            )
            if stats is not None:
                total_aux += stats.aux_loss
                total_z += stats.z_loss
                total_dropped += stats.dropped_tokens
                entropies.append(stats.mean_router_entropy)
                if expert_counts_sum is not None:
                    expert_counts_sum += stats.expert_counts

        # Slice to the final token before final RMSNorm when only the last logit is needed.
        if last_only:
            h = np.ascontiguousarray(h[:, -1:, :], dtype=self.config.compute_dtype)
        h_norm, _ = rmsnorm_forward(h, self.norm_f_w, self.config.rms_norm_eps)
        self.precision_tracker.observe_activations(h_norm)
        logits = linear_forward(h_norm, self.lm_head_w)

        n_moe_layers = max(1, len(entropies))
        return ModelOutput(
            logits=logits,
            aux_loss=total_aux / float(n_moe_layers) if entropies else 0.0,
            z_loss=total_z / float(n_moe_layers) if entropies else 0.0,
            expert_counts=expert_counts_sum,
            mean_router_entropy=float(np.mean(entropies)) if entropies else 0.0,
            dropped_tokens=total_dropped,
        )

    def forward_with_loss(
        self,
        input_ids: NDArray[np.int64] | list[list[int]],
        targets: NDArray[np.int64] | list[list[int]],
        include_aux_loss: bool = True,
    ) -> tuple[dict[str, float], dict[str, Weight]]:
        """Run training forward/backward, returning packed gradients in INT4 mode."""
        with int4_training_math(self.config.precision == "int4"):
            return self._forward_with_loss(input_ids, targets, include_aux_loss)

    def _forward_with_loss(
        self,
        input_ids: NDArray[np.int64] | list[list[int]],
        targets: NDArray[np.int64] | list[list[int]],
        include_aux_loss: bool,
    ) -> tuple[dict[str, float], dict[str, Weight]]:
        ids = np.asarray(input_ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None, :]
        tgt = np.asarray(targets, dtype=np.int64)
        if tgt.ndim == 1:
            tgt = tgt[None, :]
        if ids.ndim != 2 or tgt.ndim != 2:
            raise ValueError(f"Expected 1D or 2D inputs/targets, got {ids.shape} and {tgt.shape}")
        if ids.shape != tgt.shape:
            raise ValueError(f"input_ids shape {ids.shape} != targets shape {tgt.shape}")
        if ids.shape[0] <= 0 or ids.shape[1] <= 0:
            raise ValueError(f"input_ids must be non-empty, got shape {ids.shape}")
        if ids.shape[1] > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {ids.shape[1]} exceeds max_seq_len {self.config.max_seq_len}"
            )
        if np.any(ids < 0) or np.any(ids >= self.config.vocab_size):
            raise ValueError(f"Token IDs must be in [0, {self.config.vocab_size})")
        # Negative targets remain valid ignore indices; reject targets >= vocab_size upfront.
        if np.any(tgt >= self.config.vocab_size):
            raise ValueError(f"Target token IDs must be < {self.config.vocab_size}")

        h = self._embed(ids)
        block_states: list[dict[str, Any]] = []
        total_aux = 0.0
        total_z = 0.0
        moe_layers = 0
        # Only pass self.rng when router jitter is enabled so rng=None keeps
        # deterministic RNG state untouched for jitter-free runs.
        moe_rng = (
            self.rng
            if (self.config.moe is not None and self.config.moe.router_jitter_noise > 0.0)
            else None
        )

        for blk in self.blocks:
            h, stats, st = blk.forward(
                h,
                self.cos_tab,
                self.sin_tab,
                kv_cache=None,
                start_pos=0,
                training=True,
                rng=moe_rng,
                return_state=True,
            )
            assert st is not None
            block_states.append(st)
            if stats is not None:
                total_aux += stats.aux_loss
                total_z += stats.z_loss
                moe_layers += 1

        h_pre_norm = h
        h_norm, inv_rms_f = rmsnorm_forward(h_pre_norm, self.norm_f_w, self.config.rms_norm_eps)
        logits = linear_forward(h_norm, self.lm_head_w)

        bsz, seq_len, vocab = logits.shape
        ce_loss, d_logits_2d = cross_entropy_loss(
            logits.reshape(bsz * seq_len, vocab), tgt.reshape(-1)
        )
        del logits
        d_logits = d_logits_2d.reshape(bsz, seq_len, vocab)
        del d_logits_2d

        # Sum aux/z losses across MoE layers in total_loss (matching the backward pass
        # and FP32DeviceTrainer); metrics below report the per-layer mean for logging.
        aux_term = 0.0
        z_term = 0.0
        if include_aux_loss and self.config.moe is not None and moe_layers > 0:
            aux_term = self.config.moe.aux_loss_coef * total_aux
            z_term = self.config.moe.router_z_loss_coef * total_z
        total_loss = ce_loss + aux_term + z_term

        grads: dict[str, Weight] = {}
        d_logits_flat = d_logits.reshape(-1, vocab)
        del d_logits
        h_norm_flat = h_norm.reshape(-1, self.config.hidden_dim)
        d_lm_head = matmul(d_logits_flat.T, h_norm_flat)
        d_h_norm = matmul(d_logits_flat, self.lm_head_w).reshape(bsz, seq_len, self.config.hidden_dim)
        del d_logits_flat, h_norm, h_norm_flat

        d_h, d_norm_f_w = _rmsnorm_backward(d_h_norm, h_pre_norm, unpack_weight(self.norm_f_w), inv_rms_f)
        # Drop final-head activations/gradients before running the block backward loop.
        del h_pre_norm, d_h_norm, inv_rms_f
        # Store each completed gradient in the parameter precision used by
        # INT4 training. Other modes retain their existing compute-dtype arrays.
        precision = self.config.precision
        grads["norm_f_w"] = _store_grad(d_norm_f_w, precision)

        for idx in reversed(range(len(self.blocks))):
            blk_state = block_states.pop()
            d_h, blk_grads = self.blocks[idx].backward(
                d_h, blk_state, include_aux_loss=include_aux_loss
            )
            del blk_state
            for k, v in blk_grads.items():
                grads[f"blocks.{idx}.{k}"] = _store_grad(v, precision)

        d_embed = np.zeros(self.embed_tokens.shape, dtype=self.config.compute_dtype)
        np.add.at(d_embed, ids.reshape(-1), d_h.reshape(-1, self.config.hidden_dim))
        if self.config.tie_word_embeddings:
            grads["embed_tokens"] = _store_grad(d_embed + d_lm_head, precision)
        else:
            grads["embed_tokens"] = _store_grad(d_embed, precision)
            grads["lm_head_w"] = _store_grad(d_lm_head, precision)

        metrics = {
            "total_loss": float(total_loss),
            "ce_loss": float(ce_loss),
            "aux_loss": float(total_aux / max(1, moe_layers)) if moe_layers else 0.0,
            "z_loss": float(total_z / max(1, moe_layers)) if moe_layers else 0.0,
        }
        return metrics, grads

    def save_checkpoint(self, directory: str | Path) -> Path:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(self.config.to_dict(), indent=2))
        params = {}
        for name, weights in self.named_parameters().items():
            if isinstance(weights, PackedInt4):
                params[name] = weights.codes
                params[f"{name}.peak"] = weights.peaks
            else:
                params[name] = weights
        # The archive filename is part of the checkpoint format.
        np.savez(out_dir / "weights_fp64.npz", **params)
        return out_dir

    @classmethod
    def load_checkpoint(cls, directory: str | Path, *, precision: Precision | None = None) -> FP64MoETransformer:
        in_dir = Path(directory)
        payload = json.loads((in_dir / "config.json").read_text())
        saved_precision = payload.get("precision", "fp64")
        if precision is not None:
            payload["precision"] = precision
        cfg = ModelConfig.from_dict(payload)
        # Skip random weight sampling and initial quantization before loading .npz tensors.
        model = cls(cfg, _init_weights=False)
        requantize = cfg.precision != saved_precision and cfg.precision in QUANTIZED_PRECISIONS
        with np.load(in_dir / "weights_fp64.npz") as data:
            params = model.named_parameters()
            for name, arr in params.items():
                if name not in data:
                    raise KeyError(f"Missing weight '{name}' in checkpoint {in_dir}")
                loaded = data[name]
                if saved_precision == "int4":
                    peak_key = f"{name}.peak"
                    if peak_key not in data:
                        raise KeyError(f"Missing INT4 peak tensor '{peak_key}' in checkpoint {in_dir}")
                    packed = arr if isinstance(arr, PackedInt4) else PackedInt4(arr.shape)
                    try:
                        packed.restore(loaded, data[peak_key])
                    except ValueError as exc:
                        raise ValueError(
                            f"Failed to restore INT4 weight '{name}' (expected shape {arr.shape}): {exc}"
                        ) from exc
                    if packed is arr:
                        continue
                    loaded = packed.unpack()
                if isinstance(arr, PackedInt4):
                    if loaded.shape != arr.shape:
                        raise ValueError(
                            f"Shape mismatch for '{name}': expected {arr.shape}, got {loaded.shape}"
                        )
                    arr.update(loaded)
                    continue
                loaded = loaded.astype(arr.dtype, copy=False)
                if loaded.shape != arr.shape:
                    raise ValueError(
                        f"Shape mismatch for '{name}': expected {arr.shape}, got {loaded.shape}"
                    )
                arr[...] = quantize(loaded, cfg.precision) if requantize else loaded
        return model
