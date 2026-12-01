from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .backend import BACKEND, Float64Array


def as_fp64(arr: np.ndarray | list | float) -> Float64Array:
    """Convert input strictly to C-contiguous float64 array."""
    return np.ascontiguousarray(arr, dtype=np.float64)


def assert_fp64(*arrays: Float64Array) -> None:
    for a in arrays:
        if a.dtype != np.float64:
            raise TypeError(f"FP64 enforcement error: expected float64, got {a.dtype}")


def linear_forward(
    x: Float64Array,
    weight: Float64Array,
    bias: Float64Array | None = None,
) -> Float64Array:
    """Compute y = x @ weight.T (+ bias) in FP64 using native AVX2/FMA GEMM_NT."""
    assert_fp64(x, weight)
    orig_shape = x.shape
    in_dim = orig_shape[-1]
    out_dim = weight.shape[0]
    if weight.shape[1] != in_dim:
        raise ValueError(f"Linear weight shape {weight.shape} incompatible with input {orig_shape}")
    rows = x.size // in_dim
    x2d = np.ascontiguousarray(x.reshape(rows, in_dim), dtype=np.float64)
    out = BACKEND.gemm_nt(x2d, weight)
    if bias is not None:
        assert_fp64(bias)
        out += bias[None, :]
    return out.reshape(*orig_shape[:-1], out_dim)


def rmsnorm_forward(
    x: Float64Array,
    weight: Float64Array,
    eps: float = 1e-12,
) -> tuple[Float64Array, Float64Array]:
    assert_fp64(x, weight)
    return BACKEND.rmsnorm_forward(x, weight, eps)


def softmax_forward(x: Float64Array) -> Float64Array:
    assert_fp64(x)
    return BACKEND.softmax_forward(x)


def log_softmax_forward(x: Float64Array) -> Float64Array:
    assert_fp64(x)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - log_sum_exp


def swiglu_forward(gate: Float64Array, up: Float64Array) -> Float64Array:
    assert_fp64(gate, up)
    return BACKEND.swiglu_forward(gate, up)


def silu_and_grad(x: Float64Array) -> tuple[Float64Array, Float64Array]:
    """Return (silu(x), d_silu/dx) in FP64."""
    assert_fp64(x)
    sig = np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))
    silu = x * sig
    grad = sig * (1.0 + x * (1.0 - sig))
    return silu, grad


def precompute_rope_tables(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[Float64Array, Float64Array]:
    """Compute exact FP64 cosine and sine RoPE tables of shape [max_seq_len, head_dim // 2]."""
    half = head_dim // 2
    idx = np.arange(0, half, dtype=np.float64)
    inv_freq = 1.0 / np.power(np.float64(theta), (2.0 * idx) / np.float64(head_dim))
    positions = np.arange(max_seq_len, dtype=np.float64)
    freqs = np.outer(positions, inv_freq)
    return np.cos(freqs), np.sin(freqs)


def apply_rope(
    x: Float64Array,
    cos_tab: Float64Array,
    sin_tab: Float64Array,
) -> Float64Array:
    assert_fp64(x, cos_tab, sin_tab)
    return BACKEND.rope_apply(x, cos_tab, sin_tab)


def cross_entropy_loss(
    logits: Float64Array,
    targets: np.ndarray,
) -> tuple[float, Float64Array]:
    """Compute mean FP64 cross-entropy loss and d_logits.

    logits: [N, V] float64
    targets: [N] int64 (negative values ignored as padding)
    """
    assert_fp64(logits)
    n, v = logits.shape
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    if targets.shape[0] != n:
        raise ValueError(f"targets len {targets.shape[0]} != logits rows {n}")
    valid_mask = targets >= 0
    valid_count = int(np.sum(valid_mask))
    probs = softmax_forward(logits)
    d_logits = np.zeros_like(probs)
    if valid_count == 0:
        return 0.0, d_logits

    valid_idx = np.nonzero(valid_mask)[0]
    valid_targets = targets[valid_idx]
    p_true = np.maximum(probs[valid_idx, valid_targets], 1e-300)
    losses = -np.log(p_true)
    loss = BACKEND.neumaier_sum(losses) / float(valid_count)

    d_logits[valid_idx, :] = probs[valid_idx, :]
    d_logits[valid_idx, valid_targets] -= 1.0
    d_logits /= float(valid_count)
    return float(loss), d_logits


@dataclass
class FP64PrecisionTracker:
    """Tracks FP64 numerical health metrics across forward/speculative passes."""

    max_prob_sum_drift: float = 0.0
    max_activation_abs: float = 0.0
    nan_or_inf_events: int = 0
    checks_performed: int = 0
    history_drift: list[float] = field(default_factory=list)

    def observe_probs(self, probs: Float64Array) -> float:
        sums = np.sum(probs, axis=-1)
        drift = float(np.max(np.abs(sums - 1.0)))
        self.max_prob_sum_drift = max(self.max_prob_sum_drift, drift)
        self.checks_performed += int(sums.size)
        if not np.all(np.isfinite(probs)):
            self.nan_or_inf_events += 1
        self.history_drift.append(drift)
        if len(self.history_drift) > 256:
            self.history_drift.pop(0)
        return drift

    def observe_activations(self, x: Float64Array) -> None:
        if not np.all(np.isfinite(x)):
            self.nan_or_inf_events += 1
            return
        m = float(np.max(np.abs(x))) if x.size > 0 else 0.0
        self.max_activation_abs = max(self.max_activation_abs, m)

    def summary(self) -> dict[str, float | int]:
        return {
            "max_prob_sum_drift": self.max_prob_sum_drift,
            "max_activation_abs": self.max_activation_abs,
            "nan_or_inf_events": self.nan_or_inf_events,
            "checks_performed": self.checks_performed,
        }
