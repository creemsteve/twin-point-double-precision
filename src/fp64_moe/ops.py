from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .backend import BACKEND, Float64Array
from .quantization import PackedInt4, pack_int4, unpack_weight


FloatArray = NDArray[np.float16 | np.float32 | np.float64]
Weight = FloatArray | PackedInt4


# The forward and backward pass share the same layer functions as inference.
# Task-local dispatch keeps training from changing concurrent inference calls.
_INT4_TRAINING = ContextVar("int4_training", default=False)


@contextmanager
def int4_training_math(enabled: bool):
    token = _INT4_TRAINING.set(enabled)
    try:
        yield
    finally:
        _INT4_TRAINING.reset(token)


def _training_dot_nt(a: FloatArray, b: Weight) -> FloatArray:
    lhs = pack_int4(a)
    rhs = b if isinstance(b, PackedInt4) else pack_int4(b)
    result = BACKEND.int4_dot_nt(lhs, rhs).astype(np.float32)
    # Each output has one scale per operand row. Restore the units after the
    # integer accumulation, before FP32 nonlinearities and residuals.
    result *= lhs.peaks / np.float32(7)
    result *= rhs.peaks.swapaxes(-1, -2) / np.float32(7)
    return result


def as_fp64(arr: np.ndarray | list | float) -> Float64Array:
    """Convert input strictly to C-contiguous float64 array."""
    return np.ascontiguousarray(arr, dtype=np.float64)


def assert_fp64(*arrays: FloatArray) -> None:
    for a in arrays:
        if a.dtype != np.float64:
            raise TypeError(f"FP64 enforcement error: expected float64, got {a.dtype}")


def _compute_dtype(*arrays: FloatArray) -> np.dtype:
    if any(a.dtype not in (np.float16, np.float32, np.float64) for a in arrays):
        raise TypeError("Expected float16, float32, or float64 tensors")
    return np.result_type(np.float32, *(a.dtype for a in arrays))


def matmul(a: FloatArray, b: Weight) -> FloatArray:
    """Dispatch model matrix products in the active compute precision."""
    b = unpack_weight(b)
    if _INT4_TRAINING.get():
        # Pack along the contracted dimension. In backward products with a
        # stored weight, transposition changes which elements share a scale.
        return _training_dot_nt(a, b.swapaxes(-1, -2))
    return BACKEND.matmul(a, b, dtype=_compute_dtype(a, b))


def linear_forward(
    x: FloatArray,
    weight: Weight,
    bias: FloatArray | None = None,
) -> FloatArray:
    """Compute y = x @ weight.T (+ bias) in the selected compute dtype."""
    orig_shape = x.shape
    in_dim = orig_shape[-1]
    out_dim = weight.shape[0]
    if weight.shape[1] != in_dim:
        raise ValueError(f"Linear weight shape {weight.shape} incompatible with input {orig_shape}")
    rows = x.size // in_dim
    x2d = x.reshape(rows, in_dim)
    if _INT4_TRAINING.get():
        out = _training_dot_nt(x2d, weight)
    else:
        weight = unpack_weight(weight)
        dtype = _compute_dtype(x, weight) if bias is None else _compute_dtype(x, weight, bias)
        out = BACKEND.gemm_nt(x2d, weight, dtype=dtype)
    if bias is not None:
        out += bias[None, :]
    return out.reshape(*orig_shape[:-1], out_dim)


def rmsnorm_forward(
    x: FloatArray,
    weight: Weight,
    eps: float = 1e-12,
) -> tuple[FloatArray, FloatArray]:
    weight = unpack_weight(weight)
    dtype = _compute_dtype(x, weight)
    if dtype == np.float64:
        return BACKEND.rmsnorm_forward(x, weight, eps)
    x = x.astype(dtype, copy=False)
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1) + eps)
    return (x * inv_rms[..., None]) * weight, inv_rms


def softmax_forward(x: FloatArray) -> FloatArray:
    dtype = _compute_dtype(x)
    if dtype == np.float64:
        return BACKEND.softmax_forward(x)
    x = x.astype(dtype, copy=False)
    exp = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)


def log_softmax_forward(x: FloatArray) -> FloatArray:
    x = x.astype(_compute_dtype(x), copy=False)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - log_sum_exp


def swiglu_forward(gate: FloatArray, up: FloatArray) -> FloatArray:
    dtype = _compute_dtype(gate, up)
    if dtype == np.float64:
        return BACKEND.swiglu_forward(gate, up)
    if gate.shape != up.shape:
        raise ValueError(f"swiglu shape mismatch: {gate.shape} vs {up.shape}")
    gate = gate.astype(dtype, copy=False)
    return (gate * _sigmoid(gate)) * up


def _sigmoid(x: FloatArray) -> FloatArray:
    # Computing exp(-abs(x)) keeps both branches finite for large FP32 logits.
    exp = np.exp(-np.abs(x))
    return np.where(x >= 0.0, 1.0, exp) / (1.0 + exp)


def silu_and_grad(x: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return (silu(x), d_silu/dx) in the compute dtype."""
    x = x.astype(_compute_dtype(x), copy=False)
    sig = _sigmoid(x)
    silu = x * sig
    grad = sig * (1.0 + x * (1.0 - sig))
    return silu, grad


def precompute_rope_tables(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[FloatArray, FloatArray]:
    """Compute exact FP64 cosine and sine RoPE tables of shape [max_seq_len, head_dim // 2]."""
    half = head_dim // 2
    idx = np.arange(0, half, dtype=np.float64)
    inv_freq = 1.0 / np.power(np.float64(theta), (2.0 * idx) / np.float64(head_dim))
    positions = np.arange(max_seq_len, dtype=np.float64)
    freqs = np.outer(positions, inv_freq)
    return np.cos(freqs), np.sin(freqs)


def apply_rope(
    x: FloatArray,
    cos_tab: FloatArray,
    sin_tab: FloatArray,
) -> FloatArray:
    dtype = _compute_dtype(x, cos_tab, sin_tab)
    if dtype == np.float64:
        return BACKEND.rope_apply(x, cos_tab, sin_tab)
    half = x.shape[-1] // 2
    x = x.astype(dtype, copy=False)
    x0, x1 = x[..., :half], x[..., half:]
    cos = cos_tab[..., None, :]
    sin = sin_tab[..., None, :]
    return np.concatenate((x0 * cos - x1 * sin, x1 * cos + x0 * sin), axis=-1)


def cross_entropy_loss(
    logits: FloatArray,
    targets: np.ndarray,
) -> tuple[float, FloatArray]:
    """Compute mean cross-entropy loss and d_logits.

    logits: [N, V] floating point
    targets: [N] int64 (negative values ignored as padding)
    """
    logits = logits.astype(_compute_dtype(logits), copy=False)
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
    if logits.dtype == np.float64:
        p_true = np.maximum(probs[valid_idx, valid_targets], 1e-300)
        loss = BACKEND.neumaier_sum(-np.log(p_true)) / float(valid_count)
    else:
        # Log-softmax avoids taking the log of a probability that rounded to zero.
        loss = -np.mean(log_softmax_forward(logits)[valid_idx, valid_targets])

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

    def observe_probs(self, probs: FloatArray) -> float:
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

    def observe_activations(self, x: FloatArray) -> None:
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
