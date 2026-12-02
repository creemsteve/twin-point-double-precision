from __future__ import annotations

import math
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import threading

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
    result *= lhs.peaks
    result *= rhs.peaks.swapaxes(-1, -2) * np.float32(1.0 / 49.0)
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
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1 for linear_forward, got shape {x.shape}")
    if len(weight.shape) != 2:
        raise ValueError(f"Expected 2D weight for linear_forward, got shape {weight.shape}")
    orig_shape = x.shape
    in_dim = orig_shape[-1]
    out_dim = weight.shape[0]
    if weight.shape[1] != in_dim:
        raise ValueError(f"Linear weight shape {weight.shape} incompatible with input {orig_shape}")
    if bias is not None and bias.shape != (out_dim,):
        raise ValueError(f"Linear bias shape {bias.shape} incompatible with out_dim {out_dim}")
    rows = math.prod(orig_shape[:-1])
    if in_dim == 0:
        if _INT4_TRAINING.get():
            # Validate x and bias dtypes even when in_dim == 0 skips _training_dot_nt.
            _ = _compute_dtype(x) if bias is None else _compute_dtype(x, bias)
            out = np.zeros((rows, out_dim), dtype=np.float32)
        else:
            weight_arr = unpack_weight(weight)
            dtype = _compute_dtype(x, weight_arr) if bias is None else _compute_dtype(x, weight_arr, bias)
            out = np.zeros((rows, out_dim), dtype=dtype)
    else:
        x2d = x.reshape(rows, in_dim)
        if _INT4_TRAINING.get():
            out = _training_dot_nt(x2d, weight)
        else:
            weight_arr = unpack_weight(weight)
            dtype = _compute_dtype(x, weight_arr) if bias is None else _compute_dtype(x, weight_arr, bias)
            out = BACKEND.gemm_nt(x2d, weight_arr, dtype=dtype)
    if bias is not None:
        out += bias.astype(out.dtype, copy=False)[None, :]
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
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1 for rmsnorm_forward, got shape {x.shape}")
    dim = x.shape[-1]
    if weight.ndim != 1 or weight.shape[0] != dim:
        raise ValueError(f"RMSNorm weight must have shape ({dim},), got {weight.shape}")
    if dim == 0:
        return np.empty(x.shape, dtype=dtype), np.zeros(x.shape[:-1], dtype=dtype)
    x = x.astype(dtype, copy=False)
    # Cast scalar constants to dtype.type so NumPy 1.26 does not upcast to float64.
    one = dtype.type(1.0)
    eps_typed = dtype.type(eps)
    inv_rms = one / np.sqrt(np.mean(x * x, axis=-1) + eps_typed)
    return (x * inv_rms[..., None]) * weight.astype(dtype, copy=False), inv_rms


def softmax_forward(x: FloatArray) -> FloatArray:
    dtype = _compute_dtype(x)
    if dtype == np.float64:
        return BACKEND.softmax_forward(x)
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1 for softmax_forward, got shape {x.shape}")
    if x.shape[-1] == 0:
        return np.empty(x.shape, dtype=dtype)
    x = x.astype(dtype, copy=False)
    with np.errstate(invalid="ignore"):
        exp = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp / np.sum(exp, axis=-1, keepdims=True)


def log_softmax_forward(x: FloatArray) -> FloatArray:
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1 for log_softmax_forward, got shape {x.shape}")
    dtype = _compute_dtype(x)
    if x.shape[-1] == 0:
        return np.empty(x.shape, dtype=dtype)
    x = x.astype(dtype, copy=False)
    if x.size == 0:
        return np.empty(x.shape, dtype=dtype)
    with np.errstate(invalid="ignore"):
        m = np.max(x, axis=-1, keepdims=True)
        shifted = x - m
        exp_shifted = np.exp(shifted)
        if dtype == np.float64:
            cols = x.shape[-1]
            rows = x.size // cols
            sum_exp = BACKEND.neumaier_sum_rows(
                exp_shifted.reshape(rows, cols)
            ).reshape(*x.shape[:-1], 1)
        else:
            sum_exp = np.sum(exp_shifted, axis=-1, keepdims=True)
        log_sum_exp = np.log(sum_exp)
        return shifted - log_sum_exp


def swiglu_forward(gate: FloatArray, up: FloatArray) -> FloatArray:
    dtype = _compute_dtype(gate, up)
    if dtype == np.float64:
        return BACKEND.swiglu_forward(gate, up)
    if gate.shape != up.shape:
        raise ValueError(f"swiglu shape mismatch: {gate.shape} vs {up.shape}")
    gate = gate.astype(dtype, copy=False)
    up = up.astype(dtype, copy=False)
    return (gate * _sigmoid(gate)) * up


def _sigmoid(x: FloatArray) -> FloatArray:
    # Computing exp(-abs(x)) keeps both branches finite for large FP32 logits.
    one = x.dtype.type(1.0)
    zero = x.dtype.type(0.0)
    exp = np.exp(-np.abs(x))
    return np.where(x >= zero, one, exp) / (one + exp)


def silu_and_grad(x: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return (silu(x), d_silu/dx) in the compute dtype."""
    x = x.astype(_compute_dtype(x), copy=False)
    one = x.dtype.type(1.0)
    zero = x.dtype.type(0.0)
    sig = _sigmoid(x)
    with np.errstate(invalid="ignore"):
        silu = x * sig
        grad = sig * (one + x * (one - sig))
    is_pos_inf = x == np.inf
    is_neg_inf = x == -np.inf
    if np.any(is_pos_inf) or np.any(is_neg_inf):
        # Preserve exact asymptotic limits at +-inf without producing NaN.
        silu = np.where(is_neg_inf, zero, silu)
        grad = np.where(is_pos_inf, one, np.where(is_neg_inf, zero, grad))
    return silu, grad


def precompute_rope_tables(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    dtype: np.dtype | type = np.float64,
) -> tuple[FloatArray, FloatArray]:
    """Compute cosine and sine RoPE tables of shape [max_seq_len, head_dim // 2]."""
    if max_seq_len < 0:
        raise ValueError(f"Expected max_seq_len >= 0, got {max_seq_len}")
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"Expected positive even head_dim for RoPE, got {head_dim}")
    if theta <= 0.0:
        raise ValueError(f"Expected theta > 0 for RoPE, got {theta}")
    target_dtype = np.dtype(dtype)
    if target_dtype not in (np.float16, np.float32, np.float64):
        raise TypeError(f"Expected float16, float32, or float64 dtype, got {target_dtype}")
    half = head_dim // 2
    idx = np.arange(0, half, dtype=np.float64)
    inv_freq = 1.0 / np.power(np.float64(theta), (2.0 * idx) / np.float64(head_dim))
    positions = np.arange(max_seq_len, dtype=np.float64)
    freqs = np.outer(positions, inv_freq)
    return (
        np.cos(freqs).astype(target_dtype, copy=False),
        np.sin(freqs).astype(target_dtype, copy=False),
    )


def apply_rope(
    x: FloatArray,
    cos_tab: FloatArray,
    sin_tab: FloatArray,
) -> FloatArray:
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor [B, T, H, D] for RoPE, got shape {x.shape}")
    b, t, h, d = x.shape
    if d % 2 != 0:
        raise ValueError(f"Expected even head_dim for RoPE, got shape {x.shape}")
    # Derive compute precision from x alone so default FP64 RoPE tables do not upcast FP32 inputs.
    dtype = _compute_dtype(x)
    if dtype == np.float64:
        return BACKEND.rope_apply(x, cos_tab, sin_tab)
    half = d // 2
    if cos_tab.shape != sin_tab.shape:
        raise ValueError(f"cos_tab and sin_tab shape mismatch: {cos_tab.shape} vs {sin_tab.shape}")
    if not (
        (cos_tab.ndim == 2 and cos_tab.shape == (t, half))
        or (cos_tab.ndim == 3 and cos_tab.shape == (b, t, half))
    ):
        raise ValueError(
            f"Expected cos_tab/sin_tab shape {(t, half)} or {(b, t, half)}, got {cos_tab.shape}"
        )
    x = x.astype(dtype, copy=False)
    out = np.empty_like(x)
    if b == 0 or t == 0 or h == 0 or d == 0:
        return out
    x0, x1 = x[..., :half], x[..., half:]
    cos = cos_tab.astype(dtype, copy=False)
    sin = sin_tab.astype(dtype, copy=False)
    cos_b = cos[None, :, None, :] if cos.ndim == 2 else cos[:, :, None, :]
    sin_b = sin[None, :, None, :] if sin.ndim == 2 else sin[:, :, None, :]
    out[..., :half] = x0 * cos_b - x1 * sin_b
    out[..., half:] = x1 * cos_b + x0 * sin_b
    return out


def cross_entropy_loss(
    logits: FloatArray,
    targets: np.ndarray,
) -> tuple[float, FloatArray]:
    """Compute mean cross-entropy loss and d_logits.

    logits: [N, V] floating point
    targets: [N] int64 (negative values ignored as padding)
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [N, V] for cross_entropy_loss, got shape {logits.shape}")
    logits = logits.astype(_compute_dtype(logits), copy=False)
    n, v = logits.shape
    if v == 0:
        raise ValueError("cross_entropy_loss requires non-empty vocabulary (V > 0)")
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    if targets.shape[0] != n:
        raise ValueError(f"targets len {targets.shape[0]} != logits rows {n}")
    valid_mask = targets >= 0
    valid_count = int(np.sum(valid_mask))
    if valid_count == 0:
        return 0.0, np.zeros_like(logits)

    all_valid = valid_count == n
    if all_valid:
        valid_targets = targets
        valid_logits = logits
    else:
        valid_idx = np.nonzero(valid_mask)[0]
        valid_targets = targets[valid_idx]
        valid_logits = logits[valid_idx]

    # Compute shifted log-sum-exp directly on valid rows so extreme negative logits
    # never underflow to a clamped 1e-300 probability floor.
    with np.errstate(invalid="ignore"):
        m = np.max(valid_logits, axis=-1, keepdims=True)
        shifted = valid_logits - m
        exp_shifted = np.exp(shifted)
    row_idx = np.arange(valid_count)
    if logits.dtype == np.float64:
        sum_exp = BACKEND.neumaier_sum_rows(exp_shifted)[:, None]
        log_sum_exp = np.log(sum_exp)
        log_probs_target = shifted[row_idx, valid_targets] - log_sum_exp[:, 0]
        loss = BACKEND.neumaier_sum(-log_probs_target) / float(valid_count)
    else:
        sum_exp = np.sum(exp_shifted, axis=-1, keepdims=True)
        log_sum_exp = np.log(sum_exp)
        log_probs_target = shifted[row_idx, valid_targets] - log_sum_exp[:, 0]
        loss = -np.mean(log_probs_target)

    exp_shifted /= sum_exp
    valid_probs = exp_shifted
    if all_valid:
        d_logits = valid_probs
        d_logits[row_idx, valid_targets] -= 1.0
    else:
        d_logits = np.zeros_like(logits)
        d_logits[valid_idx, :] = valid_probs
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
    history_drift: deque[float] = field(default_factory=lambda: deque(maxlen=256))
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    def observe_probs(self, probs: FloatArray) -> float:
        if probs.size == 0:
            return 0.0
        # Rely on sum finiteness to catch NaN/+inf/-inf in IEEE 754 without a full
        # elementwise np.isfinite(probs) temporary allocation.
        with np.errstate(over="ignore", invalid="ignore"):
            sums = np.sum(probs, axis=-1)
        if not bool(np.all(np.isfinite(sums))):
            with self._lock:
                self.nan_or_inf_events += 1
                self.checks_performed += math.prod(probs.shape[:-1])
            return 0.0
        drift = float(np.max(np.abs(sums - 1.0)))
        with self._lock:
            self.max_prob_sum_drift = max(self.max_prob_sum_drift, drift)
            self.checks_performed += int(sums.size)
            self.history_drift.append(drift)
        return drift

    def observe_activations(self, x: FloatArray) -> None:
        if x.size == 0:
            return
        # Use scalar min/max reductions to avoid allocating temporary isfinite/abs arrays.
        lo, hi = float(x.min()), float(x.max())
        is_finite = math.isfinite(lo) and math.isfinite(hi)
        with self._lock:
            if not is_finite:
                self.nan_or_inf_events += 1
                return
            self.max_activation_abs = max(self.max_activation_abs, max(abs(lo), abs(hi)))

    def summary(self) -> dict[str, float | int]:
        with self._lock:
            return {
                "max_prob_sum_drift": self.max_prob_sum_drift,
                "max_activation_abs": self.max_activation_abs,
                "nan_or_inf_events": self.nan_or_inf_events,
                "checks_performed": self.checks_performed,
            }
