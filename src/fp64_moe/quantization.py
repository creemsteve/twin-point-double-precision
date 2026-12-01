"""Scaled low-bit formats emulated with dequantized FP32 arrays."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .config import Precision


def _e4m3_levels() -> NDArray[np.float32]:
    # E4M3FN reserves the largest mantissa at exponent 15 for NaN.
    codes = np.arange(127)
    exponent, mantissa = np.divmod(codes, 8)
    significand = np.where(exponent == 0, mantissa / 8, 1 + mantissa / 8)
    return np.ldexp(significand, np.maximum(exponent, 1) - 7).astype(np.float32)


_MAGNITUDES = {
    "fp8": _e4m3_levels(),
    "fp4": np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32),
    "int2": np.array([1, 3], dtype=np.float32),
    "int1": np.array([1], dtype=np.float32),
}


def quantize(values: NDArray[np.floating], precision: Precision) -> NDArray[np.floating]:
    """Round each last-axis vector to signed levels scaled by its absolute peak."""
    levels = _MAGNITUDES.get(precision)
    if levels is None or values.size == 0:
        return values
    # Preserve non-finite values for the model's numerical health checks.
    finite = np.isfinite(values)
    magnitude = np.where(finite, np.abs(values), 0)
    peak = np.max(magnitude, axis=-1, keepdims=True)
    normalized = magnitude / np.where(peak > 0, peak, 1) * levels[-1]
    # Midpoints partition the quantizer. Integer modes use their smallest
    # signed magnitude for zero inputs when the vector scale is nonzero.
    midpoints = (levels[:-1] + levels[1:]) * 0.5
    rounded = levels[np.searchsorted(midpoints, normalized, side="right")]
    dequantized = np.copysign((rounded / levels[-1]) * peak, values)
    return np.where(finite, dequantized, values)
