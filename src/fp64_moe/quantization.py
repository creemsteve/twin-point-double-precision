"""Scaled low-bit rounding and packed INT4 tensors."""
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


class PackedInt4:
    """Packed nibbles with an FP32 peak per last-axis vector."""

    def __init__(self, shape: tuple[int, ...], *, log_unsigned: bool = False) -> None:
        self.shape = shape
        self.log_unsigned = log_unsigned
        self.size = int(np.prod(shape))
        self.codes = np.zeros((*shape[:-1], (shape[-1] + 1) // 2), dtype=np.uint8)
        self.peaks = np.zeros((*shape[:-1], 1), dtype=np.float32)

    def update(self, values: NDArray[np.floating], rows=...) -> None:
        codes = self.codes[rows]
        peaks = self.peaks[rows]
        values = np.asarray(values, dtype=np.float32)
        if values.shape != (*codes.shape[:-1], self.shape[-1]):
            raise ValueError("INT4 values do not match the packed tensor shape")
        if not np.isfinite(values).all():
            raise ValueError("INT4 cannot represent non-finite values")
        peak = np.max(np.abs(values), axis=-1, keepdims=True, initial=0)
        normalized = values / np.where(peak > 0, peak, 1)
        if self.log_unsigned:
            # AdamW variance can span several orders of magnitude. Preserve
            # exact zero and encode positive levels from peak/2**14 to peak.
            if np.any(values < 0):
                raise ValueError("Unsigned INT4 cannot represent negative values")
            exponents = np.rint(np.log2(np.maximum(normalized, np.float32(2**-14))))
            nibbles = np.where(values > 0, exponents + 15, 0).astype(np.uint8)
        else:
            # Signed tensors use symmetric [-7, 7] two's complement levels.
            levels = np.rint(normalized * 7).astype(np.int8)
            nibbles = levels.astype(np.uint8) & 15
        packed = nibbles[..., ::2] << 4
        low = nibbles[..., 1::2]
        packed[..., :low.shape[-1]] |= low
        codes[...] = packed
        peaks[...] = peak

    def _nibbles(self, rows=...) -> NDArray[np.int8]:
        codes = self.codes[rows]
        nibbles = np.empty((*codes.shape[:-1], self.shape[-1]), dtype=np.int8)
        nibbles[..., ::2] = codes >> 4
        low = nibbles[..., 1::2]
        low[...] = codes[..., :low.shape[-1]] & 15
        return nibbles

    def signed_levels(self, rows=...) -> NDArray[np.int8]:
        """Expand to integer lanes for the portable integer-product fallback."""
        return (self._nibbles(rows) ^ 8) - 8

    def unpack(self, rows=...) -> NDArray[np.float32]:
        if self.log_unsigned:
            nibbles = self._nibbles(rows)
            values = np.ldexp(np.ones(nibbles.shape, dtype=np.float32), nibbles - 15)
            values[nibbles == 0] = 0
        else:
            values = self.signed_levels(rows).astype(np.float32) / np.float32(7)
        return values * self.peaks[rows]

    def restore(self, codes: np.ndarray, peaks: np.ndarray) -> None:
        if (codes.dtype != np.uint8 or codes.shape != self.codes.shape
                or peaks.dtype != np.float32 or peaks.shape != self.peaks.shape
                or not np.isfinite(peaks).all() or np.any(peaks < 0)
                or (not self.log_unsigned and (np.any((codes >> 4) == 8) or np.any((codes & 15) == 8)))
                or (self.shape[-1] % 2 and np.any(codes[..., -1] & 15))):
            raise ValueError("Invalid packed INT4 checkpoint tensor")
        self.codes[...] = codes
        self.peaks[...] = peaks


def pack_int4(values: NDArray[np.floating]) -> PackedInt4:
    packed = PackedInt4(values.shape)
    packed.update(values)
    return packed


def store_weight(values: NDArray[np.floating], precision: Precision) -> NDArray[np.floating] | PackedInt4:
    if precision != "int4":
        return values
    return pack_int4(values)


def unpack_weight(weight: NDArray[np.floating] | PackedInt4) -> NDArray[np.floating]:
    return weight.unpack() if isinstance(weight, PackedInt4) else weight
