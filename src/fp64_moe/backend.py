from __future__ import annotations

import ctypes
import math
import os
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .cuda_backend import (
    DEFAULT_CUDA_SPLIT_MIN_FLOPS,
    CudaGemm,
    MultiCudaGemm,
    parse_cuda_devices,
)
from .quantization import PackedInt4
from .tpu_backend import TpuGemm

Float64Array = NDArray[np.float64]
MatrixArray = NDArray[np.float32 | np.float64]

_LIB_PATH = Path(__file__).resolve().parent / "_libfp64_kernels.so"
_DEKKER_SPLIT = float((1 << 27) + 1)


def _two_prod_fma(x: float, y: float) -> tuple[float, float]:
    p = x * y
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(p)):
        # Python's math.fma raises ValueError on inf * finite - inf, so skip FMA on non-finite terms.
        return p, 0.0
    return p, math.fma(x, y, -p)


def _two_prod_dekker(x: float, y: float) -> tuple[float, float]:
    p = x * y
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(p)):
        return p, 0.0
    # Scale operands by exact powers of 2 when |x| or |y| > 1e299 so _DEKKER_SPLIT * operand
    # cannot overflow float64.
    scale = 0
    if abs(x) > 1e299:
        x = math.ldexp(x, -60)
        scale += 60
    if abs(y) > 1e299:
        y = math.ldexp(y, -60)
        scale += 60
    p_scaled = math.ldexp(p, -scale) if scale else p
    cx = _DEKKER_SPLIT * x
    hx = cx - (cx - x)
    tx = x - hx
    cy = _DEKKER_SPLIT * y
    hy = cy - (cy - y)
    ty = y - hy
    err = ((hx * hy - p_scaled) + hx * ty + tx * hy) + tx * ty
    if scale:
        err = math.ldexp(err, scale)
    return p, err


def _neumaier_sum_seq(values: list[float]) -> float:
    s = 0.0
    c = 0.0
    for v in values:
        t = s + v
        if math.isfinite(t):
            if abs(s) >= abs(v):
                c += (s - t) + v
            else:
                c += (v - t) + s
        s = t
    return s + c


_two_prod = _two_prod_fma if hasattr(math, "fma") else _two_prod_dekker


def _parse_min_flops(env_var: str) -> int:
    raw = os.environ.get(env_var)
    if raw is None:
        return 0
    value = int(raw)
    if value < 0:
        raise ValueError(f"{env_var} must be non-negative, got {value}")
    return value


@dataclass(frozen=True)
class BackendStatus:
    native_loaded: bool
    avx2_fma_enabled: bool
    neon_enabled: bool = False
    accelerate_enabled: bool = False
    simd_backend: str = "scalar"
    library_path: str | None = None
    dtype: str = "float64"
    cuda_device: int | None = None
    cuda_devices: tuple[int, ...] = ()
    cuda_error: str | None = None
    tpu_device: int | None = None
    tpu_error: str | None = None
    int4_cpu_kernel: bool = False


class _FP64NativeBackend:
    """Native CPU kernels and optional CUDA/TPU matrix products with NumPy fallback."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._lib: ctypes.CDLL | None = None
        self._avx2_fma: bool = False
        self._neon: bool = False
        self._accelerate: bool = False
        self._simd_backend: str = "scalar"
        self._cuda: CudaGemm | MultiCudaGemm | None = None
        self._cuda_error: str | None = None
        self._cuda_min_flops: int = 0
        self._tpu: TpuGemm | None = None
        self._tpu_error: str | None = None
        self._tpu_min_flops: int = 0
        self._force_fallback: bool = os.environ.get("FP64_MOE_DISABLE_NATIVE", "0") == "1"
        self._load()
        self._load_cuda()
        self._load_tpu()

    def _load_cuda(self) -> None:
        # CUDA is opt-in so existing runs retain their CPU dispatch and numerical behavior.
        with self._lock:
            devices_spec = os.environ.get("FP64_MOE_CUDA_DEVICES")
            env_name = "FP64_MOE_CUDA_DEVICES" if devices_spec else "FP64_MOE_CUDA_DEVICE"
            spec = devices_spec if devices_spec else os.environ.get("FP64_MOE_CUDA_DEVICE")
            if not spec or self._force_fallback or self._cuda is not None or self._cuda_error is not None:
                return
            workers: list[CudaGemm] = []
            try:
                self._cuda_min_flops = _parse_min_flops("FP64_MOE_CUDA_MIN_FLOPS")
                split_raw = os.environ.get("FP64_MOE_CUDA_SPLIT_MIN_FLOPS")
                split_min_flops = (
                    DEFAULT_CUDA_SPLIT_MIN_FLOPS
                    if split_raw is None
                    else _parse_min_flops("FP64_MOE_CUDA_SPLIT_MIN_FLOPS")
                )
                indices = parse_cuda_devices(spec)
                if len(indices) == 1:
                    self._cuda = CudaGemm(indices[0])
                else:
                    for index in indices:
                        workers.append(CudaGemm(index))
                    self._cuda = MultiCudaGemm(workers, split_min_flops=split_min_flops)
            except (RuntimeError, ValueError) as exc:
                for worker in workers:
                    clear_fn = getattr(worker, "clear_weight_cache", None)
                    if callable(clear_fn):
                        clear_fn()
                workers.clear()
                self._cuda_error = f"{env_name}={spec!r}: {exc}"
                warnings.warn(f"{self._cuda_error}. Using CPU matrix products.", RuntimeWarning, stacklevel=2)

    def _load_tpu(self) -> None:
        # JAX and libtpu are optional, and only initialized when a device is requested.
        with self._lock:
            device = os.environ.get("FP64_MOE_TPU_DEVICE")
            if device is None or self._force_fallback or self._tpu is not None or self._tpu_error is not None:
                return
            try:
                self._tpu_min_flops = _parse_min_flops("FP64_MOE_TPU_MIN_FLOPS")
                index = int(device)
                if index < 0:
                    raise ValueError("TPU device index must be non-negative")
                self._tpu = TpuGemm(index)
            except (OSError, RuntimeError, ValueError) as exc:
                self._tpu_error = f"FP64_MOE_TPU_DEVICE={device!r}: {exc}"
                warnings.warn(f"{self._tpu_error}. Using non-TPU matrix products.", RuntimeWarning, stacklevel=2)

    def _reset_native_state(self, simd_backend: str) -> None:
        self._lib = None
        self._avx2_fma = False
        self._neon = False
        self._accelerate = False
        self._simd_backend = simd_backend

    def _load(self) -> None:
        with self._lock:
            if self._force_fallback or not _LIB_PATH.exists():
                self._reset_native_state("numpy-fallback")
                return

            try:
                lib = ctypes.CDLL(str(_LIB_PATH))
                # Use c_void_p for pointer parameters so callers can pass arr.ctypes.data directly
                # without allocating ctypes.POINTER wrappers on every kernel dispatch.
                c_ptr = ctypes.c_void_p
                c_i64 = ctypes.c_int64
                c_int = ctypes.c_int
                c_dbl = ctypes.c_double

                lib.fp64_has_avx2_fma.argtypes = []
                lib.fp64_has_avx2_fma.restype = c_int

                if hasattr(lib, "fp64_has_neon"):
                    lib.fp64_has_neon.argtypes = []
                    lib.fp64_has_neon.restype = c_int
                if hasattr(lib, "fp64_has_accelerate"):
                    lib.fp64_has_accelerate.argtypes = []
                    lib.fp64_has_accelerate.restype = c_int

                lib.fp64_neumaier_sum.argtypes = [c_ptr, c_i64]
                lib.fp64_neumaier_sum.restype = c_dbl

                if hasattr(lib, "fp64_neumaier_sum_rows"):
                    lib.fp64_neumaier_sum_rows.argtypes = [c_i64, c_i64, c_ptr, c_ptr]
                    lib.fp64_neumaier_sum_rows.restype = None

                lib.fp64_dot_compensated.argtypes = [c_ptr, c_ptr, c_i64]
                lib.fp64_dot_compensated.restype = c_dbl

                lib.fp64_gemm.argtypes = [c_i64, c_i64, c_i64, c_ptr, c_ptr, c_ptr, c_int]
                lib.fp64_gemm.restype = None

                lib.fp64_gemm_nt.argtypes = [c_i64, c_i64, c_i64, c_ptr, c_ptr, c_ptr, c_int]
                lib.fp64_gemm_nt.restype = None

                if hasattr(lib, "fp64_gemm_ex"):
                    lib.fp64_gemm_ex.argtypes = [
                        c_i64, c_i64, c_i64, c_ptr, c_ptr, c_ptr, c_int, c_int, c_int
                    ]
                    lib.fp64_gemm_ex.restype = None

                # A library built before INT4 support still runs through the integer fallback.
                if hasattr(lib, "int4_dot_nt"):
                    lib.int4_dot_nt.argtypes = [c_i64, c_i64, c_i64, c_i64, c_ptr, c_ptr, c_ptr]
                    lib.int4_dot_nt.restype = None

                lib.fp64_rmsnorm_forward.argtypes = [
                    c_i64,
                    c_i64,
                    c_ptr,
                    c_ptr,
                    c_dbl,
                    c_ptr,
                    c_ptr,
                ]
                lib.fp64_rmsnorm_forward.restype = None

                lib.fp64_softmax_forward.argtypes = [c_i64, c_i64, c_ptr, c_ptr]
                lib.fp64_softmax_forward.restype = None

                lib.fp64_swiglu_forward.argtypes = [c_i64, c_ptr, c_ptr, c_ptr]
                lib.fp64_swiglu_forward.restype = None

                lib.fp64_rope_apply.argtypes = [
                    c_i64,
                    c_i64,
                    c_i64,
                    c_i64,
                    c_i64,
                    c_ptr,
                    c_ptr,
                    c_ptr,
                    c_ptr,
                ]
                lib.fp64_rope_apply.restype = None

                self._lib = lib
                self._avx2_fma = bool(lib.fp64_has_avx2_fma())
                neon_fn = getattr(lib, "fp64_has_neon", None)
                acc_fn = getattr(lib, "fp64_has_accelerate", None)
                self._neon = bool(neon_fn()) if neon_fn is not None else False
                self._accelerate = bool(acc_fn()) if acc_fn is not None else False
            except (OSError, AttributeError) as exc:
                warnings.warn(
                    f"Failed to load native FP64 kernels ({exc}); falling back to NumPy.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._reset_native_state("numpy-fallback")
                return

            if self._accelerate and self._neon:
                self._simd_backend = "neon+accelerate"
            elif self._accelerate and self._avx2_fma:
                self._simd_backend = "avx2+fma+accelerate"
            elif self._accelerate:
                self._simd_backend = "accelerate"
            elif self._avx2_fma:
                self._simd_backend = "avx2+fma"
            elif self._neon:
                self._simd_backend = "neon"
            else:
                self._simd_backend = "scalar"

    def set_force_fallback(self, disabled: bool) -> None:
        with self._lock:
            self._force_fallback = disabled
            self._load()
            self._load_cuda()
            self._load_tpu()

    def reload(self) -> None:
        """Re-read backend environment variables and re-initialize native/GPU/TPU backends."""
        with self._lock:
            old_cuda = self._cuda
            if old_cuda is not None:
                clear_fn = getattr(old_cuda, "clear_weight_cache", None)
                if callable(clear_fn):
                    clear_fn()
                close_fn = getattr(old_cuda, "close", None)
                if callable(close_fn):
                    close_fn()
            self._cuda = None
            self._cuda_error = None
            self._tpu = None
            self._tpu_error = None
            self._force_fallback = os.environ.get("FP64_MOE_DISABLE_NATIVE", "0") == "1"
            self._load()
            self._load_cuda()
            self._load_tpu()

    def status(self) -> BackendStatus:
        with self._lock:
            cuda_active = self._cuda is not None and not self._force_fallback
            cuda_devices: tuple[int, ...] = ()
            if cuda_active:
                assert self._cuda is not None
                raw_devices = getattr(self._cuda, "devices", None)
                cuda_devices = tuple(raw_devices) if raw_devices is not None else (self._cuda.device,)
            return BackendStatus(
                native_loaded=self.has_native,
                avx2_fma_enabled=self._avx2_fma,
                neon_enabled=self._neon,
                accelerate_enabled=self._accelerate,
                simd_backend=self._simd_backend,
                library_path=str(_LIB_PATH) if self._lib is not None else None,
                cuda_device=cuda_devices[0] if cuda_devices else None,
                cuda_devices=cuda_devices,
                cuda_error=self._cuda_error,
                tpu_device=self._tpu.device if self._tpu is not None and not self._force_fallback else None,
                tpu_error=self._tpu_error,
                int4_cpu_kernel=hasattr(self._lib, "int4_dot_nt"),
            )

    @property
    def has_native(self) -> bool:
        with self._lock:
            return (
                self._lib is not None
                or (self._cuda is not None and not self._force_fallback)
                or (self._tpu is not None and not self._force_fallback)
            )

    def _matrix_accelerator(
        self, dtype: np.dtype, *, flops: int | None = None
    ) -> CudaGemm | MultiCudaGemm | TpuGemm | None:
        with self._lock:
            if self._force_fallback:
                return None
            # The TPU supports FP32 products. FP64 always stays on CUDA or the CPU.
            if dtype == np.float32:
                if self._tpu is not None and (flops is None or flops >= self._tpu_min_flops):
                    return self._tpu
                if self._cuda is not None and (flops is None or flops >= self._cuda_min_flops):
                    return self._cuda
                return None
            if dtype == np.float64 and self._cuda is not None and (flops is None or flops >= self._cuda_min_flops):
                return self._cuda
            return None

    @property
    def neon_enabled(self) -> bool:  # convenience
        with self._lock:
            return self._neon

    @property
    def accelerate_enabled(self) -> bool:
        with self._lock:
            return self._accelerate

    @property
    def simd_backend(self) -> str:
        with self._lock:
            return self._simd_backend

    def neumaier_sum(self, x: Float64Array) -> float:
        arr = np.ascontiguousarray(x, dtype=np.float64).ravel()
        with self._lock:
            lib = self._lib
        if lib is not None:
            return float(
                lib.fp64_neumaier_sum(
                    arr.ctypes.data,
                    arr.size,
                )
            )
        # Pure-Python/NumPy Neumaier fallback for exactness
        return _neumaier_sum_seq(arr.tolist())

    def neumaier_sum_rows(self, x: Float64Array) -> Float64Array:
        arr = np.ascontiguousarray(x, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array for neumaier_sum_rows, got shape {arr.shape}")
        rows, cols = arr.shape
        out = np.empty((rows,), dtype=np.float64)
        if rows == 0:
            return out
        if cols == 0:
            out.fill(0.0)
            return out
        with self._lock:
            lib = self._lib
        if lib is not None and hasattr(lib, "fp64_neumaier_sum_rows"):
            lib.fp64_neumaier_sum_rows(
                rows,
                cols,
                arr.ctypes.data,
                out.ctypes.data,
            )
            return out
        for r, row in enumerate(arr.tolist()):
            out[r] = _neumaier_sum_seq(row)
        return out

    def dot_compensated(self, a: Float64Array, b: Float64Array) -> float:
        aa = np.ascontiguousarray(a, dtype=np.float64).ravel()
        bb = np.ascontiguousarray(b, dtype=np.float64).ravel()
        if aa.size != bb.size:
            raise ValueError(f"dot_compensated size mismatch: {aa.size} vs {bb.size}")
        with self._lock:
            lib = self._lib
        if lib is not None:
            return float(
                lib.fp64_dot_compensated(
                    aa.ctypes.data,
                    bb.ctypes.data,
                    aa.size,
                )
            )
        # Pure-Python Ogita-Rump-Oishi Dot2 fallback matching native compensation.
        s = 0.0
        err = 0.0
        for x_val, y_val in zip(aa.tolist(), bb.tolist()):
            p, pi = _two_prod(x_val, y_val)
            t = s + p
            if math.isfinite(t):
                s_err = (s - t) + p if abs(s) >= abs(p) else (p - t) + s
                err += (pi + s_err) if math.isfinite(pi) else s_err
            s = t
        return s + err

    def gemm(
        self,
        a: Float64Array,
        b: Float64Array,
        out: Float64Array | None = None,
        accumulate: bool = False,
    ) -> Float64Array:
        return self._gemm(a, b, out, accumulate, transpose_b=False)

    def gemm_nt(
        self,
        a: np.ndarray,
        b: np.ndarray,
        out: MatrixArray | None = None,
        accumulate: bool = False,
        *,
        dtype: np.dtype = np.dtype(np.float64),
    ) -> MatrixArray:
        """Compute A[M, K] @ B[N, K]^T -> C[M, N]."""
        return self._gemm(a, b, out, accumulate, transpose_b=True, dtype=np.dtype(dtype))

    def _gemm(
        self,
        a: np.ndarray,
        b: np.ndarray,
        out: MatrixArray | None,
        accumulate: bool,
        *,
        transpose_b: bool,
        dtype: np.dtype = np.dtype(np.float64),
    ) -> MatrixArray:
        inner_axis = 1 if transpose_b else 0
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[inner_axis]:
            operation = "gemm_nt" if transpose_b else "gemm"
            raise ValueError(f"Incompatible shapes for {operation}: {a.shape} and {b.shape}")
        m, k = a.shape
        n = b.shape[1 - inner_axis]
        if out is None:
            out = np.empty((m, n), dtype=dtype)
            accumulate = False
        elif out.dtype != dtype or not out.flags.c_contiguous or not out.flags.writeable:
            raise TypeError(f"out must be writable C-contiguous {dtype}")
        elif out.shape != (m, n):
            raise ValueError(f"out must have shape {(m, n)}, got {out.shape}")
        elif np.shares_memory(out, a) or np.shares_memory(out, b):
            raise ValueError("out must not alias input matrices a or b")

        flops = 2 * m * n * k
        # Acquire _lock once across accelerator + native library selection.
        with self._lock:
            accelerator = self._matrix_accelerator(dtype, flops=flops)
            lib = self._lib if accelerator is None else None
        if accelerator is not None:
            aa = np.ascontiguousarray(a, dtype=dtype)
            bb = np.ascontiguousarray(b, dtype=dtype)
            accelerator.multiply(aa, bb, out, transpose_b=transpose_b, accumulate=accumulate)
        elif lib is not None and dtype == np.float64:
            gemm_ex = getattr(lib, "fp64_gemm_ex", None)
            # Pass F-contiguous / transposed float64 views directly to fp64_gemm_ex
            # without full-matrix contiguous copies.
            a_f_contig = (
                a.dtype == dtype and a.flags.f_contiguous and not a.flags.c_contiguous
            )
            b_f_contig = (
                b.dtype == dtype and b.flags.f_contiguous and not b.flags.c_contiguous
            )
            if gemm_ex is not None and (a_f_contig or b_f_contig):
                aa = a if a_f_contig else np.ascontiguousarray(a, dtype=dtype)
                bb = b if b_f_contig else np.ascontiguousarray(b, dtype=dtype)
                # F-contiguous B flips whether cblas_dgemm sees B as transposed.
                trans_b_eff = transpose_b ^ b_f_contig
                gemm_ex(
                    m,
                    n,
                    k,
                    aa.ctypes.data,
                    bb.ctypes.data,
                    out.ctypes.data,
                    1 if a_f_contig else 0,
                    1 if trans_b_eff else 0,
                    1 if accumulate else 0,
                )
            else:
                aa = np.ascontiguousarray(a, dtype=dtype)
                bb = np.ascontiguousarray(b, dtype=dtype)
                kernel = lib.fp64_gemm_nt if transpose_b else lib.fp64_gemm
                kernel(
                    m,
                    n,
                    k,
                    aa.ctypes.data,
                    bb.ctypes.data,
                    out.ctypes.data,
                    1 if accumulate else 0,
                )
        else:
            # Skip contiguous copies on the NumPy fallback path; np.matmul handles strided views.
            aa = np.asarray(a, dtype=dtype)
            bb = np.asarray(b, dtype=dtype)
            rhs = bb.T if transpose_b else bb
            if accumulate:
                out += aa @ rhs
            else:
                np.matmul(aa, rhs, out=out)
        return out

    def int4_dot_nt(self, a: PackedInt4, b: PackedInt4) -> NDArray[np.int32]:
        """Multiply signed INT4 rows with exact INT32 accumulation."""
        if len(a.shape) < 2 or len(b.shape) < 2:
            raise ValueError(
                f"INT4 dot products require at least 2D tensors, got {a.shape} and {b.shape}"
            )
        width = a.shape[-1]
        if b.shape[-1] != width or a.log_unsigned or b.log_unsigned:
            raise ValueError("INT4 dot products require signed rows of the same width")
        if width > np.iinfo(np.int32).max // 49:
            raise ValueError("INT4 dot product width exceeds the INT32 accumulation range")

        with self._lock:
            kernel = getattr(self._lib, "int4_dot_nt", None)
        if kernel is None:
            return np.matmul(a.signed_levels(), b.signed_levels().swapaxes(-1, -2), dtype=np.int32)

        batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        m, n = a.shape[-2], b.shape[-2]
        row_bytes = a.codes.shape[-1]
        out = np.empty((*batch, m, n), dtype=np.int32)
        if m == 0 or n == 0 or 0 in batch:
            return out

        a_base = np.ascontiguousarray(a.codes)
        b_base = np.ascontiguousarray(b.codes)
        if a.shape[:-2] == b.shape[:-2]:
            kernel(
                math.prod(batch), m, n, row_bytes,
                a_base.ctypes.data,
                b_base.ctypes.data,
                out.ctypes.data,
            )
            return out
        if not b.shape[:-2]:
            # Collapse batched A [..., M, K] against 2D B [N, K] into one kernel call.
            kernel(
                1, math.prod(batch) * m, n, row_bytes,
                a_base.ctypes.data,
                b_base.ctypes.data,
                out.ctypes.data,
            )
            return out

        # Broadcast batch dims lazily with zero-copy views rather than materializing (*batch, ...).
        a_view = np.broadcast_to(a_base, (*batch, m, row_bytes))
        b_view = np.broadcast_to(b_base, (*batch, n, row_bytes))
        for idx in np.ndindex(*batch):
            a_slice = a_view[idx]
            b_slice = b_view[idx]
            out_slice = out[idx]
            kernel(
                1, m, n, row_bytes,
                a_slice.ctypes.data,
                b_slice.ctypes.data,
                out_slice.ctypes.data,
            )
        return out

    def matmul(self, a: np.ndarray, b: np.ndarray, *, dtype: np.dtype | None = None) -> np.ndarray:
        """Offload dense backward and batched attention products in the selected dtype."""
        compute_dtype = np.result_type(a, b) if dtype is None else np.dtype(dtype)
        if a.ndim < 2 or b.ndim < 2 or a.shape[:-2] != b.shape[:-2] or a.shape[-1] != b.shape[-2]:
            return np.matmul(a, b, dtype=dtype)
        batches = math.prod(a.shape[:-2])
        m, k = a.shape[-2], a.shape[-1]
        n = b.shape[-1]
        accelerator = self._matrix_accelerator(compute_dtype, flops=2 * batches * m * n * k)
        # All model batch dimensions match. Let NumPy handle vector and broadcast semantics.
        if accelerator is None:
            return np.matmul(a, b, dtype=dtype)
        aa = np.ascontiguousarray(a, dtype=compute_dtype)
        bb = np.ascontiguousarray(b, dtype=compute_dtype)
        out = np.empty((*aa.shape[:-1], bb.shape[-1]), dtype=compute_dtype)
        accelerator.multiply(aa, bb, out)
        return out

    def rmsnorm_forward(
        self,
        x: Float64Array,
        weight: Float64Array,
        eps: float = 1e-12,
    ) -> tuple[Float64Array, Float64Array]:
        x_arr = np.asarray(x, dtype=np.float64)
        w_arr = np.asarray(weight, dtype=np.float64)
        if x_arr.ndim < 1:
            raise ValueError(f"Expected x.ndim >= 1 for rmsnorm_forward, got shape {x_arr.shape}")
        orig_shape = x_arr.shape
        dim = orig_shape[-1]
        if w_arr.ndim != 1 or w_arr.shape[0] != dim:
            raise ValueError(f"RMSNorm weight must have shape ({dim},), got {w_arr.shape}")
        if dim == 0:
            return np.empty(orig_shape, dtype=np.float64), np.zeros(orig_shape[:-1], dtype=np.float64)
        if x_arr.size == 0:
            return np.empty(orig_shape, dtype=np.float64), np.empty(orig_shape[:-1], dtype=np.float64)
        with self._lock:
            lib = self._lib
        if lib is not None:
            xx = np.ascontiguousarray(x_arr, dtype=np.float64)
            ww = np.ascontiguousarray(w_arr, dtype=np.float64)
            rows = xx.size // dim
            x2d = xx.reshape(rows, dim)
            out = np.empty_like(x2d)
            inv_rms = np.empty((rows,), dtype=np.float64)
            lib.fp64_rmsnorm_forward(
                rows,
                dim,
                x2d.ctypes.data,
                ww.ctypes.data,
                float(eps),
                out.ctypes.data,
                inv_rms.ctypes.data,
            )
            return out.reshape(orig_shape), inv_rms.reshape(orig_shape[:-1])
        sq = (x_arr * x_arr).reshape(-1, dim)
        mean_sq = (self.neumaier_sum_rows(sq) / float(dim)).reshape(orig_shape[:-1])
        inv_rms = 1.0 / np.sqrt(mean_sq + eps)
        out = (x_arr * inv_rms[..., None]) * w_arr
        return out, inv_rms

    def softmax_forward(self, x: Float64Array) -> Float64Array:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim < 1:
            raise ValueError(f"Expected x.ndim >= 1 for softmax_forward, got shape {x_arr.shape}")
        orig_shape = x_arr.shape
        cols = orig_shape[-1]
        if cols == 0 or x_arr.size == 0:
            return np.empty(orig_shape, dtype=np.float64)
        with self._lock:
            lib = self._lib
        if lib is not None:
            xx = np.ascontiguousarray(x_arr, dtype=np.float64)
            rows = xx.size // cols
            x2d = xx.reshape(rows, cols)
            out = np.empty_like(x2d)
            lib.fp64_softmax_forward(
                rows,
                cols,
                x2d.ctypes.data,
                out.ctypes.data,
            )
            return out.reshape(orig_shape)
        with np.errstate(invalid="ignore"):
            m = np.max(x_arr, axis=-1, keepdims=True)
            e = np.exp(x_arr - m)
            denom = self.neumaier_sum_rows(e.reshape(-1, cols)).reshape(*orig_shape[:-1], 1)
            return e / denom

    def swiglu_forward(self, gate: Float64Array, up: Float64Array) -> Float64Array:
        g_arr = np.asarray(gate, dtype=np.float64)
        u_arr = np.asarray(up, dtype=np.float64)
        if g_arr.shape != u_arr.shape:
            raise ValueError(f"swiglu shape mismatch: {g_arr.shape} vs {u_arr.shape}")
        if g_arr.size == 0:
            return np.empty(g_arr.shape, dtype=np.float64)
        with self._lock:
            lib = self._lib
        if lib is not None:
            gg = np.ascontiguousarray(g_arr, dtype=np.float64)
            uu = np.ascontiguousarray(u_arr, dtype=np.float64)
            out = np.empty_like(gg)
            lib.fp64_swiglu_forward(
                gg.size,
                gg.ctypes.data,
                uu.ctypes.data,
                out.ctypes.data,
            )
            return out
        # Evaluate exp(-|g|) <= 1 so neither branch overflows or emits NaN warnings.
        exp = np.exp(-np.abs(g_arr))
        sig = np.where(g_arr >= 0.0, 1.0, exp) / (1.0 + exp)
        with np.errstate(invalid="ignore"):
            silu = np.where(g_arr == -np.inf, 0.0, g_arr * sig)
        return silu * u_arr

    def rope_apply(
        self,
        x: Float64Array,
        cos_tab: Float64Array,
        sin_tab: Float64Array,
    ) -> Float64Array:
        """Apply half-split RoPE to x of shape [batch, seq, n_heads, head_dim]."""
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim != 4:
            raise ValueError(f"Expected 4D tensor [B, T, H, D], got {x_arr.shape}")
        b, t, h, d = x_arr.shape
        if d % 2 != 0:
            raise ValueError(f"Expected even head_dim for RoPE, got {d}")
        half = d // 2
        c_arr = np.asarray(cos_tab, dtype=np.float64)
        s_arr = np.asarray(sin_tab, dtype=np.float64)
        if c_arr.shape != s_arr.shape:
            raise ValueError(f"cos_tab and sin_tab shape mismatch: {c_arr.shape} vs {s_arr.shape}")
        if c_arr.ndim == 2 and c_arr.shape == (t, half):
            cos_batch_stride = 0
        elif c_arr.ndim == 3 and c_arr.shape == (b, t, half):
            cos_batch_stride = t * half
        else:
            raise ValueError(
                f"Expected cos_tab/sin_tab shape {(t, half)} or {(b, t, half)}, got {c_arr.shape}"
            )
        out = np.empty(x_arr.shape, dtype=np.float64)
        if b == 0 or t == 0 or h == 0 or d == 0:
            return out
        with self._lock:
            lib = self._lib
        if lib is not None:
            xx = np.ascontiguousarray(x_arr, dtype=np.float64)
            cc = np.ascontiguousarray(c_arr, dtype=np.float64)
            ss = np.ascontiguousarray(s_arr, dtype=np.float64)
            lib.fp64_rope_apply(
                b,
                t,
                h,
                d,
                cos_batch_stride,
                xx.ctypes.data,
                cc.ctypes.data,
                ss.ctypes.data,
                out.ctypes.data,
            )
        else:
            x0 = x_arr[..., :half]
            x1 = x_arr[..., half:]
            c_b = c_arr[None, :, None, :] if c_arr.ndim == 2 else c_arr[:, :, None, :]
            s_b = s_arr[None, :, None, :] if s_arr.ndim == 2 else s_arr[:, :, None, :]
            out[..., :half] = x0 * c_b - x1 * s_b
            out[..., half:] = x0 * s_b + x1 * c_b
        return out


BACKEND = _FP64NativeBackend()


def backend_info() -> dict[str, Any]:
    st = BACKEND.status()
    return {
        "native_loaded": st.native_loaded,
        "avx2_fma_enabled": st.avx2_fma_enabled,
        "neon_enabled": st.neon_enabled,
        "accelerate_enabled": st.accelerate_enabled,
        "simd_backend": st.simd_backend,
        "library_path": st.library_path,
        "dtype": st.dtype,
        "cuda_device": st.cuda_device,
        "cuda_devices": list(st.cuda_devices),
        "cuda_error": st.cuda_error,
        "tpu_device": st.tpu_device,
        "tpu_error": st.tpu_error,
        "int4_cpu_kernel": st.int4_cpu_kernel,
    }
