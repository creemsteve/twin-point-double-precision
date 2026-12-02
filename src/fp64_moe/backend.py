from __future__ import annotations

import ctypes
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .cuda_backend import CudaGemm
from .quantization import PackedInt4
from .tpu_backend import TpuGemm

Float64Array = NDArray[np.float64]
MatrixArray = NDArray[np.float32 | np.float64]

_LIB_PATH = Path(__file__).resolve().parent / "_libfp64_kernels.so"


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
    cuda_error: str | None = None
    tpu_device: int | None = None
    tpu_error: str | None = None
    int4_cpu_kernel: bool = False


class _FP64NativeBackend:
    """Native CPU kernels and optional CUDA/TPU matrix products with NumPy fallback."""

    def __init__(self) -> None:
        self._lib: ctypes.CDLL | None = None
        self._avx2_fma: bool = False
        self._neon: bool = False
        self._accelerate: bool = False
        self._simd_backend: str = "scalar"
        self._cuda: CudaGemm | None = None
        self._cuda_error: str | None = None
        self._tpu: TpuGemm | None = None
        self._tpu_error: str | None = None
        self._force_fallback: bool = os.environ.get("FP64_MOE_DISABLE_NATIVE", "0") == "1"
        self._load()
        self._load_cuda()
        self._load_tpu()

    def _load_cuda(self) -> None:
        # CUDA is opt-in so existing runs retain their CPU dispatch and numerical behavior.
        device = os.environ.get("FP64_MOE_CUDA_DEVICE")
        if device is None or self._force_fallback or self._cuda is not None or self._cuda_error is not None:
            return
        try:
            index = int(device)
            if not 0 <= index < 2**31:
                raise ValueError("CUDA device index is out of range")
            self._cuda = CudaGemm(index)
        except (RuntimeError, ValueError) as exc:
            self._cuda_error = f"FP64_MOE_CUDA_DEVICE={device!r}: {exc}"
            warnings.warn(f"{self._cuda_error}. Using CPU matrix products.", RuntimeWarning, stacklevel=2)

    def _load_tpu(self) -> None:
        # JAX and libtpu are optional, and only initialized when a device is requested.
        device = os.environ.get("FP64_MOE_TPU_DEVICE")
        if device is None or self._force_fallback or self._tpu is not None or self._tpu_error is not None:
            return
        try:
            index = int(device)
            if index < 0:
                raise ValueError("TPU device index must be non-negative")
            self._tpu = TpuGemm(index)
        except (OSError, RuntimeError, ValueError) as exc:
            self._tpu_error = f"FP64_MOE_TPU_DEVICE={device!r}: {exc}"
            warnings.warn(f"{self._tpu_error}. Using non-TPU matrix products.", RuntimeWarning, stacklevel=2)

    def _load(self) -> None:
        if self._force_fallback or not _LIB_PATH.exists():
            self._lib = None
            self._avx2_fma = False
            self._neon = False
            self._accelerate = False
            self._simd_backend = "numpy-fallback" if self._force_fallback else "scalar"
            return

        lib = ctypes.CDLL(str(_LIB_PATH))
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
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

        lib.fp64_neumaier_sum.argtypes = [c_dbl_p, c_i64]
        lib.fp64_neumaier_sum.restype = c_dbl

        lib.fp64_dot_compensated.argtypes = [c_dbl_p, c_dbl_p, c_i64]
        lib.fp64_dot_compensated.restype = c_dbl

        lib.fp64_gemm.argtypes = [c_i64, c_i64, c_i64, c_dbl_p, c_dbl_p, c_dbl_p, c_int]
        lib.fp64_gemm.restype = None

        lib.fp64_gemm_nt.argtypes = [c_i64, c_i64, c_i64, c_dbl_p, c_dbl_p, c_dbl_p, c_int]
        lib.fp64_gemm_nt.restype = None

        # A library built before INT4 support still runs through the integer fallback.
        if hasattr(lib, "int4_dot_nt"):
            byte_ptr = ctypes.POINTER(ctypes.c_uint8)
            int_ptr = ctypes.POINTER(ctypes.c_int32)
            lib.int4_dot_nt.argtypes = [c_i64, c_i64, c_i64, c_i64, byte_ptr, byte_ptr, int_ptr]
            lib.int4_dot_nt.restype = None

        lib.fp64_rmsnorm_forward.argtypes = [
            c_i64,
            c_i64,
            c_dbl_p,
            c_dbl_p,
            c_dbl,
            c_dbl_p,
            c_dbl_p,
        ]
        lib.fp64_rmsnorm_forward.restype = None

        lib.fp64_softmax_forward.argtypes = [c_i64, c_i64, c_dbl_p, c_dbl_p]
        lib.fp64_softmax_forward.restype = None

        lib.fp64_swiglu_forward.argtypes = [c_i64, c_dbl_p, c_dbl_p, c_dbl_p]
        lib.fp64_swiglu_forward.restype = None

        lib.fp64_rope_apply.argtypes = [
            c_i64,
            c_i64,
            c_i64,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
        ]
        lib.fp64_rope_apply.restype = None

        self._lib = lib
        self._avx2_fma = bool(lib.fp64_has_avx2_fma())
        neon_fn = getattr(lib, "fp64_has_neon", None)
        acc_fn = getattr(lib, "fp64_has_accelerate", None)
        self._neon = bool(neon_fn()) if neon_fn is not None else False
        self._accelerate = bool(acc_fn()) if acc_fn is not None else False
        if self._accelerate and self._neon:
            self._simd_backend = "neon+accelerate"
        elif self._accelerate:
            self._simd_backend = "accelerate"
        elif self._avx2_fma:
            self._simd_backend = "avx2+fma"
        elif self._neon:
            self._simd_backend = "neon"
        else:
            self._simd_backend = "scalar"

    def set_force_fallback(self, disabled: bool) -> None:
        self._force_fallback = disabled
        self._load()
        self._load_cuda()
        self._load_tpu()

    def status(self) -> BackendStatus:
        return BackendStatus(
            native_loaded=self.has_native,
            avx2_fma_enabled=self._avx2_fma,
            neon_enabled=self._neon,
            accelerate_enabled=self._accelerate,
            simd_backend=self._simd_backend,
            library_path=str(_LIB_PATH) if self._lib is not None else None,
            cuda_device=self._cuda.device if self._cuda is not None and not self._force_fallback else None,
            cuda_error=self._cuda_error,
            tpu_device=self._tpu.device if self._tpu is not None and not self._force_fallback else None,
            tpu_error=self._tpu_error,
            int4_cpu_kernel=hasattr(self._lib, "int4_dot_nt"),
        )

    @property
    def has_native(self) -> bool:
        return self._lib is not None or (self._cuda is not None and not self._force_fallback)

    def _matrix_accelerator(self, dtype: np.dtype) -> CudaGemm | TpuGemm | None:
        if self._force_fallback:
            return None
        # The TPU supports FP32 products. FP64 always stays on CUDA or the CPU.
        if dtype == np.float32:
            return self._tpu if self._tpu is not None else self._cuda
        return self._cuda if dtype == np.float64 else None

    @property
    def neon_enabled(self) -> bool:  # convenience
        return self._neon

    @property
    def accelerate_enabled(self) -> bool:
        return self._accelerate

    @property
    def simd_backend(self) -> str:
        return self._simd_backend

    def neumaier_sum(self, x: Float64Array) -> float:
        arr = np.ascontiguousarray(x, dtype=np.float64).ravel()
        if self._lib is not None:
            return float(
                self._lib.fp64_neumaier_sum(
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    arr.size,
                )
            )
        # Pure-Python/NumPy Neumaier fallback for exactness
        s = 0.0
        c = 0.0
        for v in arr.tolist():
            t = s + v
            if abs(s) >= abs(v):
                c += (s - t) + v
            else:
                c += (v - t) + s
            s = t
        return s + c

    def dot_compensated(self, a: Float64Array, b: Float64Array) -> float:
        aa = np.ascontiguousarray(a, dtype=np.float64).ravel()
        bb = np.ascontiguousarray(b, dtype=np.float64).ravel()
        if aa.size != bb.size:
            raise ValueError(f"dot_compensated size mismatch: {aa.size} vs {bb.size}")
        if self._lib is not None:
            return float(
                self._lib.fp64_dot_compensated(
                    aa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    bb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    aa.size,
                )
            )
        return float(np.dot(aa, bb))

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
        aa = np.ascontiguousarray(a, dtype=dtype)
        bb = np.ascontiguousarray(b, dtype=dtype)
        inner_axis = 1 if transpose_b else 0
        if aa.ndim != 2 or bb.ndim != 2 or aa.shape[1] != bb.shape[inner_axis]:
            operation = "gemm_nt" if transpose_b else "gemm"
            raise ValueError(f"Incompatible shapes for {operation}: {aa.shape} and {bb.shape}")
        m, k = aa.shape
        n = bb.shape[1 - inner_axis]
        if out is None:
            out = np.empty((m, n), dtype=dtype)
            accumulate = False
        elif out.dtype != dtype or not out.flags.c_contiguous or not out.flags.writeable:
            raise TypeError(f"out must be writable C-contiguous {dtype}")
        elif out.shape != (m, n):
            raise ValueError(f"out must have shape {(m, n)}, got {out.shape}")

        accelerator = self._matrix_accelerator(dtype)
        if accelerator is not None:
            accelerator.multiply(aa, bb, out, transpose_b=transpose_b, accumulate=accumulate)
        elif self._lib is not None and dtype == np.float64:
            kernel = self._lib.fp64_gemm_nt if transpose_b else self._lib.fp64_gemm
            kernel(
                m,
                n,
                k,
                aa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                bb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                1 if accumulate else 0,
            )
        else:
            rhs = bb.T if transpose_b else bb
            if accumulate:
                out += aa @ rhs
            else:
                np.matmul(aa, rhs, out=out)
        return out

    def int4_dot_nt(self, a: PackedInt4, b: PackedInt4) -> NDArray[np.int32]:
        """Multiply signed INT4 rows with exact INT32 accumulation."""
        width = a.shape[-1]
        if b.shape[-1] != width or a.log_unsigned or b.log_unsigned:
            raise ValueError("INT4 dot products require signed rows of the same width")
        if width > np.iinfo(np.int32).max // 49:
            raise ValueError("INT4 dot product width exceeds the INT32 accumulation range")

        kernel = getattr(self._lib, "int4_dot_nt", None)
        if kernel is None:
            return np.matmul(a.signed_levels(), b.signed_levels().swapaxes(-1, -2), dtype=np.int32)

        batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        m, n = a.shape[-2], b.shape[-2]
        row_bytes = a.codes.shape[-1]
        a_codes = np.ascontiguousarray(np.broadcast_to(a.codes, (*batch, m, row_bytes)))
        b_codes = np.ascontiguousarray(np.broadcast_to(b.codes, (*batch, n, row_bytes)))
        out = np.empty((*batch, m, n), dtype=np.int32)
        kernel(
            out.size // (m * n) if m and n else 0, m, n, row_bytes,
            a_codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out

    def matmul(self, a: np.ndarray, b: np.ndarray, *, dtype: np.dtype | None = None) -> np.ndarray:
        """Offload dense backward and batched attention products in the selected dtype."""
        compute_dtype = np.result_type(a, b) if dtype is None else np.dtype(dtype)
        accelerator = self._matrix_accelerator(compute_dtype)
        # All model batch dimensions match. Let NumPy handle vector and broadcast semantics.
        if (
            accelerator is None or a.ndim < 2 or b.ndim < 2
            or a.shape[:-2] != b.shape[:-2] or a.shape[-1] != b.shape[-2]
        ):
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
        xx = np.ascontiguousarray(x, dtype=np.float64)
        ww = np.ascontiguousarray(weight, dtype=np.float64)
        orig_shape = xx.shape
        dim = orig_shape[-1]
        rows = xx.size // dim
        x2d = xx.reshape(rows, dim)
        out = np.empty_like(x2d)
        inv_rms = np.empty((rows,), dtype=np.float64)
        if self._lib is not None:
            self._lib.fp64_rmsnorm_forward(
                rows,
                dim,
                x2d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ww.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                float(eps),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                inv_rms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        else:
            mean_sq = np.mean(x2d * x2d, axis=-1)
            inv_rms[:] = 1.0 / np.sqrt(mean_sq + eps)
            out[:] = x2d * inv_rms[:, None] * ww[None, :]
        return out.reshape(orig_shape), inv_rms.reshape(orig_shape[:-1])

    def softmax_forward(self, x: Float64Array) -> Float64Array:
        xx = np.ascontiguousarray(x, dtype=np.float64)
        orig_shape = xx.shape
        cols = orig_shape[-1]
        rows = xx.size // cols
        x2d = xx.reshape(rows, cols)
        out = np.empty_like(x2d)
        if self._lib is not None:
            self._lib.fp64_softmax_forward(
                rows,
                cols,
                x2d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        else:
            m = np.max(x2d, axis=-1, keepdims=True)
            e = np.exp(x2d - m)
            out[:] = e / np.sum(e, axis=-1, keepdims=True)
        return out.reshape(orig_shape)

    def swiglu_forward(self, gate: Float64Array, up: Float64Array) -> Float64Array:
        gg = np.ascontiguousarray(gate, dtype=np.float64)
        uu = np.ascontiguousarray(up, dtype=np.float64)
        if gg.shape != uu.shape:
            raise ValueError(f"swiglu shape mismatch: {gg.shape} vs {uu.shape}")
        out = np.empty_like(gg)
        if self._lib is not None:
            self._lib.fp64_swiglu_forward(
                gg.size,
                gg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                uu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        else:
            sig = np.where(gg >= 0.0, 1.0 / (1.0 + np.exp(-gg)), np.exp(gg) / (1.0 + np.exp(gg)))
            out[:] = (gg * sig) * uu
        return out

    def rope_apply(
        self,
        x: Float64Array,
        cos_tab: Float64Array,
        sin_tab: Float64Array,
    ) -> Float64Array:
        """Apply half-split RoPE to x of shape [batch, seq, n_heads, head_dim]."""
        xx = np.ascontiguousarray(x, dtype=np.float64)
        if xx.ndim != 4:
            raise ValueError(f"Expected 4D tensor [B, T, H, D], got {xx.shape}")
        b, t, h, d = xx.shape
        half = d // 2
        cc = np.ascontiguousarray(cos_tab, dtype=np.float64)
        ss = np.ascontiguousarray(sin_tab, dtype=np.float64)
        # Broadcast cos_tab/sin_tab from [T, half] or [B, T, half] to [B*T, half]
        if cc.ndim == 2:
            cc = np.broadcast_to(cc[None, :, :], (b, t, half))
            ss = np.broadcast_to(ss[None, :, :], (b, t, half))
        cc = np.ascontiguousarray(cc, dtype=np.float64).reshape(b * t, half)
        ss = np.ascontiguousarray(ss, dtype=np.float64).reshape(b * t, half)
        out = np.empty_like(xx)
        if self._lib is not None:
            self._lib.fp64_rope_apply(
                b * t,
                h,
                d,
                xx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                cc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ss.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        else:
            x0 = xx[..., :half]
            x1 = xx[..., half:]
            c_b = cc.reshape(b, t, 1, half)
            s_b = ss.reshape(b, t, 1, half)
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
        "cuda_error": st.cuda_error,
        "tpu_device": st.tpu_device,
        "tpu_error": st.tpu_error,
        "int4_cpu_kernel": st.int4_cpu_kernel,
    }
