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

Float64Array = NDArray[np.float64]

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


class _FP64NativeBackend:
    """Native CPU and optional CUDA FP64 kernels with NumPy fallback."""

    def __init__(self) -> None:
        self._lib: ctypes.CDLL | None = None
        self._avx2_fma: bool = False
        self._neon: bool = False
        self._accelerate: bool = False
        self._simd_backend: str = "scalar"
        self._cuda: CudaGemm | None = None
        self._cuda_error: str | None = None
        self._force_fallback: bool = os.environ.get("FP64_MOE_DISABLE_NATIVE", "0") == "1"
        self._load()
        self._load_cuda()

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
        )

    @property
    def has_native(self) -> bool:
        return self._lib is not None or (self._cuda is not None and not self._force_fallback)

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
        a: Float64Array,
        b: Float64Array,
        out: Float64Array | None = None,
        accumulate: bool = False,
    ) -> Float64Array:
        """Compute A[M, K] @ B[N, K]^T -> C[M, N]."""
        return self._gemm(a, b, out, accumulate, transpose_b=True)

    def _gemm(
        self,
        a: Float64Array,
        b: Float64Array,
        out: Float64Array | None,
        accumulate: bool,
        *,
        transpose_b: bool,
    ) -> Float64Array:
        aa = np.ascontiguousarray(a, dtype=np.float64)
        bb = np.ascontiguousarray(b, dtype=np.float64)
        inner_axis = 1 if transpose_b else 0
        if aa.ndim != 2 or bb.ndim != 2 or aa.shape[1] != bb.shape[inner_axis]:
            operation = "gemm_nt" if transpose_b else "gemm"
            raise ValueError(f"Incompatible shapes for {operation}: {aa.shape} and {bb.shape}")
        m, k = aa.shape
        n = bb.shape[1 - inner_axis]
        if out is None:
            out = np.empty((m, n), dtype=np.float64)
            accumulate = False
        elif out.dtype != np.float64 or not out.flags.c_contiguous or not out.flags.writeable:
            raise TypeError("out must be writable C-contiguous float64")
        elif out.shape != (m, n):
            raise ValueError(f"out must have shape {(m, n)}, got {out.shape}")

        if self._cuda is not None and not self._force_fallback:
            self._cuda.multiply(aa, bb, out, transpose_b=transpose_b, accumulate=accumulate)
        elif self._lib is not None:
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

    def matmul(self, a: Float64Array, b: Float64Array) -> Float64Array:
        """Offload dense backward and batched attention products when CUDA is active."""
        # All model batch dimensions match. Let NumPy handle vector and broadcast semantics.
        if (
            self._cuda is None or self._force_fallback or a.ndim < 2 or b.ndim < 2
            or a.shape[:-2] != b.shape[:-2] or a.shape[-1] != b.shape[-2]
        ):
            return np.matmul(a, b)
        aa = np.ascontiguousarray(a, dtype=np.float64)
        bb = np.ascontiguousarray(b, dtype=np.float64)
        out = np.empty((*aa.shape[:-1], bb.shape[-1]), dtype=np.float64)
        self._cuda.multiply(aa, bb, out)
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
    }
