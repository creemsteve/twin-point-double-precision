"""Optional Linux bindings for native FP64 and FP32 cuBLAS matrix products."""

from __future__ import annotations

import ctypes as ct
import math
import sys
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from weakref import finalize

import numpy as np
from numpy.typing import NDArray

_HOST_TO_DEVICE = 1
_DEVICE_TO_HOST = 2
_OP_N = 0
_OP_T = 1
_SCRATCH_ALIGNMENT = 256
_SCRATCH_CACHE_LIMIT = 64 * 1024 * 1024
_SCALARS = {np.dtype(np.float64): ct.c_double, np.dtype(np.float32): ct.c_float}


def _load_cuda_library(
    name: str, component: str, major: int, *, dependencies: tuple[str, ...] = (),
) -> ct.CDLL:
    try:
        return ct.CDLL(name)
    except OSError as exc:
        last_error = exc

    # A running notebook cannot update the dynamic loader's search path with
    # os.environ. Try the toolkit and NVIDIA wheel locations by absolute path.
    directories = [Path("/usr/local/cuda/lib64")]
    for entry in map(Path, sys.path):
        if entry.is_absolute():
            directories.extend((entry / f"nvidia/cu{major}/lib", entry / f"nvidia/{component}/lib"))
    for directory in directories:
        path = directory / name
        if not path.is_file():
            continue
        try:
            # Load siblings that may be outside the loader's search path as well.
            for dependency in dependencies:
                sibling = directory / dependency
                if sibling.is_file():
                    ct.CDLL(str(sibling))
            return ct.CDLL(str(path))
        except OSError as exc:
            last_error = exc
    raise last_error


def _bind(library, name, argtypes, restype=ct.c_int):
    function = getattr(library, name)
    function.argtypes = argtypes
    function.restype = restype
    return function


@dataclass
class _Scratch:
    pointer: ct.c_void_p = field(default_factory=ct.c_void_p)
    capacity: int = 0


def _destroy_handle(set_device, destroy, free, device, handle, scratch: _Scratch):
    if set_device(device) == 0:
        destroy(handle)
        if scratch.pointer:
            free(scratch.pointer)


class CudaGemm:
    def __init__(self, device: int) -> None:
        if sys.platform != "linux":
            raise RuntimeError("the CUDA backend requires Linux")

        self.device = device
        self._lock = Lock()
        failures = []
        # Try CUDA 11 as well as newer runtimes. Kepler GPUs require cuBLAS 11.
        for major, runtime_version in ((13, "13"), (12, "12"), (11, "11.0")):
            try:
                self._initialize(major, runtime_version)
            except (OSError, AttributeError, RuntimeError) as exc:
                failures.append(f"CUDA {major}: {exc}")
            else:
                self._cleanup = finalize(
                    self, _destroy_handle, self._set_device, self._destroy, self._free,
                    device, self._handle, self._scratch,
                )
                return
        raise RuntimeError("; ".join(failures))

    def _initialize(self, major: int, runtime_version: str) -> None:
        runtime = _load_cuda_library(f"libcudart.so.{runtime_version}", "cuda_runtime", major)
        blas = _load_cuda_library(
            f"libcublas.so.{major}", "cublas", major,
            dependencies=(f"libnvJitLink.so.{major}", f"libcublasLt.so.{major}"),
        )
        pointer, integer = ct.c_void_p, ct.c_int
        self._set_device = _bind(runtime, "cudaSetDevice", [integer])
        self._error_string = _bind(runtime, "cudaGetErrorString", [integer], ct.c_char_p)
        self._malloc = _bind(runtime, "cudaMalloc", [ct.POINTER(pointer), ct.c_size_t])
        self._free = _bind(runtime, "cudaFree", [pointer])
        self._copy = _bind(runtime, "cudaMemcpy", [pointer, pointer, ct.c_size_t, integer])
        create = _bind(blas, "cublasCreate_v2", [ct.POINTER(pointer)])
        self._destroy = _bind(blas, "cublasDestroy_v2", [pointer])
        self._dgemm = _bind(blas, "cublasDgemm_v2", self._gemm_signature(ct.c_double))
        self._dgemm_batched = _bind(blas, "cublasDgemmStridedBatched", self._gemm_signature(ct.c_double, batched=True))
        self._sgemm = _bind(blas, "cublasSgemm_v2", self._gemm_signature(ct.c_float))
        self._sgemm_batched = _bind(blas, "cublasSgemmStridedBatched", self._gemm_signature(ct.c_float, batched=True))
        self._check_cuda(self._set_device(self.device), "cudaSetDevice")
        self._handle = pointer()
        self._check_blas(create(ct.byref(self._handle)), "cublasCreate")
        # The finalizer holds this record without retaining the CudaGemm instance.
        self._scratch = _Scratch()
        try:
            # A handle alone does not prove that this cuBLAS version has a kernel for the device.
            for dtype in _SCALARS:
                unit = np.ones((1, 1), dtype=dtype)
                result = np.empty_like(unit)
                self.multiply(unit, unit, result)
                if result.item() != 1.0:
                    raise RuntimeError(f"cuBLAS {dtype} matrix product failed validation")
        except BaseException:
            _destroy_handle(
                self._set_device, self._destroy, self._free, self.device, self._handle, self._scratch
            )
            raise

    @staticmethod
    def _gemm_signature(scalar_type, *, batched: bool = False):
        pointer, integer = ct.c_void_p, ct.c_int
        scalar = ct.POINTER(scalar_type)
        dimensions = [pointer, integer, integer, integer, integer, integer, scalar]
        # Strided cuBLAS calls add a stride to each matrix and end with the batch count.
        matrix = [pointer, integer, ct.c_longlong] if batched else [pointer, integer]
        return dimensions + matrix + matrix + [scalar] + matrix + ([integer] if batched else [])

    def _check_cuda(self, status: int, operation: str) -> None:
        if status:
            detail = self._error_string(status)
            raise RuntimeError(f"{operation} failed: {detail.decode() if detail else status}")

    @staticmethod
    def _check_blas(status: int, operation: str) -> None:
        if status:
            raise RuntimeError(f"{operation} failed with cuBLAS status {status}")

    def _allocate(self, nbytes: int) -> ct.c_void_p:
        pointer = ct.c_void_p()
        self._check_cuda(self._malloc(ct.byref(pointer), nbytes), "cudaMalloc")
        return pointer

    def _workspace(self, stack: ExitStack, nbytes: int) -> ct.c_void_p:
        scratch = self._scratch
        if nbytes <= scratch.capacity:
            return scratch.pointer
        if scratch.pointer:
            self._check_cuda(self._free(scratch.pointer), "cudaFree")
            scratch.pointer, scratch.capacity = ct.c_void_p(), 0
        pointer = self._allocate(nbytes)
        if nbytes > _SCRATCH_CACHE_LIMIT:
            stack.callback(self._free, pointer)
        else:
            scratch.pointer, scratch.capacity = pointer, nbytes
        return pointer

    def _upload(self, array: NDArray[np.float32 | np.float64], device_pointer: ct.c_void_p) -> None:
        self._check_cuda(self._copy(device_pointer, array.ctypes.data, array.nbytes, _HOST_TO_DEVICE), "CUDA upload")

    def multiply(
        self,
        a: NDArray[np.float32 | np.float64],
        b: NDArray[np.float32 | np.float64],
        out: NDArray[np.float32 | np.float64],
        *,
        transpose_b: bool = False,
        accumulate: bool = False,
    ) -> None:
        scalar = _SCALARS.get(out.dtype)
        if scalar is None or a.dtype != out.dtype or b.dtype != out.dtype:
            raise TypeError("CUDA matrix products require matching float32 or float64 arrays")
        if out.dtype == np.float64:
            gemm, gemm_batched, name = self._dgemm, self._dgemm_batched, "cublasDgemm"
        else:
            # The handle's default math mode uses at least the requested FP32 precision.
            gemm, gemm_batched, name = self._sgemm, self._sgemm_batched, "cublasSgemm"
        m, k = a.shape[-2:]
        n = out.shape[-1]
        batches = math.prod(a.shape[:-2])
        if max(m, n, k, batches) > 2**31 - 1:
            raise ValueError("matrix dimensions or batch count exceed cuBLAS's 32-bit limits")
        if not out.size or not k:
            if not accumulate:
                out.fill(0.0)
            return

        # The host arrays are row-major. cuBLAS sees their transposes, so calculate C^T = B^T A^T.
        alpha, beta = scalar(1.0), scalar(float(accumulate))
        args = (self._handle, _OP_T if transpose_b else _OP_N, _OP_N, n, m, k, ct.byref(alpha))
        ldb = k if transpose_b else n
        # CUDA's current device is per-thread. Serialize calls sharing this handle and its stream.
        with self._lock, ExitStack() as stack:
            self._check_cuda(self._set_device(self.device), "cudaSetDevice")
            # One device block serves all three arrays. Keep the starts aligned for cuBLAS
            # and reuse the block after the synchronous download completes.
            b_offset = (a.nbytes + _SCRATCH_ALIGNMENT - 1) // _SCRATCH_ALIGNMENT * _SCRATCH_ALIGNMENT
            c_offset = b_offset + (b.nbytes + _SCRATCH_ALIGNMENT - 1) // _SCRATCH_ALIGNMENT * _SCRATCH_ALIGNMENT
            da = self._workspace(stack, c_offset + out.nbytes)
            db = ct.c_void_p(da.value + b_offset)
            dc = ct.c_void_p(da.value + c_offset)
            self._upload(a, da)
            self._upload(b, db)
            if accumulate:
                self._upload(out, dc)

            if batches == 1:
                status = gemm(*args, db, ldb, da, k, ct.byref(beta), dc, n)
                self._check_blas(status, name)
            else:
                status = gemm_batched(
                    *args, db, ldb, n * k, da, k, m * k, ct.byref(beta), dc, n, m * n, batches
                )
                self._check_blas(status, f"{name}StridedBatched")
            # Device-to-host cudaMemcpy synchronizes before NumPy reads the result.
            self._check_cuda(self._copy(out.ctypes.data, dc, out.nbytes, _DEVICE_TO_HOST), "CUDA download")
