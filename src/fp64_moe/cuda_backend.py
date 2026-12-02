"""Optional Linux bindings for native FP64 and FP32 cuBLAS matrix products."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import math
import sys
from collections import OrderedDict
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
_WEIGHT_CACHE_MAX_ENTRIES = 64
_WEIGHT_CACHE_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_CUDA_SPLIT_MIN_FLOPS = 1_000_000
_SCALARS = {np.dtype(np.float64): ct.c_double, np.dtype(np.float32): ct.c_float}
_CUDA_VERSIONS = ((13, "13"), (12, "12"), (11, "11.0"))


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


@dataclass
class _WeightCache:
    entries: OrderedDict[tuple[int, tuple[int, ...], np.dtype], tuple[ct.c_void_p, int, finalize | None]] = field(
        default_factory=OrderedDict
    )
    total_bytes: int = 0
    closed: bool = False


def _evict_cached_weight(
    lock: Lock,
    set_device,
    free,
    device: int,
    cache: _WeightCache,
    key: tuple[int, tuple[int, ...], np.dtype],
) -> None:
    with lock:
        if cache.closed:
            return
        entry = cache.entries.pop(key, None)
        if entry is None:
            return
        pointer, nbytes, _ = entry
        cache.total_bytes -= nbytes
        if pointer and set_device(device) == 0:
            free(pointer)


def _clear_weight_cache_unlocked(free, cache: _WeightCache) -> None:
    for pointer, _nbytes, fin in cache.entries.values():
        if fin is not None:
            fin.detach()
        if pointer:
            free(pointer)
    cache.entries.clear()
    cache.total_bytes = 0


def _destroy_handle(
    set_device,
    destroy,
    free,
    device,
    handle,
    scratch: _Scratch,
    weight_cache: _WeightCache | None = None,
):
    if set_device(device) == 0:
        destroy(handle)
        if scratch.pointer:
            pointer = scratch.pointer
            scratch.pointer, scratch.capacity = ct.c_void_p(), 0
            free(pointer)
        if weight_cache is not None:
            weight_cache.closed = True
            _clear_weight_cache_unlocked(free, weight_cache)
    elif weight_cache is not None:
        weight_cache.closed = True
        for _pointer, _nbytes, fin in weight_cache.entries.values():
            if fin is not None:
                fin.detach()
        weight_cache.entries.clear()
        weight_cache.total_bytes = 0


def _load_cuda_runtime() -> tuple[int, ct.CDLL]:
    """Load the first available CUDA runtime shared library across supported major versions."""
    if sys.platform != "linux":
        raise RuntimeError("the CUDA backend requires Linux")
    failures = []
    for major, runtime_version in _CUDA_VERSIONS:
        try:
            return major, _load_cuda_library(f"libcudart.so.{runtime_version}", "cuda_runtime", major)
        except (OSError, AttributeError, RuntimeError) as exc:
            failures.append(f"CUDA {major}: {exc}")
    raise RuntimeError("; ".join(failures))


def cuda_device_count() -> int:
    """Return the number of visible CUDA devices reported by libcudart."""
    _major, runtime = _load_cuda_runtime()
    get_count = _bind(runtime, "cudaGetDeviceCount", [ct.POINTER(ct.c_int)])
    error_string = _bind(runtime, "cudaGetErrorString", [ct.c_int], ct.c_char_p)
    count = ct.c_int(0)
    status = get_count(ct.byref(count))
    if status:
        detail = error_string(status)
        raise RuntimeError(f"cudaGetDeviceCount failed: {detail.decode() if detail else status}")
    return int(count.value)


def parse_cuda_devices(spec: str, *, available_count: int | None = None) -> tuple[int, ...]:
    """Parse a CUDA device specification ('0', '0,1', or 'all') into ordered device indices."""
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("CUDA device specification must not be empty")
    if cleaned.lower() == "all":
        count = cuda_device_count() if available_count is None else available_count
        if count <= 0:
            raise RuntimeError("no CUDA devices available")
        return tuple(range(count))

    devices: list[int] = []
    seen: set[int] = set()
    for token in cleaned.split(","):
        part = token.strip()
        if not part:
            raise ValueError(f"Invalid CUDA device list: {spec!r}")
        index = int(part)
        if not 0 <= index < 2**31:
            raise ValueError("CUDA device index is out of range")
        if index in seen:
            raise ValueError(f"Duplicate CUDA device index {index} in {spec!r}")
        seen.add(index)
        devices.append(index)
    return tuple(devices)


def _validate_multiply_args(
    a: NDArray[np.float32 | np.float64],
    b: NDArray[np.float32 | np.float64],
    out: NDArray[np.float32 | np.float64],
    *,
    transpose_b: bool,
) -> tuple[type, int, int, int, int]:
    """Validate CUDA GEMM array shapes, contiguity, dtypes, and cuBLAS limits."""
    scalar = _SCALARS.get(out.dtype)
    if scalar is None or a.dtype != out.dtype or b.dtype != out.dtype:
        raise TypeError("CUDA matrix products require matching float32 or float64 arrays")
    if a.ndim < 2 or b.ndim < 2 or out.ndim < 2:
        raise ValueError(
            f"CUDA matrix products require >=2D arrays, got a={a.shape}, b={b.shape}, out={out.shape}"
        )
    m, k = a.shape[-2], a.shape[-1]
    expected_b_tail = (out.shape[-1], k) if transpose_b else (k, out.shape[-1])
    if (
        a.shape[:-2] != b.shape[:-2]
        or out.shape[:-2] != a.shape[:-2]
        or b.shape[-2:] != expected_b_tail
        or out.shape[-2] != m
    ):
        raise ValueError(
            f"Incompatible shapes for CUDA matrix product: a={a.shape}, b={b.shape}, out={out.shape}, transpose_b={transpose_b}"
        )
    if not (a.flags.c_contiguous and b.flags.c_contiguous and out.flags.c_contiguous):
        raise ValueError("CUDA matrix products require C-contiguous arrays")
    if not out.flags.writeable:
        raise ValueError("CUDA output array must be writable")
    n = out.shape[-1]
    batches = math.prod(a.shape[:-2])
    if max(m, n, k, batches) > 2**31 - 1:
        raise ValueError("matrix dimensions or batch count exceed cuBLAS's 32-bit limits")
    return scalar, m, n, k, batches


def _partition_range(total: int, parts: int) -> list[tuple[int, int]]:
    """Split [0, total) into balanced contiguous slices across `parts` workers."""
    base, rem = divmod(total, parts)
    ranges: list[tuple[int, int]] = []
    start = 0
    for idx in range(parts):
        step = base + (1 if idx < rem else 0)
        if step > 0:
            ranges.append((start, start + step))
        start += step
    return ranges


def _shutdown_pool(pool: ThreadPoolExecutor | None) -> None:
    if pool is not None:
        pool.shutdown(wait=False)


class CudaGemm:
    def __init__(self, device: int) -> None:
        if sys.platform != "linux":
            raise RuntimeError("the CUDA backend requires Linux")

        self.device = device
        self._lock = Lock()
        failures = []
        # Try CUDA 11 as well as newer runtimes. Kepler GPUs require cuBLAS 11.
        for major, runtime_version in _CUDA_VERSIONS:
            try:
                self._initialize(major, runtime_version)
            except (OSError, AttributeError, RuntimeError) as exc:
                failures.append(f"CUDA {major}: {exc}")
            else:
                self._cleanup = finalize(
                    self, _destroy_handle, self._set_device, self._destroy, self._free,
                    device, self._handle, self._scratch, self._weight_cache,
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
        # The finalizer holds these records without retaining the CudaGemm instance.
        self._scratch = _Scratch()
        self._weight_cache = _WeightCache()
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
                self._set_device, self._destroy, self._free, self.device,
                self._handle, self._scratch, self._weight_cache,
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
        if nbytes > _SCRATCH_CACHE_LIMIT:
            # Allocate a one-shot workspace without evicting the cached scratch buffer.
            pointer = self._allocate(nbytes)
            stack.callback(self._free, pointer)
            return pointer
        if scratch.pointer:
            old_pointer = scratch.pointer
            # Clear pointer/capacity before freeing so an error cannot cause a double-free.
            scratch.pointer, scratch.capacity = ct.c_void_p(), 0
            self._check_cuda(self._free(old_pointer), "cudaFree")
        # Round up to next power of 2 (capped at _SCRATCH_CACHE_LIMIT) to avoid
        # per-step cudaFree/cudaMalloc as sequence length grows during decode.
        alloc_bytes = 1 if nbytes <= 0 else min(1 << (nbytes - 1).bit_length(), _SCRATCH_CACHE_LIMIT)
        pointer = self._allocate(alloc_bytes)
        scratch.pointer, scratch.capacity = pointer, alloc_bytes
        return pointer

    def _upload(self, array: NDArray[np.float32 | np.float64], device_pointer: ct.c_void_p) -> None:
        self._check_cuda(self._copy(device_pointer, array.ctypes.data, array.nbytes, _HOST_TO_DEVICE), "CUDA upload")

    def clear_weight_cache(self) -> None:
        """Free all cached read-only weight buffers on the CUDA device."""
        cache = getattr(self, "_weight_cache", None)
        if cache is None:
            return
        with self._lock:
            self._check_cuda(self._set_device(self.device), "cudaSetDevice")
            _clear_weight_cache_unlocked(self._free, cache)

    def _cached_weight_pointer(self, b: NDArray[np.float32 | np.float64]) -> ct.c_void_p | None:
        """Return a cached device pointer for an immutable weight array, uploading on miss."""
        # Never cache mutable arrays (e.g. training weights updated in-place).
        if b.flags.writeable or b.nbytes <= 0 or b.nbytes > _WEIGHT_CACHE_MAX_BYTES:
            return None
        cache = getattr(self, "_weight_cache", None)
        if cache is None or cache.closed:
            return None
        key = (b.ctypes.data, b.shape, b.dtype)
        entry = cache.entries.get(key)
        if entry is not None:
            cache.entries.move_to_end(key)
            return entry[0]

        while cache.entries and (
            len(cache.entries) >= _WEIGHT_CACHE_MAX_ENTRIES
            or cache.total_bytes + b.nbytes > _WEIGHT_CACHE_MAX_BYTES
        ):
            _, (old_ptr, old_bytes, old_fin) = cache.entries.popitem(last=False)
            if old_fin is not None:
                old_fin.detach()
            cache.total_bytes -= old_bytes
            if old_ptr:
                self._check_cuda(self._free(old_ptr), "cudaFree")

        pointer = self._allocate(b.nbytes)
        try:
            self._upload(b, pointer)
        except BaseException:
            self._free(pointer)
            raise
        fin = finalize(
            b, _evict_cached_weight, self._lock, self._set_device, self._free,
            self.device, cache, key,
        )
        cache.entries[key] = (pointer, b.nbytes, fin)
        cache.total_bytes += b.nbytes
        return pointer

    def multiply(
        self,
        a: NDArray[np.float32 | np.float64],
        b: NDArray[np.float32 | np.float64],
        out: NDArray[np.float32 | np.float64],
        *,
        transpose_b: bool = False,
        accumulate: bool = False,
    ) -> None:
        scalar, m, n, k, batches = _validate_multiply_args(a, b, out, transpose_b=transpose_b)
        if out.dtype == np.float64:
            gemm, gemm_batched, name = self._dgemm, self._dgemm_batched, "cublasDgemm"
        else:
            # The handle's default math mode uses at least the requested FP32 precision.
            gemm, gemm_batched, name = self._sgemm, self._sgemm_batched, "cublasSgemm"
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
            cached_db = self._cached_weight_pointer(b)
            # One device scratch block serves temporary arrays. Keep starts aligned for cuBLAS.
            a_aligned = (a.nbytes + _SCRATCH_ALIGNMENT - 1) // _SCRATCH_ALIGNMENT * _SCRATCH_ALIGNMENT
            if cached_db is not None:
                da = self._workspace(stack, a_aligned + out.nbytes)
                db = cached_db
                dc = ct.c_void_p(da.value + a_aligned)
                self._upload(a, da)
            else:
                c_offset = a_aligned + (b.nbytes + _SCRATCH_ALIGNMENT - 1) // _SCRATCH_ALIGNMENT * _SCRATCH_ALIGNMENT
                da = self._workspace(stack, c_offset + out.nbytes)
                db = ct.c_void_p(da.value + a_aligned)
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


class MultiCudaGemm:
    """Data/batch-parallel cuBLAS dispatcher across multiple CUDA devices."""

    def __init__(
        self,
        workers: Sequence[CudaGemm],
        *,
        split_min_flops: int = DEFAULT_CUDA_SPLIT_MIN_FLOPS,
    ) -> None:
        worker_tuple = tuple(workers)
        if not worker_tuple:
            raise ValueError("MultiCudaGemm requires at least one CUDA device worker")
        if split_min_flops < 0:
            raise ValueError(f"split_min_flops must be non-negative, got {split_min_flops}")
        self.workers: tuple[CudaGemm, ...] = worker_tuple
        self.devices: tuple[int, ...] = tuple(w.device for w in worker_tuple)
        self.device: int = self.devices[0]
        self.split_min_flops: int = split_min_flops
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=len(worker_tuple), thread_name_prefix="fp64-cuda")
            if len(worker_tuple) > 1
            else None
        )
        self._cleanup = finalize(self, _shutdown_pool, self._pool)

    def clear_weight_cache(self) -> None:
        """Free cached read-only weight buffers across all CUDA devices."""
        for worker in self.workers:
            clear_fn = getattr(worker, "clear_weight_cache", None)
            if callable(clear_fn):
                clear_fn()

    def close(self) -> None:
        """Shut down the worker thread pool."""
        pool = self._pool
        if pool is not None:
            self._pool = None
            pool.shutdown(wait=True)

    def _run_shards(
        self,
        shards: Sequence[
            tuple[
                CudaGemm,
                NDArray[np.float32 | np.float64],
                NDArray[np.float32 | np.float64],
                NDArray[np.float32 | np.float64],
            ]
        ],
        *,
        transpose_b: bool,
        accumulate: bool,
    ) -> None:
        assert self._pool is not None
        futures = [
            self._pool.submit(
                worker.multiply,
                a_shard,
                b_shard,
                out_shard,
                transpose_b=transpose_b,
                accumulate=accumulate,
            )
            for worker, a_shard, b_shard, out_shard in shards
        ]
        # Wait for every worker to finish before propagating any failure so no
        # background thread writes into `out` after multiply() returns.
        first_error: BaseException | None = None
        for future in futures:
            try:
                future.result()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def multiply(
        self,
        a: NDArray[np.float32 | np.float64],
        b: NDArray[np.float32 | np.float64],
        out: NDArray[np.float32 | np.float64],
        *,
        transpose_b: bool = False,
        accumulate: bool = False,
    ) -> None:
        _scalar, m, n, k, batches = _validate_multiply_args(a, b, out, transpose_b=transpose_b)
        if not out.size or not k:
            if not accumulate:
                out.fill(0.0)
            return

        total_flops = 2 * batches * m * n * k
        if len(self.workers) == 1 or self._pool is None or total_flops < self.split_min_flops:
            self.workers[0].multiply(a, b, out, transpose_b=transpose_b, accumulate=accumulate)
            return

        # 1. Batched GEMMs split across leading batch dimensions (zero-copy C-contiguous slices).
        if batches > 1:
            active = min(len(self.workers), batches)
            a_flat = a.reshape(batches, m, k)
            b_flat = b.reshape(batches, *b.shape[-2:])
            out_flat = out.reshape(batches, m, n)
            shards = [
                (self.workers[i], a_flat[s:e], b_flat[s:e], out_flat[s:e])
                for i, (s, e) in enumerate(_partition_range(batches, active))
            ]
            self._run_shards(shards, transpose_b=transpose_b, accumulate=accumulate)
            return

        # 2. 2D GEMMs split across output rows M; each device caches the shared read-only B.
        if m >= 2:
            active = min(len(self.workers), m)
            shards = [
                (self.workers[i], a[s:e], b, out[s:e])
                for i, (s, e) in enumerate(_partition_range(m, active))
            ]
            self._run_shards(shards, transpose_b=transpose_b, accumulate=accumulate)
            return

        # 3. Single-row linear projections (m == 1, transpose_b=True) split across output cols N.
        if n >= 2 and transpose_b:
            active = min(len(self.workers), n)
            shards = [
                (self.workers[i], a, b[s:e], out[:, s:e])
                for i, (s, e) in enumerate(_partition_range(n, active))
            ]
            self._run_shards(shards, transpose_b=True, accumulate=accumulate)
            return

        self.workers[0].multiply(a, b, out, transpose_b=transpose_b, accumulate=accumulate)
