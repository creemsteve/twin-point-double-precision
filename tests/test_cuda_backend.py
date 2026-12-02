from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from fp64_moe import BACKEND
from fp64_moe import backend, cuda_backend


@pytest.mark.parametrize(("major", "wheel_dir"), [(12, "cublas"), (13, "cu13")])
def test_load_cuda_library_from_nvidia_wheel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, major: int, wheel_dir: str,
) -> None:
    library_dir = tmp_path / "nvidia" / wheel_dir / "lib"
    library_dir.mkdir(parents=True)
    name = f"libcublas.so.{major}"
    dependency = f"libcublasLt.so.{major}"
    for filename in (name, dependency):
        (library_dir / filename).touch()
    monkeypatch.syspath_prepend(str(tmp_path))

    # Simulate a notebook where the loader can only see wheel libraries by absolute path.
    loads = []

    def load(path: str) -> str:
        if path not in {str(library_dir / name), str(library_dir / dependency)}:
            raise OSError(f"Unable to load {path}")
        loads.append(path)
        return path

    monkeypatch.setattr(cuda_backend.ct, "CDLL", load)
    assert cuda_backend._load_cuda_library(name, "cublas", major, dependencies=(dependency,)) == str(
        library_dir / name
    )
    assert loads == [str(library_dir / dependency), str(library_dir / name)]


def test_unavailable_cuda_reports_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(device: int) -> None:
        raise RuntimeError(f"device {device} unavailable")

    monkeypatch.setenv("FP64_MOE_CUDA_DEVICE", "2")
    monkeypatch.delenv("FP64_MOE_CUDA_DEVICES", raising=False)
    monkeypatch.delenv("FP64_MOE_DISABLE_NATIVE", raising=False)
    monkeypatch.setattr(backend, "CudaGemm", unavailable)
    with pytest.warns(RuntimeWarning, match="device 2 unavailable"):
        selected = backend._FP64NativeBackend()
    assert selected.status().cuda_device is None
    assert "device 2 unavailable" in (selected.status().cuda_error or "")


@pytest.mark.skipif(
    "FP64_MOE_CUDA_DEVICE" not in os.environ or os.environ.get("FP64_MOE_DISABLE_NATIVE") == "1",
    reason="set FP64_MOE_CUDA_DEVICE to run against an NVIDIA GPU",
)
@pytest.mark.parametrize(("dtype", "tolerance"), [(np.float64, 1e-13), (np.float32, 2e-6)])
def test_cuda_matrix_products(dtype: type, tolerance: float) -> None:
    status = BACKEND.status()
    assert status.cuda_device == int(os.environ["FP64_MOE_CUDA_DEVICE"]), status.cuda_error

    # Nonaligned sizes and sliced arrays exercise real leading dimensions and contiguous copies.
    rng = np.random.default_rng(29)
    a = rng.normal(size=(3, 14)).astype(dtype)[:, ::2]
    b = rng.normal(size=(7, 5)).astype(dtype)
    c = a @ b
    result = BACKEND.matmul(a, b)
    assert result.dtype == dtype
    np.testing.assert_allclose(result, c, rtol=tolerance, atol=tolerance)
    out = np.ones_like(c)
    assert BACKEND.gemm_nt(a, b.T, out=out, accumulate=True, dtype=np.dtype(dtype)) is out
    np.testing.assert_allclose(out, c + 1.0, rtol=tolerance, atol=tolerance)
    if dtype == np.float64:
        out.fill(1)
        assert BACKEND.gemm(a, b, out=out, accumulate=True) is out
        np.testing.assert_allclose(out, c + 1.0, rtol=tolerance, atol=tolerance)

    batch_a = rng.normal(size=(2, 3, 7, 5)).astype(dtype).swapaxes(-1, -2)
    batch_b = rng.normal(size=(2, 3, 7, 11)).astype(dtype)
    result = BACKEND.matmul(batch_a, batch_b)
    assert result.dtype == dtype
    np.testing.assert_allclose(result, batch_a @ batch_b, rtol=tolerance, atol=tolerance)
    np.testing.assert_array_equal(BACKEND.matmul(a[:, :0], b[:0]), np.zeros_like(c))

    BACKEND.set_force_fallback(True)
    try:
        assert BACKEND.status().cuda_device is None
        np.testing.assert_allclose(BACKEND.matmul(batch_a, batch_b), result, rtol=tolerance, atol=tolerance)
    finally:
        BACKEND.set_force_fallback(False)
    assert BACKEND.status().cuda_device == status.cuda_device


def test_cuda_multiply_validation_and_min_flops_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple[int, ...], tuple[int, ...], bool]] = []

    class FakeCuda:
        device = 0

        def multiply(self, a, b, out, *, transpose_b=False, accumulate=False):
            calls.append((a.shape, b.shape, transpose_b))
            rhs = b.swapaxes(-1, -2) if transpose_b else b
            prod = a @ rhs
            if accumulate:
                out += prod
            else:
                out[...] = prod

    monkeypatch.setenv("FP64_MOE_CUDA_DEVICE", "0")
    monkeypatch.setenv("FP64_MOE_CUDA_MIN_FLOPS", "1000")
    monkeypatch.delenv("FP64_MOE_DISABLE_NATIVE", raising=False)
    monkeypatch.setattr(backend, "CudaGemm", lambda _dev: FakeCuda())
    selected = backend._FP64NativeBackend()

    # 2 * 1 * 4 * 8 = 64 FLOPs < 1000 -> stays on CPU
    a_small = np.ones((1, 8), dtype=np.float64)
    b_small = np.ones((4, 8), dtype=np.float64)
    selected.gemm_nt(a_small, b_small)
    assert calls == []

    # 2 * 10 * 10 * 10 = 2000 FLOPs >= 1000 -> dispatches to CUDA
    a_large = np.ones((10, 10), dtype=np.float64)
    b_large = np.ones((10, 10), dtype=np.float64)
    selected.gemm_nt(a_large, b_large)
    assert calls == [((10, 10), (10, 10), True)]

    # Direct CudaGemm.multiply validation checks (no real CUDA runtime needed).
    fake_self = object.__new__(cuda_backend.CudaGemm)
    a = np.ones((2, 3), dtype=np.float64)
    b = np.ones((3, 4), dtype=np.float64)
    out = np.empty((2, 4), dtype=np.float64)

    with pytest.raises(ValueError, match="C-contiguous"):
        cuda_backend.CudaGemm.multiply(fake_self, a[:, ::2], b[:2, :], out)
    ro_out = out.copy()
    ro_out.setflags(write=False)
    with pytest.raises(ValueError, match="writable"):
        cuda_backend.CudaGemm.multiply(fake_self, a, b, ro_out)
    with pytest.raises(ValueError, match="Incompatible shapes"):
        cuda_backend.CudaGemm.multiply(fake_self, a, np.ones((4, 4), dtype=np.float64), out)


def test_cuda_workspace_preserves_cache_on_oversized_and_clears_pointer() -> None:
    from contextlib import ExitStack
    import ctypes as ct

    freed: list[int] = []
    next_ptr = 100

    fake = object.__new__(cuda_backend.CudaGemm)
    fake._scratch = cuda_backend._Scratch()

    def fake_allocate(nbytes: int) -> ct.c_void_p:
        nonlocal next_ptr
        next_ptr += 1
        return ct.c_void_p(next_ptr)

    def fake_free(ptr: ct.c_void_p) -> int:
        freed.append(ptr.value)
        return 0

    fake._allocate = fake_allocate
    fake._free = fake_free
    fake._check_cuda = lambda status, op: None

    # Cache a small workspace, then request an oversized one: cache must remain intact.
    with ExitStack() as stack:
        p1 = fake._workspace(stack, 1024)
        assert fake._scratch.pointer.value == p1.value
        assert fake._scratch.capacity == 1024

    # Geometric growth: 1025 rounds up to 2048 so 1500 reuses without realloc.
    with ExitStack() as stack:
        p2 = fake._workspace(stack, 1025)
        assert fake._scratch.capacity == 2048
        p3 = fake._workspace(stack, 1500)
        assert p3.value == p2.value

    with ExitStack() as stack:
        p_big = fake._workspace(stack, cuda_backend._SCRATCH_CACHE_LIMIT + 1024)
        assert p_big.value != p2.value
        assert fake._scratch.pointer.value == p2.value
        assert fake._scratch.capacity == 2048
    assert freed == [p1.value, p_big.value]

    # _destroy_handle must clear scratch.pointer so a second call cannot double-free.
    destroyed = []
    cuda_backend._destroy_handle(
        lambda _dev: 0,
        lambda h: destroyed.append(h),
        fake_free,
        0,
        "handle",
        fake._scratch,
    )
    cuda_backend._destroy_handle(
        lambda _dev: 0,
        lambda h: destroyed.append(h),
        fake_free,
        0,
        "handle",
        fake._scratch,
    )
    assert fake._scratch.pointer.value is None
    assert fake._scratch.capacity == 0
    assert freed == [p1.value, p_big.value, p2.value]


def test_cuda_weight_cache_readonly_reuse_and_eviction(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes as ct
    import gc
    from threading import Lock

    uploads: list[int] = []
    freed: list[int] = []
    next_ptr = 1000

    fake = object.__new__(cuda_backend.CudaGemm)
    fake.device = 0
    fake._lock = Lock()
    fake._handle = ct.c_void_p(1)
    fake._scratch = cuda_backend._Scratch()
    fake._weight_cache = cuda_backend._WeightCache()

    def fake_allocate(nbytes: int) -> ct.c_void_p:
        nonlocal next_ptr
        next_ptr += 1
        return ct.c_void_p(next_ptr)

    def fake_free(ptr: ct.c_void_p) -> int:
        freed.append(ptr.value)
        return 0

    def fake_upload(arr, ptr: ct.c_void_p) -> None:
        uploads.append(arr.ctypes.data)

    fake._allocate = fake_allocate
    fake._free = fake_free
    fake._set_device = lambda _dev: 0
    fake._check_cuda = lambda _status, _op: None
    fake._check_blas = lambda _status, _op: None
    fake._upload = fake_upload
    fake._copy = lambda *_args: 0
    fake._dgemm = lambda *_args: 0
    fake._dgemm_batched = lambda *_args: 0

    a = np.ones((2, 3), dtype=np.float64)
    out = np.empty((2, 4), dtype=np.float64)

    # Mutable weight array must never be cached.
    w_mut = np.ones((3, 4), dtype=np.float64)
    cuda_backend.CudaGemm.multiply(fake, a, w_mut, out)
    cuda_backend.CudaGemm.multiply(fake, a, w_mut, out)
    assert len(fake._weight_cache.entries) == 0
    assert uploads.count(w_mut.ctypes.data) == 2

    # Read-only weight array is uploaded once and reused on subsequent calls.
    w_ro = np.ones((3, 4), dtype=np.float64)
    w_ro.setflags(write=False)
    cuda_backend.CudaGemm.multiply(fake, a, w_ro, out)
    cuda_backend.CudaGemm.multiply(fake, a, w_ro, out)
    assert len(fake._weight_cache.entries) == 1
    assert uploads.count(w_ro.ctypes.data) == 1

    # LRU eviction when max entries is reached.
    monkeypatch.setattr(cuda_backend, "_WEIGHT_CACHE_MAX_ENTRIES", 2)
    w_ro2 = np.ones((3, 4), dtype=np.float64)
    w_ro2.setflags(write=False)
    w_ro3 = np.ones((3, 4), dtype=np.float64)
    w_ro3.setflags(write=False)
    cuda_backend.CudaGemm.multiply(fake, a, w_ro2, out)
    # Touch w_ro so w_ro2 becomes the LRU entry.
    cuda_backend.CudaGemm.multiply(fake, a, w_ro, out)
    cuda_backend.CudaGemm.multiply(fake, a, w_ro3, out)
    assert len(fake._weight_cache.entries) == 2
    assert (w_ro2.ctypes.data, w_ro2.shape, w_ro2.dtype) not in fake._weight_cache.entries
    assert len(freed) == 1

    # GC of a cached read-only weight evicts its device pointer via finalizer.
    del w_ro3
    gc.collect()
    assert len(fake._weight_cache.entries) == 1
    assert len(freed) == 2

    # Explicit clear_weight_cache frees remaining cached device pointers.
    fake.clear_weight_cache()
    assert len(fake._weight_cache.entries) == 0
    assert fake._weight_cache.total_bytes == 0
    assert len(freed) == 3


def test_parse_cuda_devices() -> None:
    assert cuda_backend.parse_cuda_devices("0") == (0,)
    assert cuda_backend.parse_cuda_devices("0, 2, 1") == (0, 2, 1)
    assert cuda_backend.parse_cuda_devices("all", available_count=4) == (0, 1, 2, 3)

    for bad in ("", "   ", "0,", "-1", "0,0", "abc"):
        with pytest.raises(ValueError):
            cuda_backend.parse_cuda_devices(bad)
    with pytest.raises(RuntimeError, match="no CUDA devices"):
        cuda_backend.parse_cuda_devices("all", available_count=0)


def test_multi_cuda_gemm_splits_batches_rows_and_cols_correctly() -> None:
    class FakeWorker:
        def __init__(self, device: int) -> None:
            self.device = device
            self.calls: list[tuple[tuple[int, ...], tuple[int, ...], bool, bool]] = []
            self.cleared = 0

        def clear_weight_cache(self) -> None:
            self.cleared += 1

        def multiply(self, a, b, out, *, transpose_b=False, accumulate=False) -> None:
            self.calls.append((a.shape, b.shape, transpose_b, accumulate))
            rhs = b.swapaxes(-1, -2) if transpose_b else b
            prod = a @ rhs
            if accumulate:
                out += prod
            else:
                out[...] = prod

    workers = [FakeWorker(0), FakeWorker(1), FakeWorker(2)]
    multi = cuda_backend.MultiCudaGemm(workers, split_min_flops=100)
    try:
        assert multi.device == 0
        assert multi.devices == (0, 1, 2)

        rng = np.random.default_rng(7)

        # 1. Below split_min_flops -> runs on primary worker 0 only.
        a_tiny = np.ones((2, 2), dtype=np.float64)
        b_tiny = np.ones((2, 2), dtype=np.float64)
        out_tiny = np.empty((2, 2), dtype=np.float64)
        multi.multiply(a_tiny, b_tiny, out_tiny)
        np.testing.assert_allclose(out_tiny, a_tiny @ b_tiny)
        assert len(workers[0].calls) == 1
        assert len(workers[1].calls) == 0

        # 2. Batched GEMM splits across batch dimensions concurrently.
        for w in workers:
            w.calls.clear()
        ba = rng.normal(size=(2, 4, 5, 6)).astype(np.float64)
        bb = rng.normal(size=(2, 4, 7, 6)).astype(np.float64)
        bout = np.full((2, 4, 5, 7), 1.5, dtype=np.float64)
        multi.multiply(ba, bb, bout, transpose_b=True, accumulate=True)
        np.testing.assert_allclose(bout, 1.5 + (ba @ bb.swapaxes(-1, -2)), rtol=1e-13, atol=1e-13)
        assert all(len(w.calls) == 1 for w in workers)
        assert sum(w.calls[0][0][0] for w in workers) == 8

        # 3. 2D GEMM splits along rows M and shares read-only B across workers.
        for w in workers:
            w.calls.clear()
        a2 = rng.normal(size=(10, 8)).astype(np.float32)
        b2 = rng.normal(size=(8, 9)).astype(np.float32)
        b2.setflags(write=False)
        out2 = np.empty((10, 9), dtype=np.float32)
        multi.multiply(a2, b2, out2)
        np.testing.assert_allclose(out2, a2 @ b2, rtol=1e-5, atol=1e-5)
        assert [w.calls[0][0][0] for w in workers] == [4, 3, 3]

        # 4. Single-row transpose_b=True splits along output columns N.
        for w in workers:
            w.calls.clear()
        a1 = rng.normal(size=(1, 16)).astype(np.float64)
        b1 = rng.normal(size=(9, 16)).astype(np.float64)
        out1 = np.empty((1, 9), dtype=np.float64)
        multi.multiply(a1, b1, out1, transpose_b=True)
        np.testing.assert_allclose(out1, a1 @ b1.T, rtol=1e-13, atol=1e-13)
        assert [w.calls[0][1][0] for w in workers] == [3, 3, 3]

        multi.clear_weight_cache()
        assert [w.cleared for w in workers] == [1, 1, 1]
    finally:
        multi.close()


def test_multi_cuda_gemm_propagates_worker_errors() -> None:
    class FailingWorker:
        def __init__(self, device: int, fail: bool) -> None:
            self.device = device
            self.fail = fail

        def multiply(self, a, b, out, *, transpose_b=False, accumulate=False) -> None:
            if self.fail:
                raise RuntimeError(f"boom on device {self.device}")
            out[...] = a @ b

    multi = cuda_backend.MultiCudaGemm([FailingWorker(0, False), FailingWorker(1, True)], split_min_flops=0)
    try:
        out = np.empty((4, 4), dtype=np.float64)
        with pytest.raises(RuntimeError, match="boom on device 1"):
            multi.multiply(np.ones((4, 4)), np.ones((4, 4)), out)
    finally:
        multi.close()


def test_backend_loads_multi_cuda_devices_and_cleans_up_partial_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleared: list[int] = []

    class FakeCuda:
        def __init__(self, device: int) -> None:
            self.device = device

        def clear_weight_cache(self) -> None:
            cleared.append(self.device)

        def multiply(self, a, b, out, *, transpose_b=False, accumulate=False) -> None:
            rhs = b.swapaxes(-1, -2) if transpose_b else b
            prod = a @ rhs
            if accumulate:
                out += prod
            else:
                out[...] = prod

    monkeypatch.delenv("FP64_MOE_DISABLE_NATIVE", raising=False)
    monkeypatch.setenv("FP64_MOE_CUDA_DEVICES", "0,2")
    monkeypatch.setenv("FP64_MOE_CUDA_SPLIT_MIN_FLOPS", "0")
    monkeypatch.setattr(backend, "CudaGemm", FakeCuda)
    selected = backend._FP64NativeBackend()
    try:
        st = selected.status()
        assert st.cuda_device == 0
        assert st.cuda_devices == (0, 2)
        assert isinstance(selected._cuda, cuda_backend.MultiCudaGemm)
        a = np.ones((4, 4), dtype=np.float64)
        b = np.ones((4, 4), dtype=np.float64)
        np.testing.assert_allclose(selected.gemm(a, b), a @ b)
    finally:
        if isinstance(selected._cuda, cuda_backend.MultiCudaGemm):
            selected._cuda.close()

    # Partial failure on second device cleans up already-initialized worker(s) and warns.
    def fail_on_second(device: int):
        if device == 2:
            raise RuntimeError("device 2 init failed")
        return FakeCuda(device)

    monkeypatch.setattr(backend, "CudaGemm", fail_on_second)
    with pytest.warns(RuntimeWarning, match="device 2 init failed"):
        failed = backend._FP64NativeBackend()
    assert cleared == [0]
    assert failed.status().cuda_device is None
    assert failed.status().cuda_devices == ()
    assert "device 2 init failed" in (failed.status().cuda_error or "")


def test_cli_cuda_devices_reloads_backend(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import json
    import sys
    from fp64_moe import cli

    class FakeCuda:
        def __init__(self, device: int) -> None:
            self.device = device

        def clear_weight_cache(self) -> None:
            pass

    monkeypatch.setattr(backend, "CudaGemm", FakeCuda)
    monkeypatch.setenv("FP64_MOE_CUDA_DEVICES", "")
    monkeypatch.setattr(sys, "argv", ["fp64-moe", "info", "--cuda-devices", "1,3"])
    try:
        cli.main()
        payload = json.loads(capsys.readouterr().out)
        assert payload["backend"]["cuda_device"] == 1
        assert payload["backend"]["cuda_devices"] == [1, 3]
    finally:
        monkeypatch.delenv("FP64_MOE_CUDA_DEVICES", raising=False)
        BACKEND.reload()


@pytest.mark.skipif(
    "FP64_MOE_CUDA_DEVICES" not in os.environ or os.environ.get("FP64_MOE_DISABLE_NATIVE") == "1",
    reason="set FP64_MOE_CUDA_DEVICES=0,1 (or 'all') to run multi-GPU hardware test",
)
def test_multi_gpu_cuda_hardware_matrix_products() -> None:
    status = BACKEND.status()
    assert len(status.cuda_devices) >= 2, f"Expected >=2 CUDA devices, got {status.cuda_devices}: {status.cuda_error}"
    rng = np.random.default_rng(17)
    a = rng.normal(size=(128, 64)).astype(np.float64)
    b = rng.normal(size=(96, 64)).astype(np.float64)
    b.setflags(write=False)
    out = BACKEND.gemm_nt(a, b)
    np.testing.assert_allclose(out, a @ b.T, rtol=1e-12, atol=1e-12)
