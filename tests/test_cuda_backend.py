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
