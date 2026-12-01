from __future__ import annotations

import os

import numpy as np
import pytest

from fp64_moe import BACKEND
from fp64_moe import backend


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
def test_cuda_fp64_matrix_products() -> None:
    status = BACKEND.status()
    assert status.cuda_device == int(os.environ["FP64_MOE_CUDA_DEVICE"]), status.cuda_error

    # Nonaligned sizes and sliced arrays exercise real leading dimensions and contiguous copies.
    rng = np.random.default_rng(29)
    a = rng.normal(size=(3, 14))[:, ::2]
    b = rng.normal(size=(7, 5))
    c = a @ b
    result = BACKEND.gemm(a, b)
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, c, rtol=1e-13, atol=1e-13)
    for gemm, rhs in ((BACKEND.gemm, b), (BACKEND.gemm_nt, b.T)):
        out = np.ones_like(c)
        assert gemm(a, rhs, out=out, accumulate=True) is out
        np.testing.assert_allclose(out, c + 1.0, rtol=1e-13, atol=1e-13)

    batch_a = rng.normal(size=(2, 3, 7, 5)).swapaxes(-1, -2)
    batch_b = rng.normal(size=(2, 3, 7, 11))
    result = BACKEND.matmul(batch_a, batch_b)
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, batch_a @ batch_b, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(BACKEND.gemm(a[:, :0], b[:0]), np.zeros_like(c))

    BACKEND.set_force_fallback(True)
    try:
        assert BACKEND.status().cuda_device is None
        np.testing.assert_allclose(BACKEND.matmul(batch_a, batch_b), result, rtol=1e-13, atol=1e-13)
    finally:
        BACKEND.set_force_fallback(False)
    assert BACKEND.status().cuda_device == status.cuda_device
