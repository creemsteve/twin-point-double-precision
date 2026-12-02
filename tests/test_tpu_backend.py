from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from fp64_moe import BACKEND, backend, ops


def test_tpu_dispatch_preserves_model_compute_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    device, highest = object(), object()
    products = []

    def local_devices(*, backend):
        assert backend == "tpu"
        return [device]

    def device_put(array, target):
        assert target is device
        return array

    def multiply(a, b, *, precision):
        assert precision is highest
        assert a.dtype == b.dtype == np.float32
        products.append((a.shape, b.shape))
        return a @ b

    # Fake the JAX device API so ordinary CPU test runs exercise placement and dispatch.
    jnp = SimpleNamespace(matmul=multiply)
    jax = SimpleNamespace(
        local_devices=local_devices, device_put=device_put, numpy=jnp,
        lax=SimpleNamespace(Precision=SimpleNamespace(HIGHEST=highest)),
    )
    monkeypatch.setitem(sys.modules, "jax", jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", jnp)
    monkeypatch.setenv("FP64_MOE_TPU_DEVICE", "0")
    monkeypatch.delenv("FP64_MOE_CUDA_DEVICE", raising=False)
    monkeypatch.delenv("FP64_MOE_DISABLE_NATIVE", raising=False)
    selected = backend._FP64NativeBackend()
    monkeypatch.setattr(ops, "BACKEND", selected)
    assert selected.status().tpu_device == 0
    assert selected.status().tpu_error is None
    products.clear()

    x = np.arange(6, dtype=np.float16).reshape(2, 3)
    weight = np.arange(12, dtype=np.float16).reshape(4, 3)
    projected = ops.linear_forward(x, weight)
    assert projected.dtype == np.float32
    np.testing.assert_array_equal(projected, x.astype(np.float32) @ weight.T)
    np.testing.assert_array_equal(ops.matmul(x[None], weight.T[None]), projected[None])
    double = ops.linear_forward(x.astype(np.float64), weight)
    assert double.dtype == np.float64
    np.testing.assert_array_equal(double, projected)
    assert products == [((2, 3), (3, 4)), ((1, 2, 3), (1, 3, 4))]

    selected.set_force_fallback(True)
    assert selected.status().tpu_device is None
    np.testing.assert_array_equal(ops.linear_forward(x, weight), projected)
    assert len(products) == 2
    selected.set_force_fallback(False)
    assert selected.status().tpu_device == 0


def test_unavailable_tpu_reports_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(device: int) -> None:
        raise RuntimeError(f"device {device} unavailable")

    monkeypatch.setenv("FP64_MOE_TPU_DEVICE", "2")
    monkeypatch.delenv("FP64_MOE_CUDA_DEVICE", raising=False)
    monkeypatch.delenv("FP64_MOE_DISABLE_NATIVE", raising=False)
    monkeypatch.setattr(backend, "TpuGemm", unavailable)
    with pytest.warns(RuntimeWarning, match="device 2 unavailable"):
        selected = backend._FP64NativeBackend()
    assert selected.status().tpu_device is None
    assert "device 2 unavailable" in (selected.status().tpu_error or "")


@pytest.mark.skipif(
    "FP64_MOE_TPU_DEVICE" not in os.environ or os.environ.get("FP64_MOE_DISABLE_NATIVE") == "1",
    reason="set FP64_MOE_TPU_DEVICE to run against a Google Cloud TPU",
)
def test_tpu_matrix_products() -> None:
    status = BACKEND.status()
    assert status.tpu_device == int(os.environ["FP64_MOE_TPU_DEVICE"]), status.tpu_error

    rng = np.random.default_rng(29)
    x = rng.normal(size=(3, 14)).astype(np.float32)[:, ::2]
    weight = rng.normal(size=(5, 7)).astype(np.float32)
    projected = ops.linear_forward(x, weight)
    assert projected.dtype == np.float32
    np.testing.assert_allclose(projected, x @ weight.T, rtol=2e-5, atol=2e-6)

    a = rng.normal(size=(2, 3, 7, 5)).astype(np.float32).swapaxes(-1, -2)
    b = rng.normal(size=(2, 3, 7, 11)).astype(np.float32)
    result = ops.matmul(a, b)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, a @ b, rtol=2e-5, atol=2e-6)
    np.testing.assert_array_equal(ops.matmul(x[:, :0], weight.T[:0]), np.zeros_like(projected))


def test_tpu_jit_static_transpose_and_min_flops(monkeypatch: pytest.MonkeyPatch) -> None:
    device, highest = object(), object()
    jit_calls = []
    products = []

    def fake_jit(fn, *, static_argnames=(), device=None):
        jit_calls.append((static_argnames, device))
        return fn

    jnp = SimpleNamespace(
        matmul=lambda a, b, *, precision: (products.append((a.shape, b.shape)) or (a @ b))
    )
    jax = SimpleNamespace(
        local_devices=lambda *, backend: [device],
        device_put=lambda arr, target: arr,
        jit=fake_jit,
        numpy=jnp,
        lax=SimpleNamespace(Precision=SimpleNamespace(HIGHEST=highest)),
    )
    monkeypatch.setitem(sys.modules, "jax", jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", jnp)
    monkeypatch.setenv("FP64_MOE_TPU_DEVICE", "0")
    monkeypatch.setenv("FP64_MOE_TPU_MIN_FLOPS", "100")
    monkeypatch.delenv("FP64_MOE_CUDA_DEVICE", raising=False)
    monkeypatch.delenv("FP64_MOE_DISABLE_NATIVE", raising=False)

    selected = backend._FP64NativeBackend()
    assert jit_calls == [(("transpose_b",), None)]
    products.clear()

    # 2 * 2 * 4 * 3 = 48 FLOPs < 100 -> stays on CPU
    x_small = np.ones((2, 3), dtype=np.float32)
    w_small = np.ones((4, 3), dtype=np.float32)
    selected.gemm_nt(x_small, w_small, dtype=np.dtype(np.float32))
    assert products == []

    # 2 * 5 * 5 * 5 = 250 FLOPs >= 100 -> dispatches through jitted TPU kernel
    x_large = np.ones((5, 5), dtype=np.float32)
    w_large = np.ones((5, 5), dtype=np.float32)
    selected.gemm_nt(x_large, w_large, dtype=np.dtype(np.float32))
    assert products == [((5, 5), (5, 5))]
