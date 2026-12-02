"""Optional JAX backend for FP32 matrix products on Google Cloud TPUs."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class TpuGemm:
    def __init__(self, device: int) -> None:
        try:
            import jax
            import jax.numpy as jnp
        except ImportError as exc:
            raise RuntimeError("install the TPU extra with pip install '.[tpu]'") from exc

        devices = jax.local_devices(backend="tpu")
        if not 0 <= device < len(devices):
            raise ValueError(f"TPU device index is out of range ({len(devices)} local devices)")
        self.device = device
        self._device = devices[device]
        self._device_put = jax.device_put
        # TPU defaults may round the inputs to BF16 before multiplying.
        self._precision = jax.lax.Precision.HIGHEST

        def _fused_matmul(a_dev, b_dev, *, transpose_b: bool):
            if transpose_b:
                b_dev = b_dev.swapaxes(-1, -2)
            return jnp.matmul(a_dev, b_dev, precision=self._precision)

        jit = getattr(jax, "jit", None)
        if callable(jit):
            # Inputs are already placed on self._device via jax.device_put.
            self._jitted_matmul = jit(_fused_matmul, static_argnames=("transpose_b",))
        else:
            self._jitted_matmul = _fused_matmul

        unit = np.ones((1, 1), dtype=np.float32)
        result = np.empty_like(unit)
        self.multiply(unit, unit, result)
        if result.item() != 1.0:
            raise RuntimeError("TPU float32 matrix product failed validation")

    def multiply(
        self,
        a: NDArray[np.float32],
        b: NDArray[np.float32],
        out: NDArray[np.float32],
        *,
        transpose_b: bool = False,
        accumulate: bool = False,
    ) -> None:
        if a.dtype != np.float32 or b.dtype != np.float32 or out.dtype != np.float32:
            raise TypeError("TPU matrix products require float32 arrays")
        if a.ndim < 2 or b.ndim < 2 or out.ndim < 2:
            raise ValueError(
                f"TPU matrix products require >=2D arrays, got a={a.shape}, b={b.shape}, out={out.shape}"
            )
        m, k = a.shape[-2], a.shape[-1]
        expected_b_tail = (out.shape[-1], k) if transpose_b else (k, out.shape[-1])
        if a.shape[:-2] != b.shape[:-2] or out.shape[:-2] != a.shape[:-2] or b.shape[-2:] != expected_b_tail or out.shape[-2] != m:
            raise ValueError(
                f"Incompatible shapes for TPU matrix product: a={a.shape}, b={b.shape}, out={out.shape}, transpose_b={transpose_b}"
            )
        if not out.flags.writeable:
            raise ValueError("TPU output array must be writable")
        if not out.size or not a.shape[-1]:
            if not accumulate:
                out.fill(0.0)
            return
        a_device = self._device_put(a, self._device)
        b_device = self._device_put(b, self._device)
        # Explicit device placement + JIT keeps swapaxes and matmul fused on TPU.
        result = np.asarray(self._jitted_matmul(a_device, b_device, transpose_b=transpose_b))
        if accumulate:
            np.add(out, result, out=out)
        else:
            np.copyto(out, result, casting="no")
