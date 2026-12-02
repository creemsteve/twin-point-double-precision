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
        self._matmul = jnp.matmul
        # TPU defaults may round the inputs to BF16 before multiplying.
        self._precision = jax.lax.Precision.HIGHEST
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
        if not out.size or not a.shape[-1]:
            if not accumulate:
                out.fill(0.0)
            return
        a_device = self._device_put(a, self._device)
        b_device = self._device_put(b, self._device)
        if transpose_b:
            b_device = b_device.swapaxes(-1, -2)
        # Explicit device placement keeps execution on TPU even with JAX's CPU backend available.
        result = np.asarray(self._matmul(a_device, b_device, precision=self._precision))
        if accumulate:
            np.add(out, result, out=out)
        else:
            np.copyto(out, result, casting="no")
