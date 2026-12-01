from __future__ import annotations

import numpy as np
import pytest

from fp64_moe.backend import BACKEND
from fp64_moe.ops import precompute_rope_tables


def test_native_avx2_fma_loaded() -> None:
    st = BACKEND.status()
    assert st.native_loaded is True
    assert st.avx2_fma_enabled or st.neon_enabled or st.accelerate_enabled
    assert st.dtype == "float64"


def test_neumaier_and_dot2_resist_cancellation() -> None:
    # Naive left-to-right float64 sum of [1e16, 1.0, -1e16, 2.0] loses 1.0 completely:
    # (1e16 + 1.0) == 1e16 in IEEE-754 float64!
    x = np.array([1e16, 1.0, -1e16, 2.0, 0.25], dtype=np.float64)
    naive = 0.0
    for v in x:
        naive += float(v)
    assert naive == 2.25  # 1.0 was lost in naive sum

    compensated = BACKEND.neumaier_sum(x)
    assert compensated == pytest.approx(3.25, abs=1e-15)

    # Dot2 error-free FMA transformation preserves accuracy under cancellation
    a = np.array([1e8, 1.0, -1e8, 3.0], dtype=np.float64)
    b = np.array([1e8, 1.5, 1e8, 0.5], dtype=np.float64)
    assert BACKEND.dot_compensated(a, b) == pytest.approx(3.0, abs=1e-14)


@pytest.mark.parametrize("shape", [(1, 1, 1), (3, 5, 7), (17, 33, 65), (67, 71, 131)])
def test_gemm_and_gemm_nt_match_numpy(shape: tuple[int, int, int]) -> None:
    m, n, k = shape
    rng = np.random.default_rng(123)
    a = rng.normal(size=(m, k)).astype(np.float64)
    b = rng.normal(size=(k, n)).astype(np.float64)
    b_nt = rng.normal(size=(n, k)).astype(np.float64)

    c_native = BACKEND.gemm(a, b)
    c_ref = a @ b
    np.testing.assert_allclose(c_native, c_ref, rtol=1e-13, atol=1e-13)

    c_nt_native = BACKEND.gemm_nt(a, b_nt)
    c_nt_ref = a @ b_nt.T
    np.testing.assert_allclose(c_nt_native, c_nt_ref, rtol=1e-13, atol=1e-13)


def test_rmsnorm_softmax_swiglu_rope_parity() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(5, 67)).astype(np.float64)
    w = rng.normal(size=(67,)).astype(np.float64)

    out_native, inv_native = BACKEND.rmsnorm_forward(x, w, eps=1e-12)
    BACKEND.set_force_fallback(True)
    try:
        out_fb, inv_fb = BACKEND.rmsnorm_forward(x, w, eps=1e-12)
        sm_fb = BACKEND.softmax_forward(x)
        sw_fb = BACKEND.swiglu_forward(x, x * 0.5 + 1.0)
    finally:
        BACKEND.set_force_fallback(False)

    np.testing.assert_allclose(out_native, out_fb, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(inv_native, inv_fb, rtol=1e-14, atol=1e-14)

    sm_native = BACKEND.softmax_forward(x)
    np.testing.assert_allclose(sm_native, sm_fb, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.sum(sm_native, axis=-1), 1.0, rtol=1e-15, atol=1e-15)

    sw_native = BACKEND.swiglu_forward(x, x * 0.5 + 1.0)
    np.testing.assert_allclose(sw_native, sw_fb, rtol=1e-14, atol=1e-14)

    # RoPE parity on [B=2, T=7, H=3, D=18]
    q = rng.normal(size=(2, 7, 3, 18)).astype(np.float64)
    cos_tab, sin_tab = precompute_rope_tables(16, 18)
    r_native = BACKEND.rope_apply(q, cos_tab[:7], sin_tab[:7])
    BACKEND.set_force_fallback(True)
    try:
        r_fb = BACKEND.rope_apply(q, cos_tab[:7], sin_tab[:7])
    finally:
        BACKEND.set_force_fallback(False)
    np.testing.assert_allclose(r_native, r_fb, rtol=1e-14, atol=1e-14)
