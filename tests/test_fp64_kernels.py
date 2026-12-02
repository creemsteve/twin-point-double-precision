from __future__ import annotations

import os

import numpy as np
import pytest

from fp64_moe.backend import BACKEND
from fp64_moe.ops import precompute_rope_tables


requires_native = pytest.mark.skipif(
    os.environ.get("FP64_MOE_DISABLE_NATIVE") == "1",
    reason="The test requires the native kernels, which this run explicitly disabled",
)


@requires_native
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


@requires_native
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


def test_swiglu_fallback_large_inputs_no_overflow_or_warnings(recwarn) -> None:
    gate = np.array([-1000.0, -750.0, 0.0, 750.0, 1000.0], dtype=np.float64)
    up = np.array([2.0, -3.0, 4.0, -5.0, 6.0], dtype=np.float64)
    expected = np.array([0.0, 0.0, 0.0, -3750.0, 6000.0], dtype=np.float64)

    was_disabled = BACKEND._force_fallback
    BACKEND.set_force_fallback(True)
    try:
        out = BACKEND.swiglu_forward(gate, up)
    finally:
        BACKEND.set_force_fallback(was_disabled)

    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, expected, rtol=1e-14, atol=1e-14)
    runtime_warnings = [w for w in recwarn.list if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []


def test_rmsnorm_validation_and_zero_dim() -> None:
    with pytest.raises(ValueError, match="ndim >= 1"):
        BACKEND.rmsnorm_forward(np.array(1.0, dtype=np.float64), np.ones((1,), dtype=np.float64))

    x = np.ones((2, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="weight"):
        BACKEND.rmsnorm_forward(x, np.ones((3,), dtype=np.float64))
    with pytest.raises(ValueError, match="weight"):
        BACKEND.rmsnorm_forward(x, np.ones((1, 4), dtype=np.float64))

    out, inv_rms = BACKEND.rmsnorm_forward(
        np.empty((2, 0), dtype=np.float64),
        np.empty((0,), dtype=np.float64),
    )
    assert out.shape == (2, 0) and out.dtype == np.float64
    assert inv_rms.shape == (2,) and inv_rms.dtype == np.float64


def test_rope_rejects_odd_head_dim_and_validates_tables() -> None:
    from fp64_moe.ops import apply_rope

    q_odd = np.ones((2, 3, 2, 5), dtype=np.float64)
    cos_odd = np.ones((3, 2), dtype=np.float64)
    sin_odd = np.zeros((3, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="even head_dim"):
        BACKEND.rope_apply(q_odd, cos_odd, sin_odd)
    with pytest.raises(ValueError, match="even head_dim"):
        apply_rope(q_odd, cos_odd, sin_odd)

    q = np.arange(2 * 3 * 2 * 4, dtype=np.float64).reshape(2, 3, 2, 4)
    cos_2d, sin_2d = precompute_rope_tables(3, 4)
    with pytest.raises(ValueError, match="shape"):
        BACKEND.rope_apply(q, cos_2d[:2], sin_2d[:2])
    with pytest.raises(ValueError, match="mismatch"):
        BACKEND.rope_apply(q, cos_2d, sin_2d[:2])

    # 2D [T, half] shared across B=2 must match explicit 3D [B, T, half]
    cos_3d = np.broadcast_to(cos_2d[None, :, :], (2, 3, 2)).copy()
    sin_3d = np.broadcast_to(sin_2d[None, :, :], (2, 3, 2)).copy()
    out_2d = BACKEND.rope_apply(q, cos_2d, sin_2d)
    out_3d = BACKEND.rope_apply(q, cos_3d, sin_3d)
    np.testing.assert_allclose(out_2d, out_3d, rtol=1e-14, atol=1e-14)


def test_gemm_rejects_aliased_out() -> None:
    a = np.eye(4, dtype=np.float64)
    b = np.eye(4, dtype=np.float64)
    with pytest.raises(ValueError, match="alias"):
        BACKEND.gemm(a, b, out=a)
    with pytest.raises(ValueError, match="alias"):
        BACKEND.gemm_nt(a, b, out=b)
    # Also catch aliasing through non-contiguous views of out.
    out = np.zeros((4, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="alias"):
        BACKEND.gemm(out.T, b, out=out)


def test_softmax_and_neumaier_nan_inf_and_empty_parity() -> None:
    empty = np.empty((2, 0), dtype=np.float64)
    assert BACKEND.softmax_forward(empty).shape == (2, 0)

    x_special = np.array(
        [
            [1.0, np.nan, 2.0],
            [1.0, np.inf, 2.0],
            [-np.inf, -np.inf, -np.inf],
            [0.0, 1.0, 2.0],
        ],
        dtype=np.float64,
    )
    sm_cur = BACKEND.softmax_forward(x_special)
    was_disabled = BACKEND._force_fallback
    BACKEND.set_force_fallback(True)
    try:
        sm_fb = BACKEND.softmax_forward(x_special)
        np.testing.assert_array_equal(np.isnan(sm_cur), np.isnan(sm_fb))
        np.testing.assert_allclose(sm_cur[3], sm_fb[3], rtol=1e-14, atol=1e-14)
        assert np.all(np.isnan(sm_cur[0]))
        assert np.all(np.isnan(sm_cur[1]))
        assert np.all(np.isnan(sm_cur[2]))

        for vec in (
            np.array([np.inf, 1.0], dtype=np.float64),
            np.array([1.0, np.inf, -1.0], dtype=np.float64),
            np.array([-np.inf, 1.0], dtype=np.float64),
        ):
            val_fb = BACKEND.neumaier_sum(vec)
            assert val_fb == vec[0] or val_fb == np.inf or val_fb == -np.inf
    finally:
        BACKEND.set_force_fallback(was_disabled)

    for vec in (
        np.array([np.inf, 1.0], dtype=np.float64),
        np.array([1.0, np.inf, -1.0], dtype=np.float64),
        np.array([-np.inf, 1.0], dtype=np.float64),
    ):
        assert BACKEND.neumaier_sum(vec) == (np.inf if np.inf in vec else -np.inf)
    assert np.isnan(BACKEND.neumaier_sum(np.array([np.inf, -np.inf], dtype=np.float64)))


def test_dot_compensated_fallback_parity() -> None:
    a = np.array([1e8, 1.0, -1e8, 3.0], dtype=np.float64)
    b = np.array([1e8, 1.5, 1e8, 0.5], dtype=np.float64)
    native_val = BACKEND.dot_compensated(a, b)

    was_disabled = BACKEND._force_fallback
    BACKEND.set_force_fallback(True)
    try:
        fb_val = BACKEND.dot_compensated(a, b)
        inf_fb = BACKEND.dot_compensated(
            np.array([np.inf, 1.0], dtype=np.float64),
            np.array([1.0, 1.0], dtype=np.float64),
        )
    finally:
        BACKEND.set_force_fallback(was_disabled)

    assert fb_val == pytest.approx(3.0, abs=1e-14)
    assert fb_val == pytest.approx(native_val, abs=1e-14)
    assert inf_fb == np.inf


def test_cross_entropy_extreme_negative_logits_and_ops_edge_cases() -> None:
    from fp64_moe.ops import (
        FP64PrecisionTracker,
        cross_entropy_loss,
        linear_forward,
        silu_and_grad,
    )

    logits = np.array([[0.0, -1000.0]], dtype=np.float64)
    targets = np.array([1], dtype=np.int64)
    loss, d_logits = cross_entropy_loss(logits, targets)
    # True loss is 1000.0 + log(1 + exp(-1000)) == 1000.0, not -log(1e-300) ~ 690.77.
    assert loss == pytest.approx(1000.0, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(d_logits, [[1.0, -1.0]], rtol=1e-12, atol=1e-12)

    x32 = np.array([-3.0, 0.0, 3.0], dtype=np.float32)
    silu32, grad32 = silu_and_grad(x32)
    assert silu32.dtype == np.float32
    assert grad32.dtype == np.float32

    y_zero = linear_forward(
        np.empty((2, 0), dtype=np.float32),
        np.empty((3, 0), dtype=np.float32),
        bias=np.array([1.0, 2.0, 3.0], dtype=np.float64),
    )
    assert y_zero.shape == (2, 3)
    np.testing.assert_allclose(y_zero, [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])

    tracker = FP64PrecisionTracker()
    assert tracker.observe_probs(np.empty((0, 4), dtype=np.float64)) == 0.0


def test_quantize_preserves_float16_dtype() -> None:
    from fp64_moe.quantization import PackedInt4, quantize

    x16 = np.array([[1.5, -0.75, 0.0, 3.0]], dtype=np.float16)
    for precision in ("fp8", "fp4", "int2", "int1"):
        q = quantize(x16, precision)
        assert q.dtype == np.float16

    with pytest.raises(ValueError, match="2D"):
        BACKEND.int4_dot_nt(PackedInt4((4,)), PackedInt4((4,)))


def test_backend_load_failure_warns_and_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    from fp64_moe import backend

    monkeypatch.delenv("FP64_MOE_DISABLE_NATIVE", raising=False)
    monkeypatch.delenv("FP64_MOE_CUDA_DEVICE", raising=False)
    monkeypatch.delenv("FP64_MOE_TPU_DEVICE", raising=False)

    def broken_cdll(_path: str):
        raise OSError("corrupt shared library")

    monkeypatch.setattr(backend.ctypes, "CDLL", broken_cdll)
    with pytest.warns(RuntimeWarning, match="falling back to NumPy"):
        instance = backend._FP64NativeBackend()
    assert instance._lib is None
    assert instance.status().simd_backend == "numpy-fallback"


def test_missing_library_reports_numpy_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from fp64_moe import backend

    monkeypatch.delenv("FP64_MOE_DISABLE_NATIVE", raising=False)
    monkeypatch.delenv("FP64_MOE_CUDA_DEVICE", raising=False)
    monkeypatch.delenv("FP64_MOE_TPU_DEVICE", raising=False)
    monkeypatch.setattr(backend, "_LIB_PATH", tmp_path / "missing_libfp64_kernels.so")
    instance = backend._FP64NativeBackend()
    assert instance.status().simd_backend == "numpy-fallback"


def test_packed_int4_update_fancy_and_boolean_rows() -> None:
    from fp64_moe.quantization import PackedInt4

    # Test both even and odd widths, signed and log_unsigned modes.
    for log_unsigned in (False, True):
        packed = PackedInt4((4, 5), log_unsigned=log_unsigned)
        base = np.array(
            [
                [1.0, 2.0, 3.0, 4.0, 5.0],
                [0.5, 1.5, 2.5, 3.5, 4.5],
                [2.0, 4.0, 6.0, 8.0, 10.0],
                [0.1, 0.2, 0.3, 0.4, 0.5],
            ],
            dtype=np.float32,
        )
        if not log_unsigned:
            base[1, ::2] *= -1.0
        packed.update(base)

        fancy_idx = np.array([3, 1])
        new_fancy = np.array(
            [
                [0.0, 1.0, 0.0, 2.0, 4.0],
                [3.0, 1.0, 0.0, 0.5, 2.0],
            ],
            dtype=np.float32,
        )
        packed.update(new_fancy, rows=fancy_idx)
        unpacked = packed.unpack()
        assert unpacked.dtype == np.float32
        assert unpacked.shape == (4, 5)
        assert not np.allclose(unpacked[3], 0.0)
        np.testing.assert_allclose(unpacked[3], new_fancy[0], rtol=0.25, atol=0.25)
        np.testing.assert_allclose(unpacked[1], new_fancy[1], rtol=0.25, atol=0.25)

        mask = np.array([True, False, True, False])
        new_mask = np.array(
            [
                [7.0, 0.0, 3.5, 1.75, 0.0],
                [6.0, 3.0, 1.5, 0.75, 0.0],
            ],
            dtype=np.float32,
        )
        packed.update(new_mask, rows=mask)
        unpacked_after = packed.unpack()
        np.testing.assert_allclose(unpacked_after[0], new_mask[0], rtol=0.25, atol=0.25)
        np.testing.assert_allclose(unpacked_after[2], new_mask[1], rtol=0.25, atol=0.25)
        # Untouched rows must keep their previous values.
        np.testing.assert_array_equal(unpacked_after[1], unpacked[1])
        np.testing.assert_array_equal(unpacked_after[3], unpacked[3])


def test_quantize_fast_paths_and_fp64_midpoints() -> None:
    from fp64_moe.quantization import quantize

    for dtype in (np.float16, np.float32, np.float64):
        x = np.array([[3.0, -2.1, 1.9, 0.0], [0.0, 0.0, 0.0, 0.0], [np.inf, np.nan, -1.0, 2.0]], dtype=dtype)
        for precision in ("fp8", "fp4", "int2", "int1"):
            q = quantize(x, precision)
            assert q.dtype == dtype
            assert np.isposinf(q[2, 0]) and np.isnan(q[2, 1])

        q_int1 = quantize(np.array([[2.0, -0.5, 0.0]], dtype=dtype), "int1")
        np.testing.assert_allclose(q_int1, [[2.0, -2.0, 2.0]])

        q_int2 = quantize(np.array([[3.0, -2.1, 1.9, 0.0]], dtype=dtype), "int2")
        np.testing.assert_allclose(q_int2, [[3.0, -3.0, 1.0, 1.0]], rtol=1e-2, atol=1e-2)


def test_apply_rope_preserves_fp32_with_default_tables() -> None:
    from fp64_moe.ops import apply_rope

    cos64, sin64 = precompute_rope_tables(8, 6)
    assert cos64.dtype == np.float64 and sin64.dtype == np.float64

    cos32, sin32 = precompute_rope_tables(8, 6, dtype=np.float32)
    assert cos32.dtype == np.float32 and sin32.dtype == np.float32

    q32 = np.ones((2, 4, 3, 6), dtype=np.float32)
    rot_with_default = apply_rope(q32, cos64[:4], sin64[:4])
    assert rot_with_default.dtype == np.float32
    rot_with_32 = apply_rope(q32, cos32[:4], sin32[:4])
    assert rot_with_32.dtype == np.float32
    np.testing.assert_allclose(rot_with_default, rot_with_32, rtol=1e-6, atol=1e-6)


def test_empty_last_axis_and_validation_fp32_fp64() -> None:
    from fp64_moe.ops import linear_forward, log_softmax_forward, rmsnorm_forward, softmax_forward

    for dtype in (np.float32, np.float64):
        empty_x = np.empty((2, 0), dtype=dtype)
        empty_w = np.empty((0,), dtype=dtype)

        sm = softmax_forward(empty_x)
        assert sm.shape == (2, 0) and sm.dtype == dtype

        lsm = log_softmax_forward(empty_x)
        assert lsm.shape == (2, 0) and lsm.dtype == dtype

        rn_out, rn_inv = rmsnorm_forward(empty_x, empty_w)
        assert rn_out.shape == (2, 0) and rn_out.dtype == dtype
        assert rn_inv.shape == (2,) and rn_inv.dtype == dtype
        np.testing.assert_array_equal(rn_inv, np.zeros((2,), dtype=dtype))

    # Validation checks on FP32 rmsnorm and linear_forward
    with pytest.raises(ValueError, match="weight"):
        rmsnorm_forward(np.ones((2, 4), dtype=np.float32), np.ones((1, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="weight"):
        rmsnorm_forward(np.ones((2, 4), dtype=np.float32), np.ones((3,), dtype=np.float32))
    with pytest.raises(ValueError, match="2D weight"):
        linear_forward(np.ones((2, 4), dtype=np.float32), np.ones((4,), dtype=np.float32))
    with pytest.raises(ValueError, match="bias"):
        linear_forward(
            np.ones((2, 4), dtype=np.float32),
            np.ones((3, 4), dtype=np.float32),
            bias=np.ones((2,), dtype=np.float32),
        )


def test_two_prod_dekker_extreme_magnitudes() -> None:
    import math
    from fp64_moe.backend import _two_prod_dekker

    for a, b in (
        (1e305, 1e-305),
        (1e-305, 1e305),
        (-1e305, 3.141592653589793e-305),
        (1e308, 1e-308),
    ):
        p, err = _two_prod_dekker(a, b)
        assert math.isfinite(p) and math.isfinite(err)
        if hasattr(math, "fma"):
            assert p == a * b
            assert err == math.fma(a, b, -p)


def test_silu_and_grad_at_infinities_and_nan(recwarn) -> None:
    from fp64_moe.ops import silu_and_grad

    for dtype in (np.float32, np.float64):
        x = np.array([np.inf, -np.inf, 0.0, np.nan], dtype=dtype)
        silu, grad = silu_and_grad(x)
        assert silu.dtype == dtype and grad.dtype == dtype
        assert np.isposinf(silu[0])
        assert silu[1] == 0.0
        assert silu[2] == 0.0
        assert np.isnan(silu[3])
        assert grad[0] == 1.0
        assert grad[1] == 0.0
        assert grad[2] == pytest.approx(0.5)
        assert np.isnan(grad[3])

    runtime_warnings = [w for w in recwarn.list if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []


def test_precision_tracker_observe_probs_guards_nonfinite() -> None:
    from fp64_moe.ops import FP64PrecisionTracker

    tracker = FP64PrecisionTracker()
    good = np.array([[0.25, 0.75]], dtype=np.float64)
    drift_good = tracker.observe_probs(good)
    assert drift_good == 0.0

    for bad in (
        np.array([[np.inf, 0.0]], dtype=np.float64),
        np.array([[np.nan, 1.0]], dtype=np.float64),
        np.array([[1e308, 1e308]], dtype=np.float64),
    ):
        drift = tracker.observe_probs(bad)
        assert drift == 0.0
        assert np.isfinite(tracker.max_prob_sum_drift)
        assert tracker.max_prob_sum_drift == drift_good

    assert tracker.nan_or_inf_events == 3
    assert tracker.checks_performed == 4


def test_neumaier_sum_rows_native_and_fallback_parity() -> None:
    from fp64_moe.ops import cross_entropy_loss, log_softmax_forward

    x = np.array(
        [
            [1e16, 1.0, -1e16, 2.0, 0.25],
            [0.5, -0.5, 1e12, -1e12, 0.125],
            [np.inf, 1.0, 2.0, 3.0, 4.0],
        ],
        dtype=np.float64,
    )
    native_sums = BACKEND.neumaier_sum_rows(x)
    was_disabled = BACKEND._force_fallback
    BACKEND.set_force_fallback(True)
    try:
        fb_sums = BACKEND.neumaier_sum_rows(x)
    finally:
        BACKEND.set_force_fallback(was_disabled)

    np.testing.assert_array_equal(native_sums[:2], [3.25, 0.125])
    np.testing.assert_array_equal(native_sums[:2], fb_sums[:2])
    assert np.isposinf(native_sums[2]) and np.isposinf(fb_sums[2])
    assert BACKEND.neumaier_sum_rows(np.empty((0, 4), dtype=np.float64)).shape == (0,)
    np.testing.assert_array_equal(
        BACKEND.neumaier_sum_rows(np.empty((3, 0), dtype=np.float64)),
        np.zeros((3,), dtype=np.float64),
    )

    # Verify log_softmax_forward and cross_entropy_loss (both padded and all-valid).
    logits = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]], dtype=np.float64)
    lsm = log_softmax_forward(logits)
    np.testing.assert_allclose(np.exp(lsm).sum(axis=-1), 1.0, rtol=1e-14, atol=1e-14)

    loss_all, grad_all = cross_entropy_loss(logits, np.array([2, 0], dtype=np.int64))
    loss_pad, grad_pad = cross_entropy_loss(
        np.vstack([logits, [[5.0, 6.0, 7.0]]]),
        np.array([2, 0, -1], dtype=np.int64),
    )
    assert loss_all == pytest.approx(loss_pad, rel=1e-14, abs=1e-14)
    np.testing.assert_allclose(grad_all, grad_pad[:2], rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(grad_pad[2], 0.0)


def test_swiglu_forward_neg_inf_yields_zero() -> None:
    from fp64_moe.ops import swiglu_forward

    # Test SIMD-aligned and tail positions with -inf gate and finite up.
    gate = np.array([-np.inf, -np.inf, 0.0, 2.0, -np.inf], dtype=np.float64)
    up = np.array([3.0, -7.0, 5.0, 1.5, 4.0], dtype=np.float64)
    out_native = swiglu_forward(gate, up)
    assert out_native[0] == 0.0
    assert out_native[1] == 0.0
    assert out_native[2] == 0.0
    assert np.isfinite(out_native[3])
    assert out_native[4] == 0.0

    # Verify -inf * inf still yields NaN as in silu_and_grad.
    out_inf = swiglu_forward(np.array([-np.inf], dtype=np.float64), np.array([np.inf], dtype=np.float64))
    assert np.isnan(out_inf[0])


def test_apply_rope_fp32_validation_and_precompute_validation() -> None:
    from fp64_moe.ops import apply_rope

    with pytest.raises(ValueError, match="max_seq_len >= 0"):
        precompute_rope_tables(-1, 4)
    with pytest.raises(ValueError, match="head_dim"):
        precompute_rope_tables(4, 0)
    with pytest.raises(ValueError, match="head_dim"):
        precompute_rope_tables(4, 3)
    with pytest.raises(ValueError, match="theta > 0"):
        precompute_rope_tables(4, 4, theta=0.0)

    cos32, sin32 = precompute_rope_tables(4, 6, dtype=np.float32)
    with pytest.raises(ValueError, match="4D"):
        apply_rope(np.ones((4, 3, 6), dtype=np.float32), cos32, sin32)
    q32 = np.ones((2, 4, 3, 6), dtype=np.float32)
    with pytest.raises(ValueError, match="mismatch"):
        apply_rope(q32, cos32, sin32[:2])
    with pytest.raises(ValueError, match="shape"):
        apply_rope(q32, cos32[:2], sin32[:2])


def test_cross_entropy_validation_and_packed_int4_shape_validation() -> None:
    from fp64_moe.ops import FP64PrecisionTracker, cross_entropy_loss, int4_training_math, linear_forward
    from fp64_moe.quantization import PackedInt4

    with pytest.raises(ValueError, match="2D"):
        cross_entropy_loss(np.ones((2, 2, 3), dtype=np.float64), np.zeros((2,), dtype=np.int64))
    with pytest.raises(ValueError, match="V > 0"):
        cross_entropy_loss(np.empty((2, 0), dtype=np.float64), np.zeros((2,), dtype=np.int64))

    with pytest.raises(ValueError, match=">=1D non-negative"):
        PackedInt4(())
    with pytest.raises(ValueError, match=">=1D non-negative"):
        PackedInt4((2, -1))

    with int4_training_math(True):
        with pytest.raises(TypeError, match="float16, float32, or float64"):
            linear_forward(np.empty((2, 0), dtype=np.int32), PackedInt4((3, 0)))

    tracker = FP64PrecisionTracker()
    tracker.observe_activations(np.array([[-5.0, 2.0]], dtype=np.float64))
    assert tracker.max_activation_abs == 5.0
    tracker.observe_activations(np.array([[1.0, np.nan]], dtype=np.float64))
    assert tracker.nan_or_inf_events == 1


def test_gemm_nt_m1_and_batched_int4_dot_nt_parity() -> None:
    from fp64_moe.quantization import pack_int4

    rng = np.random.default_rng(42)
    for n, k in ((1, 1), (7, 13), (33, 67)):
        a = rng.normal(size=(1, k)).astype(np.float64)
        b = rng.normal(size=(n, k)).astype(np.float64)
        np.testing.assert_allclose(BACKEND.gemm_nt(a, b), a @ b.T, rtol=1e-13, atol=1e-13)

    # Batched 3D x 2D int4_dot_nt collapses to a single kernel invocation and matches fallback.
    a_vals = rng.normal(size=(2, 3, 5, 19)).astype(np.float32)
    b_vals = rng.normal(size=(7, 19)).astype(np.float32)
    pa = pack_int4(a_vals)
    pb = pack_int4(b_vals)
    native_int4 = BACKEND.int4_dot_nt(pa, pb)
    was_disabled = BACKEND._force_fallback
    BACKEND.set_force_fallback(True)
    try:
        fb_int4 = BACKEND.int4_dot_nt(pa, pb)
    finally:
        BACKEND.set_force_fallback(was_disabled)
    assert native_int4.shape == (2, 3, 5, 7)
    np.testing.assert_array_equal(native_int4, fb_int4)


def test_transposed_view_gemm_and_unaligned_int4_2x2_and_softmax_edge_cases() -> None:
    from fp64_moe.ops import softmax_forward
    from fp64_moe.quantization import pack_int4

    rng = np.random.default_rng(123)

    # Transposed (F-contiguous) views for A, B, and both A & B on gemm and gemm_nt.
    a_base = rng.normal(size=(13, 7)).astype(np.float64)
    b_base = rng.normal(size=(11, 13)).astype(np.float64)
    b_c = rng.normal(size=(13, 11)).astype(np.float64)
    a_t = a_base.T  # shape (7, 13), F-contiguous
    b_t = b_base.T  # shape (13, 11), F-contiguous
    assert a_t.flags.f_contiguous and not a_t.flags.c_contiguous
    assert b_t.flags.f_contiguous and not b_t.flags.c_contiguous

    np.testing.assert_allclose(BACKEND.gemm(a_t, b_c), a_t @ b_c, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(BACKEND.gemm(a_t, b_t), a_t @ b_t, rtol=1e-13, atol=1e-13)
    a_c = rng.normal(size=(7, 13)).astype(np.float64)
    np.testing.assert_allclose(BACKEND.gemm(a_c, b_t), a_c @ b_t, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(BACKEND.gemm_nt(a_t, b_t.T), a_t @ b_t, rtol=1e-13, atol=1e-13)

    out_acc = np.full((7, 11), 2.5, dtype=np.float64)
    BACKEND.gemm_nt(a_t, b_base, out=out_acc, accumulate=True)
    np.testing.assert_allclose(out_acc, 2.5 + a_t @ b_base.T, rtol=1e-13, atol=1e-13)

    # Unaligned int4_dot_nt with M > 1, N > 1 (both even and odd M, N, and unaligned widths).
    for m, n, width in ((2, 2, 1), (3, 5, 7), (4, 6, 33), (5, 7, 67), (7, 9, 131)):
        pa = pack_int4(rng.normal(size=(2, m, width)).astype(np.float32))
        pb = pack_int4(rng.normal(size=(2, n, width)).astype(np.float32))
        native_out = BACKEND.int4_dot_nt(pa, pb)
        was_disabled = BACKEND._force_fallback
        BACKEND.set_force_fallback(True)
        try:
            fb_out = BACKEND.int4_dot_nt(pa, pb)
        finally:
            BACKEND.set_force_fallback(was_disabled)
        np.testing.assert_array_equal(native_out, fb_out)

    # Softmax edge cases (NaN, -inf, +inf, all -inf, mixed finite + -inf).
    edge_x = np.array(
        [
            [1.0, -np.inf, 2.0, -np.inf],
            [-np.inf, -np.inf, -np.inf, -np.inf],
            [1.0, np.inf, 2.0, 3.0],
            [1.0, np.nan, 2.0, 3.0],
        ],
        dtype=np.float64,
    )
    native_sm = softmax_forward(edge_x)
    was_disabled = BACKEND._force_fallback
    BACKEND.set_force_fallback(True)
    try:
        fb_sm = softmax_forward(edge_x)
    finally:
        BACKEND.set_force_fallback(was_disabled)
    np.testing.assert_allclose(native_sm[0], fb_sm[0], rtol=1e-14, atol=1e-14)
    assert native_sm[0, 1] == 0.0 and native_sm[0, 3] == 0.0
    assert np.all(np.isnan(native_sm[1])) and np.all(np.isnan(fb_sm[1]))
    assert np.all(np.isnan(native_sm[2])) and np.all(np.isnan(fb_sm[2]))
    assert np.all(np.isnan(native_sm[3])) and np.all(np.isnan(fb_sm[3]))
