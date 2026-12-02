import warnings

import numpy as np
import pytest

from fp64_moe import BACKEND, FP64AdamW, FP64MoETransformer, ModelConfig, TokiPonaTokenizer, train_step
from fp64_moe.quantization import PackedInt4, pack_int4
from fp64_moe.train import compute_kl_distillation_loss


@pytest.mark.parametrize("width", [0, 1, 35, 64])
def test_int4_dot_accumulates_signed_nibbles_with_native_fallback_parity(width, monkeypatch):
    rng = np.random.default_rng(7)
    lhs = rng.integers(-7, 8, size=(2, 1, 5, width), dtype=np.int32)
    rhs = rng.integers(-7, 8, size=(1, 3, 9, width), dtype=np.int32)
    if width:
        # An exact peak of seven retains the original integer lanes.
        lhs[..., 0] = 7
        rhs[..., 0] = -7
    a, b = pack_int4(lhs), pack_int4(rhs)
    expected = lhs @ rhs.swapaxes(-1, -2)
    accumulators = BACKEND.int4_dot_nt(a, b)
    assert accumulators.dtype == np.int32
    np.testing.assert_array_equal(accumulators, expected)

    monkeypatch.setattr(BACKEND, "_lib", None)
    np.testing.assert_array_equal(BACKEND.int4_dot_nt(a, b), expected)


def test_int4_variance_preserves_zero_and_small_positive_levels():
    state = PackedInt4((2, 5), log_unsigned=True)
    state.update(np.array([[0, 2**-16, 2**-12, 0.5, 1], [0, 0, 0, 0, 0]], dtype=np.float32))
    np.testing.assert_array_equal(state.codes, [[0x01, 0x3E, 0xF0], [0, 0, 0]])
    np.testing.assert_array_equal(state.unpack(), [[0, 2**-14, 2**-12, 0.5, 1], [0, 0, 0, 0, 0]])


def test_int4_training_learns_with_integer_matrix_products_and_packed_state(monkeypatch):
    model = FP64MoETransformer(ModelConfig(
        tokenizer="toki-pona", vocab_size=16, precision="int4", hidden_dim=12,
        num_layers=1, num_heads=2, num_kv_heads=1, max_seq_len=64,
        moe=None, dense_intermediate_dim=21,
    ))
    optimizer = FP64AdamW(model.named_parameters(), lr=0.004)
    ids = TokiPonaTokenizer().encode("toki pona li pona.\n")
    inputs, targets = ids[:-1], ids[1:]
    inference_logits = model.forward(inputs).logits
    int4_dot = BACKEND.int4_dot_nt
    calls = []

    def track_dot(a, b):
        assert isinstance(a, PackedInt4) and isinstance(b, PackedInt4)
        calls.append((a.shape, b.shape))
        return int4_dot(a, b)

    def reject_float_matrix_product(*args, **kwargs):
        pytest.fail("INT4 training dispatched a floating-point matrix product")

    with monkeypatch.context() as patch:
        patch.setattr(BACKEND, "int4_dot_nt", track_dot)
        patch.setattr(BACKEND, "gemm_nt", reject_float_matrix_product)
        patch.setattr(BACKEND, "matmul", reject_float_matrix_product)
        training_logits = model.forward(inputs, training=True).logits
        forward_calls = len(calls)
        assert forward_calls > 0
        assert not np.array_equal(training_logits, inference_logits)

        _, gradients = model.forward_with_loss(inputs, targets)
        assert len(calls) > 2 * forward_calls
        assert gradients.keys() == model.named_parameters().keys()
        assert all(isinstance(grad, PackedInt4) for grad in gradients.values())
        losses = [train_step(model, optimizer, inputs, targets).ce_loss for _ in range(40)]

    assert np.isfinite(losses).all()
    assert losses[-1] < 0.7 * losses[0]
    for states in (optimizer.m, optimizer.v, optimizer.comp):
        assert all(isinstance(state, PackedInt4) for state in states.values())
    assert np.isfinite(model.forward(inputs).logits).all()


def test_int4_non_finite_gradient_step_skips_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    model = FP64MoETransformer(ModelConfig(
        vocab_size=32, precision="int4", hidden_dim=12,
        num_layers=1, num_heads=2, num_kv_heads=1, max_seq_len=16,
        moe=None, dense_intermediate_dim=20,
    ))
    params = model.named_parameters()
    optimizer = FP64AdamW(params, lr=0.004)
    before_codes = {k: v.codes.copy() for k, v in params.items()}
    before_peaks = {k: v.peaks.copy() for k, v in params.items()}

    orig_backward = model.blocks[0].backward

    def non_finite_backward(d_out, state, include_aux_loss=True):
        d_x, grads = orig_backward(d_out, state, include_aux_loss=include_aux_loss)
        grads["attn.wo"][0, 0] = np.inf
        return d_x, grads

    monkeypatch.setattr(model.blocks[0], "backward", non_finite_backward)
    res = train_step(model, optimizer, [[1, 2, 3]], [[2, 3, 4]])
    assert not np.isfinite(res.grad_norm)
    assert optimizer.step_count == 0
    for k, v in params.items():
        np.testing.assert_array_equal(v.codes, before_codes[k])
        np.testing.assert_array_equal(v.peaks, before_peaks[k])


def test_int4_optimizer_guards_variance_overflow_without_clipping() -> None:
    p = PackedInt4((2, 4))
    p.update(np.ones((2, 4), dtype=np.float32) * 0.1)
    opt = FP64AdamW({"p": p}, lr=1e-3, max_grad_norm=None)
    # Finite FP32 gradient whose square overflows float32 max (3.4e38).
    big_grad = np.full((2, 4), 1e20, dtype=np.float32)
    norm = opt.step({"p": big_grad})
    assert np.isfinite(norm)
    assert opt.step_count == 1
    assert np.all(np.isfinite(p.unpack()))
    assert np.all(np.isfinite(opt.v["p"].unpack()))


def test_int4_optimizer_candidate_overflow_is_atomic() -> None:
    p1 = PackedInt4((2, 4))
    p2 = PackedInt4((2, 4))
    p1.update(np.ones((2, 4), dtype=np.float32) * 0.25)
    # Near float32 max so a finite step pushes candidate past float32 max into inf.
    p2.update(np.full((2, 4), np.finfo(np.float32).max * 0.9, dtype=np.float32))
    opt = FP64AdamW({"p1": p1, "p2": p2}, lr=1e38, weight_decay=0.0, max_grad_norm=None)
    p1_codes_before = p1.codes.copy()
    p1_peaks_before = p1.peaks.copy()
    m1_peaks_before = opt.m["p1"].peaks.copy()
    v1_peaks_before = opt.v["p1"].peaks.copy()

    grads = {
        "p1": np.ones((2, 4), dtype=np.float32),
        "p2": -np.ones((2, 4), dtype=np.float32),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="non-finite"):
            opt.step(grads)
    assert opt.step_count == 0
    np.testing.assert_array_equal(p1.codes, p1_codes_before)
    np.testing.assert_array_equal(p1.peaks, p1_peaks_before)
    np.testing.assert_array_equal(opt.m["p1"].peaks, m1_peaks_before)
    np.testing.assert_array_equal(opt.v["p1"].peaks, v1_peaks_before)


def test_int4_kv_cache_incremental_unpack_and_checkpoint_errors(tmp_path) -> None:
    from fp64_moe.config import ModelConfig
    from fp64_moe.model import FP64MoETransformer

    cfg = ModelConfig(
        vocab_size=32,
        hidden_dim=16,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        max_seq_len=16,
        dense_intermediate_dim=24,
        moe=None,
        precision="int4",
    )
    model = FP64MoETransformer(cfg)
    cache = model.create_kv_cache(batch_size=1)
    rng = np.random.default_rng(19)
    for t in range(4):
        k_t = rng.normal(size=(1, 1, 1, cfg.head_dim)).astype(np.float32)
        v_t = rng.normal(size=(1, 1, 1, cfg.head_dim)).astype(np.float32)
        k_view, v_view = cache.update(0, k_t, v_t)
        prefix = (slice(None), slice(None), slice(t + 1))
        np.testing.assert_array_equal(k_view, cache.layers[0].k.unpack(prefix))
        np.testing.assert_array_equal(v_view, cache.layers[0].v.unpack(prefix))

    # Verify missing .peak and shape mismatch errors when loading INT4 checkpoints.
    ckpt = model.save_checkpoint(tmp_path / "int4_ckpt")
    npz_path = ckpt / "weights_fp64.npz"
    with np.load(npz_path) as data:
        payload = {k: data[k] for k in data.files}
    payload_no_peak = {k: v for k, v in payload.items() if k != "embed_tokens.peak"}
    np.savez(npz_path, **payload_no_peak)
    with pytest.raises(KeyError, match="embed_tokens.peak"):
        FP64MoETransformer.load_checkpoint(ckpt)

    payload_bad_shape = dict(payload)
    payload_bad_shape["embed_tokens"] = np.zeros((2, 2), dtype=np.uint8)
    np.savez(npz_path, **payload_bad_shape)
    with pytest.raises(ValueError, match="embed_tokens"):
        FP64MoETransformer.load_checkpoint(ckpt)


@pytest.mark.parametrize(
    ("precision", "dtype", "lr"),
    [
        ("fp16", np.float16, 1e5),
        ("fp32", np.float32, 1e38),
    ],
)
def test_fp64_adamw_non_packed_overflow_keeps_finite_residual(precision, dtype, lr) -> None:
    p = np.full((2, 4), np.finfo(dtype).max * dtype(0.9), dtype=dtype)
    opt = FP64AdamW({"p": p}, lr=lr, precision=precision, weight_decay=0.0, max_grad_norm=None)
    grad = np.full((2, 4), -1.0, dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        opt.step({"p": grad})
    assert np.all(np.isfinite(opt.comp["p"]))
    np.testing.assert_array_equal(opt.comp["p"], np.zeros_like(opt.comp["p"]))


def test_compute_kl_distillation_loss_preserves_fp32_dtype() -> None:
    rng = np.random.default_rng(42)
    student_f32 = rng.normal(size=(2, 3, 16)).astype(np.float32)
    teacher_f32 = rng.normal(size=(2, 3, 16)).astype(np.float32)
    loss_f32, d_student_f32 = compute_kl_distillation_loss(student_f32, teacher_f32, temperature=2.5)
    assert np.isfinite(loss_f32)
    assert d_student_f32.dtype == np.float32

    loss_f64, d_student_f64 = compute_kl_distillation_loss(
        student_f32.astype(np.float64), teacher_f32.astype(np.float64), temperature=2.5
    )
    assert np.isfinite(loss_f64)
    assert d_student_f64.dtype == np.float64
