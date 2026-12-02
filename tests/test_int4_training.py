import numpy as np
import pytest

from fp64_moe import BACKEND, FP64AdamW, FP64MoETransformer, ModelConfig, TokiPonaTokenizer, train_step
from fp64_moe.quantization import PackedInt4, pack_int4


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
