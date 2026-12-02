from __future__ import annotations

import json

import numpy as np
import pytest

from fp64_moe import (
    FP64AdamW,
    FP64MoETransformer,
    LayerKVCache,
    ModelConfig,
    MoEConfig,
    SpeculativeConfig,
    SpeculativeDecoder,
    autoregressive_generate,
    train_step,
)
from fp64_moe.config import QUANTIZED_PRECISIONS, Precision
from fp64_moe.ops import rmsnorm_forward
from fp64_moe.quantization import quantize


@pytest.mark.parametrize(
    ("precision", "storage_dtype"),
    [("fp32", np.float32), ("fp16", np.float16)]
    + [(precision, np.float32) for precision in QUANTIZED_PRECISIONS],
)
def test_lower_precision_training_and_checkpoint(tmp_path, precision: Precision, storage_dtype: type) -> None:
    config = ModelConfig(
        precision=precision, vocab_size=32, hidden_dim=16, num_layers=1,
        num_heads=2, num_kv_heads=1, max_seq_len=16,
        moe=MoEConfig(num_experts=3, num_experts_per_tok=2, expert_hidden_dim=16,
                      router_jitter_noise=0.1),
    )
    model = FP64MoETransformer(config)
    inputs, targets = [[1, 2, 3]], [[2, 3, 4]]
    parameters = model.named_parameters()
    assert all(p.dtype == storage_dtype for p in parameters.values())
    _, grads = model.forward_with_loss(inputs, targets)
    assert grads.keys() == parameters.keys()
    assert all(g.dtype == np.float32 and np.isfinite(g).all() for g in grads.values())

    optimizer = FP64AdamW(parameters)
    before = model.embed_tokens.copy()
    result = train_step(model, optimizer, inputs, targets)
    assert np.isfinite(result.total_loss)
    assert not np.array_equal(before, model.embed_tokens)
    if precision in QUANTIZED_PRECISIONS:
        np.testing.assert_array_equal(model.embed_tokens, quantize(model.embed_tokens, precision))
    for state in (optimizer.m, optimizer.v, optimizer.comp):
        assert all(array.dtype == np.float32 for array in state.values())

    cache = model.create_kv_cache()
    assert cache.layers[0].k.dtype == cache.layers[0].v.dtype == storage_dtype
    model.forward([[1, 2]], kv_cache=cache)
    if precision in QUANTIZED_PRECISIONS:
        for values in (cache.layers[0].k, cache.layers[0].v):
            populated = values[:, :, :cache.seq_len]
            np.testing.assert_array_equal(populated, quantize(populated, precision))
    cached = model.forward([[3]], kv_cache=cache, start_pos=2).logits
    full = model.forward(inputs).logits
    assert full.dtype == np.float32
    np.testing.assert_allclose(cached[:, -1], full[:, -1], rtol=1e-5, atol=1e-6)

    checkpoint = model.save_checkpoint(tmp_path)
    restored = FP64MoETransformer.load_checkpoint(checkpoint)
    assert restored.config.precision == precision
    np.testing.assert_array_equal(restored.forward(inputs).logits, full)
    converted = FP64MoETransformer.load_checkpoint(checkpoint, precision="fp64")
    np.testing.assert_array_equal(converted.embed_tokens, model.embed_tokens)
    assert converted.embed_tokens.dtype == np.float64


def test_legacy_checkpoint_defaults_to_fp64(tmp_path) -> None:
    model = FP64MoETransformer(ModelConfig.tiny_draft())
    checkpoint = model.save_checkpoint(tmp_path)
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text())
    del config["precision"]
    config_path.write_text(json.dumps(config))
    loaded = FP64MoETransformer.load_checkpoint(checkpoint)
    assert loaded.embed_tokens.dtype == np.float64
    np.testing.assert_array_equal(loaded.embed_tokens, model.embed_tokens)


@pytest.mark.parametrize("precision", ["fp32", "fp16", *QUANTIZED_PRECISIONS])
def test_lower_precision_speculative_decoding(precision: Precision) -> None:
    config = ModelConfig(
        precision=precision, vocab_size=32, hidden_dim=16, num_layers=1,
        num_heads=2, num_kv_heads=1, max_seq_len=32, dense_intermediate_dim=24, moe=None,
    )
    target = FP64MoETransformer(config)
    draft = FP64MoETransformer(ModelConfig.from_dict({**config.to_dict(), "seed": 101}))
    decoder = SpeculativeDecoder(target, draft)
    prompt = [1, 2, 3]

    greedy, _ = decoder.generate(prompt, max_new_tokens=8)
    baseline, _ = autoregressive_generate(target, prompt, max_new_tokens=8)
    assert greedy == baseline

    tokens, stats = decoder.generate(
        prompt, max_new_tokens=8, config=SpeculativeConfig(
            temperature=0.8, top_k=16, top_p=0.9, seed=123,
        ),
    )
    assert len(tokens) == 8
    assert stats.max_prob_sum_drift < 1e-14


@pytest.mark.parametrize(
    ("precision", "expected"), [
        ("fp8", [448, 1, 0.125, 0]),
        ("fp4", [6, 3, 0.5, 0]),
        ("int2", [3, 1, 1, 1]),
        ("int1", [1, 1, 1, 1]),
    ],
)
def test_scaled_quantization_levels(precision: Precision, expected: list[float]) -> None:
    peak = expected[0]
    raw = np.array([[peak, -peak * 0.49, 0.48, 0.0], [0, 0, 0, 0]], dtype=np.float32)
    if precision == "fp8":
        raw[0, 1:3] = [-1.04, 0.127]
    expected[1] *= -1
    np.testing.assert_allclose(quantize(raw, precision), [expected, [0, 0, 0, 0]])


@pytest.mark.parametrize("precision", QUANTIZED_PRECISIONS)
def test_checkpoint_can_be_converted_to_low_bit(tmp_path, precision: Precision) -> None:
    model = FP64MoETransformer(ModelConfig(
        vocab_size=32, hidden_dim=16, num_layers=1, num_heads=2, num_kv_heads=1,
        max_seq_len=16, dense_intermediate_dim=16, moe=None,
    ))
    path = model.save_checkpoint(tmp_path)
    converted = FP64MoETransformer.load_checkpoint(path, precision=precision)
    assert converted.config.precision == precision
    for name, weights in model.named_parameters().items():
        expected = quantize(weights.astype(np.float32), precision)
        np.testing.assert_array_equal(converted.named_parameters()[name], expected)


def test_rmsnorm_non_fp64_preserves_fp32_dtype() -> None:
    x = np.array([[1.0, -2.0, 3.0, -4.0]], dtype=np.float32)
    w = np.ones((4,), dtype=np.float32)
    out, inv_rms = rmsnorm_forward(x, w, eps=1e-6)
    assert out.dtype == np.float32
    assert inv_rms.dtype == np.float32


def test_fp64_adamw_default_precision_preserves_quantization() -> None:
    config = ModelConfig(
        precision="fp8", vocab_size=32, hidden_dim=16, num_layers=1,
        num_heads=2, num_kv_heads=1, max_seq_len=16, dense_intermediate_dim=24, moe=None,
    )
    model = FP64MoETransformer(config)
    params = model.named_parameters()
    optimizer = FP64AdamW(params, lr=1e-2, compensated_update=False, precision="fp8")
    assert optimizer.comp == {}

    _, grads = model.forward_with_loss([[1, 2, 3]], [[2, 3, 4]])
    before = model.embed_tokens.copy()
    grad_norm = optimizer.step(grads)
    assert np.isfinite(grad_norm)
    assert not np.array_equal(before, model.embed_tokens)
    for name, arr in params.items():
        np.testing.assert_array_equal(arr, quantize(arr, "fp8"), err_msg=f"{name} lost fp8 quantization")


def test_int4_kv_cache_lazy_shadow_buffer_growth() -> None:
    cache = LayerKVCache(
        batch_size=1,
        max_seq_len=150,
        num_kv_heads=2,
        head_dim=8,
        dtype=np.float32,
        packed=True,
    )
    assert cache._unpacked_capacity == 64
    assert cache._k_unpacked is not None and cache._k_unpacked.shape[2] == 64
    assert cache._v_unpacked is not None and cache._v_unpacked.shape[2] == 64

    rng = np.random.default_rng(123)
    k1 = rng.normal(size=(1, 64, 2, 8)).astype(np.float32)
    v1 = rng.normal(size=(1, 64, 2, 8)).astype(np.float32)
    cache.append(k1, v1)
    assert cache._unpacked_capacity == 64

    # Crossing 64 tokens doubles capacity to 128 while preserving prior unpacked tokens.
    k2 = rng.normal(size=(1, 1, 2, 8)).astype(np.float32)
    v2 = rng.normal(size=(1, 1, 2, 8)).astype(np.float32)
    k_out, v_out = cache.append(k2, v2)
    assert cache._unpacked_capacity == 128
    assert k_out.shape == (1, 2, 65, 8)

    # Growing past 128 clamps to max_seq_len (150).
    k3 = rng.normal(size=(1, 70, 2, 8)).astype(np.float32)
    v3 = rng.normal(size=(1, 70, 2, 8)).astype(np.float32)
    k_out, v_out = cache.append(k3, v3)
    assert cache._unpacked_capacity == 150
    assert k_out.shape == (1, 2, 135, 8)
    np.testing.assert_array_equal(k_out, cache.k.unpack((slice(None), slice(None), slice(0, 135))))
    np.testing.assert_array_equal(v_out, cache.v.unpack((slice(None), slice(None), slice(0, 135))))
