from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fp64_moe import attention
from fp64_moe import (
    FP64AdamW,
    FP64MoETransformer,
    LayerKVCache,
    MoEConfig,
    ModelConfig,
    ServerConfig,
    SpeculativeConfig,
    compute_kl_distillation_loss,
    train_step,
)
from fp64_moe.moe import FP64MoELayer
from fp64_moe.ops import FP64PrecisionTracker, precompute_rope_tables


def _tiny_test_config(moe: bool = True, tied: bool = True) -> ModelConfig:
    return ModelConfig(
        name="test-fp64-moe",
        vocab_size=32,
        hidden_dim=16,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=64,
        rms_norm_eps=1e-12,
        tie_word_embeddings=tied,
        dense_intermediate_dim=24,
        moe=(
            MoEConfig(
                num_experts=4,
                num_experts_per_tok=2,
                num_shared_experts=1,
                expert_hidden_dim=20,
                aux_loss_coef=0.05,
                router_z_loss_coef=0.01,
            )
            if moe
            else None
        ),
        seed=17,
    )


def test_all_parameters_and_outputs_are_fp64() -> None:
    model = FP64MoETransformer(_tiny_test_config(moe=True))
    for name, arr in model.named_parameters().items():
        assert arr.dtype == np.float64, f"Parameter {name} is {arr.dtype}"

    out = model.forward([[1, 5, 9, 12]])
    assert out.logits.dtype == np.float64
    assert out.logits.shape == (1, 4, 32)
    assert out.expert_counts is not None
    assert int(np.sum(out.expert_counts)) == 2 * 4 * 2  # layers * tokens * top_k


def test_kv_cache_matches_full_forward_to_fp64_precision() -> None:
    model = FP64MoETransformer(_tiny_test_config(moe=True))
    tokens = [1, 7, 3, 19, 11, 4]

    full_out = model.forward([tokens], kv_cache=None, start_pos=0)

    kv = model.create_kv_cache(batch_size=1)
    prefix_out = model.forward([tokens[:3]], kv_cache=kv, start_pos=0)
    step1_out = model.forward([[tokens[3]]], kv_cache=kv, start_pos=3)
    batch2_out = model.forward([tokens[4:]], kv_cache=kv, start_pos=4)

    cached_logits = np.concatenate(
        [prefix_out.logits, step1_out.logits, batch2_out.logits], axis=1
    )
    np.testing.assert_allclose(cached_logits, full_out.logits, rtol=1e-13, atol=1e-13)

    # Verify rollback + re-evaluation produces identical logits
    kv.truncate(3)
    assert kv.seq_len == 3
    replay_out = model.forward([tokens[3:]], kv_cache=kv, start_pos=3)
    np.testing.assert_allclose(replay_out.logits, full_out.logits[:, 3:, :], rtol=1e-13, atol=1e-13)


def test_checkpoint_roundtrip_bit_exact(tmp_path: Path) -> None:
    model = FP64MoETransformer(_tiny_test_config(moe=True, tied=False))
    ckpt_dir = model.save_checkpoint(tmp_path / "ckpt")
    loaded = FP64MoETransformer.load_checkpoint(ckpt_dir)

    for k, v in model.named_parameters().items():
        np.testing.assert_array_equal(v, loaded.named_parameters()[k])

    out1 = model.forward([[1, 2, 3, 4]]).logits
    out2 = loaded.forward([[1, 2, 3, 4]]).logits
    np.testing.assert_allclose(out1, out2, rtol=0.0, atol=1e-15)


def test_moe_capacity_factor_drops_excess_tokens() -> None:
    cfg = _tiny_test_config(moe=True)
    assert cfg.moe is not None
    cfg.moe.capacity_factor = 0.5
    model = FP64MoETransformer(cfg)
    out = model.forward([[1, 2, 3, 4, 5, 6, 7, 8]])
    assert out.dropped_tokens > 0


@pytest.mark.parametrize("tile_bytes", [32 * 1024**2, 2 * 4 * 4 * 8], ids=["dense", "tiled"])
def test_analytical_backward_matches_fp64_finite_differences(monkeypatch, tile_bytes: int) -> None:
    monkeypatch.setattr(attention, "_TRAINING_ATTENTION_TILE_BYTES", tile_bytes)
    # Disable capacity dropping and use fixed routing indices by choosing small perturbation eps
    model = FP64MoETransformer(_tiny_test_config(moe=True, tied=True))
    ids = np.array([[1, 4, 9, 13]], dtype=np.int64)
    tgt = np.array([[4, 9, 13, 2]], dtype=np.int64)

    _, grads = model.forward_with_loss(ids, tgt, include_aux_loss=True)

    params = model.named_parameters()
    eps = 1e-6
    rng = np.random.default_rng(99)

    # Check representative indices across every parameter group (embed, norm, attn, router, experts, shared)
    check_keys = [
        "embed_tokens",
        "norm_f_w",
        "blocks.0.norm1_w",
        "blocks.0.attn.wq",
        "blocks.0.attn.wk",
        "blocks.0.attn.wv",
        "blocks.0.attn.wo",
        "blocks.0.ffn.router_w",
        "blocks.0.ffn.shared_experts.0.w_gate",
        "blocks.0.ffn.shared_experts.0.w_down",
        "blocks.1.ffn.experts.0.w_up",
        "blocks.1.ffn.experts.1.w_down",
    ]

    for key in check_keys:
        arr = params[key]
        g_arr = grads[key]
        # Pick 3 indices where gradient is non-zero (or random if sparse expert)
        flat_indices = rng.choice(arr.size, size=min(3, arr.size), replace=False)
        for flat_idx in flat_indices:
            idx = np.unravel_index(int(flat_idx), arr.shape)
            orig = float(arr[idx])

            arr[idx] = orig + eps
            m_plus, _ = model.forward_with_loss(ids, tgt, include_aux_loss=True)
            arr[idx] = orig - eps
            m_minus, _ = model.forward_with_loss(ids, tgt, include_aux_loss=True)
            arr[idx] = orig

            fd_grad = (m_plus["total_loss"] - m_minus["total_loss"]) / (2.0 * eps)
            ana_grad = float(g_arr[idx])
            np.testing.assert_allclose(
                ana_grad,
                fd_grad,
                rtol=1e-7,
                atol=1e-9,
                err_msg=f"Gradient mismatch at {key}{idx}: ana={ana_grad}, fd={fd_grad}",
            )


def test_fp64_adamw_training_decreases_loss() -> None:
    model = FP64MoETransformer(_tiny_test_config(moe=True))
    opt = FP64AdamW(model.named_parameters(), lr=5e-3, weight_decay=0.0)
    ids = np.array([[1, 3, 5, 7, 9, 11]], dtype=np.int64)
    tgt = np.array([[3, 5, 7, 9, 11, 2]], dtype=np.int64)

    losses = []
    for _ in range(10):
        res = train_step(model, opt, ids, tgt)
        losses.append(res.ce_loss)
    assert losses[-1] < losses[0]


def test_tiled_attention_matches_dense_forward_and_backward(monkeypatch) -> None:
    model = FP64MoETransformer(_tiny_test_config(moe=True, tied=True))
    ids = np.array([[1, 4, 9, 13, 7, 2]], dtype=np.int64)
    tgt = np.array([[4, 9, 13, 7, 2, 5]], dtype=np.int64)

    dense_metrics, dense_grads = model.forward_with_loss(ids, tgt, include_aux_loss=True)

    # Force 2-row tiles so causal key/value slicing spans multiple tiles.
    monkeypatch.setattr(attention, "_TRAINING_ATTENTION_TILE_BYTES", 2 * 4 * 6 * 8)
    tiled_metrics, tiled_grads = model.forward_with_loss(ids, tgt, include_aux_loss=True)

    for key in dense_metrics:
        assert tiled_metrics[key] == pytest.approx(dense_metrics[key], rel=1e-13, abs=1e-13)
    for key, dense_grad in dense_grads.items():
        np.testing.assert_allclose(tiled_grads[key], dense_grad, rtol=1e-13, atol=1e-13)


def test_last_only_forward_matches_full_last_token_and_seq_len_guard() -> None:
    model = FP64MoETransformer(_tiny_test_config(moe=True))
    ids = [[1, 5, 9, 12, 3]]
    full = model.forward(ids, last_only=False)
    last = model.forward(ids, last_only=True)
    assert last.logits.shape == (1, 1, model.config.vocab_size)
    np.testing.assert_allclose(last.logits, full.logits[:, -1:, :], rtol=1e-14, atol=1e-14)

    too_long = np.ones((1, model.config.max_seq_len + 1), dtype=np.int64)
    with pytest.raises(ValueError, match="max_seq_len"):
        model.forward_with_loss(too_long, too_long)


def test_fp64_adamw_skips_non_finite_gradients() -> None:
    model = FP64MoETransformer(_tiny_test_config(moe=False))
    params = model.named_parameters()
    opt = FP64AdamW(params, lr=1e-3, max_grad_norm=1.0)
    before = {k: v.copy() for k, v in params.items()}

    grads = {k: np.zeros_like(v) for k, v in params.items()}
    grads["embed_tokens"][0, 0] = np.inf
    norm_inf = opt.step(grads)
    assert not np.isfinite(norm_inf)
    assert opt.step_count == 0
    for k, v in params.items():
        np.testing.assert_array_equal(v, before[k])

    grads["embed_tokens"][0, 0] = np.nan
    norm_nan = opt.step(grads)
    assert np.isnan(norm_nan)
    assert opt.step_count == 0
    for k, v in params.items():
        np.testing.assert_array_equal(v, before[k])


def test_kl_distillation_loss_supports_2d_and_3d_logits() -> None:
    rng = np.random.default_rng(42)
    student_3d = rng.normal(size=(2, 3, 7)).astype(np.float64)
    teacher_3d = rng.normal(size=(2, 3, 7)).astype(np.float64)

    loss_3d, grad_3d = compute_kl_distillation_loss(student_3d, teacher_3d, temperature=2.0)
    loss_2d, grad_2d = compute_kl_distillation_loss(
        student_3d.reshape(6, 7), teacher_3d.reshape(6, 7), temperature=2.0
    )
    assert loss_2d == pytest.approx(loss_3d, rel=1e-14, abs=1e-14)
    np.testing.assert_allclose(grad_2d, grad_3d.reshape(6, 7), rtol=1e-14, atol=1e-14)

    # Zero KL when student matches teacher.
    zero_loss, zero_grad = compute_kl_distillation_loss(teacher_3d, teacher_3d, temperature=1.5)
    assert zero_loss == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_allclose(zero_grad, 0.0, atol=1e-15)


def test_analytical_backward_with_router_jitter_noise() -> None:
    cfg = _tiny_test_config(moe=True, tied=True)
    assert cfg.moe is not None
    cfg.moe.router_jitter_noise = 0.2
    model = FP64MoETransformer(cfg)
    ids = np.array([[1, 4, 9, 13]], dtype=np.int64)
    tgt = np.array([[4, 9, 13, 2]], dtype=np.int64)

    model.rng = np.random.default_rng(123)
    _, grads = model.forward_with_loss(ids, tgt, include_aux_loss=True)

    params = model.named_parameters()
    eps = 1e-6
    rng = np.random.default_rng(77)
    for key in (
        "embed_tokens",
        "blocks.0.attn.wq",
        "blocks.0.ffn.router_w",
        "blocks.0.ffn.shared_experts.0.w_gate",
        "blocks.1.ffn.experts.0.w_up",
    ):
        arr = params[key]
        g_arr = grads[key]
        for flat_idx in rng.choice(arr.size, size=min(3, arr.size), replace=False):
            idx = np.unravel_index(int(flat_idx), arr.shape)
            orig = float(arr[idx])

            arr[idx] = orig + eps
            model.rng = np.random.default_rng(123)
            m_plus, _ = model.forward_with_loss(ids, tgt, include_aux_loss=True)
            arr[idx] = orig - eps
            model.rng = np.random.default_rng(123)
            m_minus, _ = model.forward_with_loss(ids, tgt, include_aux_loss=True)
            arr[idx] = orig

            fd_grad = (m_plus["total_loss"] - m_minus["total_loss"]) / (2.0 * eps)
            np.testing.assert_allclose(
                float(g_arr[idx]),
                fd_grad,
                rtol=1e-7,
                atol=1e-9,
                err_msg=f"Jitter gradient mismatch at {key}{idx}",
            )


def test_uncached_attention_causal_mask_with_start_pos_and_cache_guards() -> None:
    cfg = _tiny_test_config(moe=False)
    model = FP64MoETransformer(cfg)
    attn = model.blocks[0].attn
    cos_tab, sin_tab = precompute_rope_tables(cfg.max_seq_len, cfg.head_dim or 4, cfg.rope_theta)
    rng = np.random.default_rng(5)
    x = rng.normal(size=(1, 4, cfg.hidden_dim)).astype(np.float64)

    out, _ = attn.forward(x, cos_tab, sin_tab, kv_cache=None, start_pos=3)
    x_mod = x.copy()
    x_mod[:, 3, :] += 2.5
    out_mod, _ = attn.forward(x_mod, cos_tab, sin_tab, kv_cache=None, start_pos=3)
    # Causal mask must prevent future token 6 from influencing positions 3..5.
    np.testing.assert_allclose(out_mod[:, :3, :], out[:, :3, :], rtol=0.0, atol=1e-14)
    assert not np.allclose(out_mod[:, 3, :], out[:, 3, :])

    kv = model.create_kv_cache(batch_size=1)
    with pytest.raises(ValueError, match="seq_len"):
        attn.forward(x, cos_tab, sin_tab, kv_cache=kv, start_pos=2)
    with pytest.raises(ValueError, match="return_state"):
        attn.forward(x, cos_tab, sin_tab, kv_cache=kv, start_pos=0, return_state=True)


def test_layer_kv_cache_validation_and_layout() -> None:
    cache = LayerKVCache(batch_size=2, max_seq_len=8, num_kv_heads=2, head_dim=4)
    assert cache.k.shape == (2, 2, 8, 4)

    k_ok = np.ones((2, 3, 2, 4), dtype=np.float64)
    v_ok = np.ones((2, 3, 2, 4), dtype=np.float64)
    k_pref, v_pref = cache.append(k_ok, v_ok)
    assert k_pref.shape == (2, 2, 3, 4)
    assert v_pref.shape == (2, 2, 3, 4)
    assert cache.seq_len == 3

    with pytest.raises(ValueError, match="Expected KV shape"):
        cache.append(np.ones((1, 2, 2, 4)), np.ones((1, 2, 2, 4)))
    with pytest.raises(ValueError, match="k_new shape"):
        cache.append(np.ones((2, 2, 2, 4)), np.ones((2, 1, 2, 4)))


def test_kl_distillation_loss_neg_inf_and_validation() -> None:
    teacher = np.array([[1.0, -np.inf, 0.5]], dtype=np.float64)
    student = np.array([[0.2, -np.inf, 1.3]], dtype=np.float64)
    loss, grad = compute_kl_distillation_loss(student, teacher, temperature=1.5)
    assert np.isfinite(loss)
    assert np.all(np.isfinite(grad))
    assert grad[0, 1] == 0.0

    for bad_temp in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="temperature"):
            compute_kl_distillation_loss(student, teacher, temperature=bad_temp)
    with pytest.raises(ValueError, match="shape"):
        compute_kl_distillation_loss(student, np.zeros((1, 2)), temperature=1.0)
    with pytest.raises(ValueError, match="at least one token"):
        compute_kl_distillation_loss(np.zeros((0, 3)), np.zeros((0, 3)), temperature=1.0)


def test_fp64_adamw_large_fp32_grad_norm_avoids_overflow() -> None:
    p = np.ones((4,), dtype=np.float32)
    opt = FP64AdamW({"p": p}, lr=1e-3, max_grad_norm=1.0)
    g = np.full((4,), 1e20, dtype=np.float32)
    norm = opt.step({"p": g})
    assert np.isfinite(norm)
    assert norm == pytest.approx(2e20, rel=1e-6)
    assert opt.step_count == 1
    assert np.all(np.isfinite(p))
    assert not np.array_equal(p, np.ones((4,), dtype=np.float32))


def test_moe_single_token_fast_path_matches_batched_stats() -> None:
    moe_cfg = MoEConfig(
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        expert_hidden_dim=16,
        capacity_factor=0.5,
    )
    layer = FP64MoELayer(16, moe_cfg, 0.02, np.random.default_rng(11))
    x1 = np.random.default_rng(12).normal(size=(1, 1, 16)).astype(np.float64)
    out1, stats1, st1 = layer.forward(x1, return_state=True)
    assert out1.shape == (1, 1, 16)
    assert stats1.dropped_tokens == 0
    assert int(np.sum(stats1.expert_counts)) == 2
    assert st1 is not None

    # Compare against feeding identical duplicate tokens in a batch where capacity >= 2
    moe_nocap = MoEConfig(
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        expert_hidden_dim=16,
        capacity_factor=None,
    )
    layer2 = FP64MoELayer(16, moe_nocap, 0.02, np.random.default_rng(11))
    out_single, stats_single, _ = layer2.forward(x1, return_state=False)
    out_batch, stats_batch, _ = layer2.forward(np.concatenate([x1, x1], axis=0), return_state=False)
    np.testing.assert_allclose(out_single[0], out_batch[0], rtol=1e-14, atol=1e-14)
    assert stats_single.aux_loss == pytest.approx(stats_batch.aux_loss, rel=1e-14, abs=1e-14)
    assert stats_single.z_loss == pytest.approx(stats_batch.z_loss, rel=1e-14, abs=1e-14)
    assert stats_single.mean_router_entropy == pytest.approx(
        stats_batch.mean_router_entropy, rel=1e-14, abs=1e-14
    )


def test_config_and_model_input_validation() -> None:
    for bad_temp in (-0.1, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="temperature"):
            SpeculativeConfig(temperature=bad_temp)

    for kwargs in (
        {"num_heads": 0},
        {"num_kv_heads": 0},
        {"hidden_dim": 0},
        {"head_dim": 0},
        {"max_seq_len": 0},
        {"vocab_size": 0},
        {"num_layers": 0},
        {"rope_theta": 0.0},
        {"rope_theta": -1.0},
        {"rope_theta": np.inf},
        {"moe": None, "dense_intermediate_dim": 0},
        {"init_std": -0.1},
        {"init_std": np.nan},
    ):
        with pytest.raises(ValueError):
            ModelConfig(**kwargs)

    # Explicit head_dim does not require hidden_dim % num_heads == 0.
    explicit_hd = ModelConfig(
        vocab_size=32,
        hidden_dim=18,
        num_layers=1,
        num_heads=4,
        num_kv_heads=2,
        head_dim=6,
        max_seq_len=16,
        moe=None,
    )
    assert explicit_hd.head_dim == 6
    explicit_model = FP64MoETransformer(explicit_hd)
    assert explicit_model.forward([[1, 2, 3]]).logits.shape == (1, 3, 32)

    with pytest.raises(ValueError, match="top_k"):
        SpeculativeConfig(top_k=-1)
    with pytest.raises(ValueError, match="draft_steps"):
        SpeculativeConfig(draft_steps=2, adaptive_draft_steps=True, min_draft_steps=3, max_draft_steps=8)
    assert SpeculativeConfig(
        draft_steps=10, adaptive_draft_steps=True, min_draft_steps=1, max_draft_steps=8
    ).draft_steps == 10
    with pytest.raises(ValueError, match="max_concurrent_requests"):
        ServerConfig(max_concurrent_requests=0)
    assert ServerConfig().max_concurrent_requests is None

    with pytest.raises(ValueError, match="expert_hidden_dim"):
        MoEConfig(expert_hidden_dim=0)
    for bad_cf in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="capacity_factor"):
            MoEConfig(capacity_factor=bad_cf)

    model = FP64MoETransformer(_tiny_test_config(moe=False))
    kv = model.create_kv_cache(batch_size=1)
    model.forward([[1, 2]], kv_cache=kv, start_pos=0)
    kv.rollback(0)
    assert kv.seq_len == 2
    with pytest.raises(ValueError, match="n_tokens"):
        kv.rollback(-1)

    with pytest.raises(ValueError, match="start_pos"):
        model.forward([[1, 2]], start_pos=-1)
    with pytest.raises(ValueError, match="non-empty"):
        model.forward([[]])
    with pytest.raises(ValueError, match="Token IDs"):
        model.forward([[model.config.vocab_size]])
    with pytest.raises(ValueError, match="Token IDs"):
        model.forward([[-1]])
    with pytest.raises(ValueError, match="shape"):
        model.forward_with_loss([[1, 2]], [[1, 2, 3]])


def test_forward_with_loss_rejects_out_of_range_targets_upfront(monkeypatch: pytest.MonkeyPatch) -> None:
    model = FP64MoETransformer(_tiny_test_config(moe=False))
    # Negative targets remain valid ignore indices.
    metrics, _ = model.forward_with_loss([[1, 2]], [[-100, 3]])
    assert np.isfinite(metrics["ce_loss"])

    def fail_if_called(*args, **kwargs):
        raise AssertionError("forward_with_loss ran block forward before validating targets")

    monkeypatch.setattr(model.blocks[0], "forward", fail_if_called)
    with pytest.raises(ValueError, match="Target token IDs"):
        model.forward_with_loss([[1, 2]], [[1, model.config.vocab_size]])


def test_uncached_eval_tiled_attention_matches_dense(monkeypatch: pytest.MonkeyPatch) -> None:
    model = FP64MoETransformer(_tiny_test_config(moe=False))
    ids = [[1, 4, 9, 13, 7, 2]]
    dense_out = model.forward(ids, kv_cache=None)

    monkeypatch.setattr(attention, "_TRAINING_ATTENTION_TILE_BYTES", 2 * 4 * 6 * 8)
    tiled_out = model.forward(ids)
    np.testing.assert_allclose(tiled_out.logits, dense_out.logits, rtol=1e-13, atol=1e-13)


def test_moe_layer_direct_float16_input_uses_compute_dtype() -> None:
    moe_cfg = MoEConfig(
        num_experts=4,
        num_experts_per_tok=1,
        num_shared_experts=1,
        expert_hidden_dim=16,
    )
    layer = FP64MoELayer(16, moe_cfg, 0.02, np.random.default_rng(7), dtype=np.float16, precision="fp16")
    x16 = np.random.default_rng(8).normal(size=(2, 3, 16)).astype(np.float16)

    out_eval, stats_eval, st_eval = layer.forward(x16, training=False, return_state=False)
    assert out_eval.dtype == np.float32
    assert np.all(np.isfinite(out_eval))
    assert st_eval is None
    assert stats_eval.z_loss == 0.0
    assert stats_eval.mean_router_entropy == 0.0

    out_train, stats_train, st_train = layer.forward(x16, training=True, return_state=True)
    assert out_train.dtype == np.float32
    assert st_train is not None
    assert np.isfinite(stats_train.z_loss)
    d_x, grads = layer.backward(np.ones_like(out_train), st_train, include_aux_loss=True)
    assert d_x.dtype == np.float32
    assert all(g.dtype == np.float32 and np.all(np.isfinite(g)) for g in grads.values())


def test_moe_and_server_config_and_optimizer_validation() -> None:
    for kwargs in (
        {"aux_loss_coef": -0.01},
        {"aux_loss_coef": float("nan")},
        {"router_z_loss_coef": -1e-4},
        {"router_z_loss_coef": float("inf")},
        {"router_jitter_noise": -0.1},
        {"router_jitter_noise": float("nan")},
    ):
        with pytest.raises(ValueError):
            MoEConfig(**kwargs)

    for kwargs in (
        {"default_max_tokens": 0},
        {"default_draft_steps": 0},
        {"inference_timeout_s": -0.1},
        {"inference_timeout_s": float("nan")},
    ):
        with pytest.raises(ValueError):
            ServerConfig(**kwargs)
    assert ServerConfig().inference_timeout_s is None

    p = np.ones((2, 2), dtype=np.float64)
    for kwargs in (
        {"lr": -1e-3},
        {"lr": float("inf")},
        {"betas": (-0.1, 0.999)},
        {"betas": (1.0, 0.999)},
        {"betas": (0.9, 1.0)},
        {"eps": 0.0},
        {"eps": -1e-8},
        {"weight_decay": -0.01},
        {"max_grad_norm": -1.0},
    ):
        with pytest.raises(ValueError):
            FP64AdamW({"p": p}, **kwargs)
    # max_grad_norm=0.0 remains valid and disables clipping.
    opt_zero_clip = FP64AdamW({"p": p}, lr=1e-3, max_grad_norm=0.0)
    assert opt_zero_clip.max_grad_norm == 0.0


def test_fp64_adamw_variance_overflow_clamps_v_hat_when_bc2_lt_1() -> None:
    p = np.ones((2, 2), dtype=np.float32)
    opt = FP64AdamW({"p": p}, lr=1e-3, betas=(0.9, 0.999), max_grad_norm=None)
    # Step 1 has bc2 = 0.001; g^2 overflows float32 max and v / bc2 would re-overflow without clamping.
    big_grad = np.full((2, 2), 1e20, dtype=np.float32)
    norm = opt.step({"p": big_grad})
    assert np.isfinite(norm)
    assert np.all(np.isfinite(p))
    assert np.all(np.isfinite(opt.v["p"]))
    # Subsequent normal step must also stay finite.
    opt.step({"p": np.ones((2, 2), dtype=np.float32)})
    assert np.all(np.isfinite(p))


def test_kv_cache_partial_layer_rollback_and_prefill_tiling(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _tiny_test_config(moe=False)
    model = FP64MoETransformer(cfg)
    cache = model.create_kv_cache(batch_size=1)
    k0 = np.zeros((1, 2, cfg.num_kv_heads, cfg.head_dim), dtype=np.float64)
    v0 = np.zeros((1, 2, cfg.num_kv_heads, cfg.head_dim), dtype=np.float64)
    cache.update(0, k0, v0)
    # Truncating to a length > layer 1's seq_len must fail atomically without mutating layer 0.
    with pytest.raises(ValueError, match="layer 1"):
        cache.truncate(1)
    assert cache.layers[0].seq_len == 2
    assert cache.layers[1].seq_len == 0
    # Rolling back by the partial update length restores all layers to 0.
    cache.rollback(2)
    assert all(layer.seq_len == 0 for layer in cache.layers)

    # Cached multi-token prefill tiling must match uncached forward.
    ids = [[1, 3, 5, 7, 9, 11]]
    ref_out = model.forward(ids, kv_cache=None)
    monkeypatch.setattr(attention, "_TRAINING_ATTENTION_TILE_BYTES", 2 * 4 * 6 * 8)
    tiled_cache = model.create_kv_cache(batch_size=1)
    tiled_out = model.forward(ids, kv_cache=tiled_cache, start_pos=0)
    np.testing.assert_allclose(tiled_out.logits, ref_out.logits, rtol=1e-13, atol=1e-13)


def test_moe_top1_argmax_tie_breaking_matches_argsort() -> None:
    moe_cfg = MoEConfig(
        num_experts=4,
        num_experts_per_tok=1,
        num_shared_experts=0,
        expert_hidden_dim=8,
    )
    layer = FP64MoELayer(8, moe_cfg, 0.02, np.random.default_rng(3))
    # Zero router weights force exact probability ties across all experts,
    # verifying np.argmax picks expert 0 just like stable negative argsort.
    layer.router_w[...] = 0.0
    x = np.random.default_rng(4).normal(size=(2, 3, 8)).astype(np.float64)
    _, stats_batch, _ = layer.forward(x, return_state=False)
    _, stats_single, _ = layer.forward(x[:1, :1, :], return_state=False)
    assert stats_batch.expert_counts.tolist() == [6, 0, 0, 0]
    assert stats_single.expert_counts.tolist() == [1, 0, 0, 0]


def test_kv_cache_rollback_with_mid_layer_skew() -> None:
    cfg = _tiny_test_config(moe=False)
    model = FP64MoETransformer(cfg)
    cache = model.create_kv_cache(batch_size=1)
    k3 = np.zeros((1, 3, cfg.num_kv_heads, cfg.head_dim), dtype=np.float64)
    v3 = np.zeros((1, 3, cfg.num_kv_heads, cfg.head_dim), dtype=np.float64)
    k1 = np.zeros((1, 1, cfg.num_kv_heads, cfg.head_dim), dtype=np.float64)
    v1 = np.zeros((1, 1, cfg.num_kv_heads, cfg.head_dim), dtype=np.float64)
    cache.update(0, k3, v3)
    cache.update(1, k1, v1)

    # Rolling back 1 token from max seq_len=3 targets 2: layer 0 -> 2, layer 1 stays at 1.
    cache.rollback(1)
    assert cache.layers[0].seq_len == 2
    assert cache.layers[1].seq_len == 1

    # Rolling back past max seq_len must fail atomically without mutating any layer.
    with pytest.raises(ValueError, match="Invalid rollback"):
        cache.rollback(3)
    assert cache.layers[0].seq_len == 2
    assert cache.layers[1].seq_len == 1


def test_fused_qkv_and_gate_up_live_views_and_eval_aux_loss() -> None:
    cfg = _tiny_test_config(moe=True)
    model = FP64MoETransformer(cfg)
    blk = model.blocks[0]
    attn = blk.attn
    assert attn._w_qkv is not None
    for view in (attn.wq, attn.wk, attn.wv):
        assert view.flags["C_CONTIGUOUS"]
        assert view.flags["WRITEABLE"]
        assert np.shares_memory(view, attn._w_qkv)

    moe_layer = blk.ffn
    assert isinstance(moe_layer, FP64MoELayer)
    exp0 = moe_layer.experts[0]
    assert exp0._w_gate_up is not None
    for view in (exp0.w_gate, exp0.w_up):
        assert view.flags["C_CONTIGUOUS"]
        assert view.flags["WRITEABLE"]
        assert np.shares_memory(view, exp0._w_gate_up)

    # In-place updates through named_parameters() must immediately affect forward().
    ids = np.array([[1, 4, 7]], dtype=np.int64)
    out_before = model.forward(ids).logits.copy()
    params = model.named_parameters()
    params["blocks.0.attn.wq"][...] += 0.05
    params["blocks.0.ffn.experts.0.w_gate"][...] += 0.05
    params["blocks.0.ffn.shared_experts.0.w_up"][...] -= 0.05
    out_after = model.forward(ids).logits
    assert not np.allclose(out_before, out_after)

    # Eval mode without return_state skips aux_loss reduction.
    x = np.random.default_rng(7).normal(size=(2, 3, cfg.hidden_dim)).astype(np.float64)
    _, eval_stats, eval_st = moe_layer.forward(x, training=False, return_state=False)
    assert eval_st is None
    assert eval_stats.aux_loss == 0.0
    _, train_stats, train_st = moe_layer.forward(x, training=True, return_state=True)
    assert train_st is not None
    assert train_stats.aux_loss > 0.0


def test_precision_tracker_observe_probs_nan_and_inf() -> None:
    tracker = FP64PrecisionTracker()
    valid = np.array([[0.25, 0.75], [0.5, 0.5]], dtype=np.float64)
    drift = tracker.observe_probs(valid)
    assert drift == 0.0
    assert tracker.nan_or_inf_events == 0
    assert tracker.checks_performed == 2

    for bad_row in (
        np.array([[0.5, np.nan]], dtype=np.float64),
        np.array([[0.5, np.inf]], dtype=np.float64),
        np.array([[0.5, -np.inf]], dtype=np.float64),
        np.array([[np.inf, -np.inf]], dtype=np.float64),
    ):
        prev_events = tracker.nan_or_inf_events
        assert tracker.observe_probs(bad_row) == 0.0
        assert tracker.nan_or_inf_events == prev_events + 1
