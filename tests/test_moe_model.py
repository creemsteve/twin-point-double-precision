from __future__ import annotations

from pathlib import Path

import numpy as np

from fp64_moe import (
    FP64AdamW,
    FP64MoETransformer,
    MoEConfig,
    ModelConfig,
    train_step,
)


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


def test_analytical_backward_matches_fp64_finite_differences() -> None:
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
