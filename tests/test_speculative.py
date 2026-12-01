from __future__ import annotations

import numpy as np
import pytest

from fp64_moe import (
    FP64AdamW,
    FP64MoETransformer,
    MoEConfig,
    ModelConfig,
    SpeculativeConfig,
    SpeculativeDecoder,
    autoregressive_generate,
    train_step,
)


def _make_pair(aligned: bool = False) -> tuple[FP64MoETransformer, FP64MoETransformer]:
    t_cfg = ModelConfig(
        name="spec-target",
        vocab_size=64,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=128,
        moe=MoEConfig(
            num_experts=4,
            num_experts_per_tok=2,
            num_shared_experts=1,
            expert_hidden_dim=48,
        ),
        seed=42,
    )
    target = FP64MoETransformer(t_cfg)
    if aligned:
        # Train both on same small sequence so draft predicts target well
        d_cfg = ModelConfig(
            name="spec-draft-aligned",
            vocab_size=64,
            hidden_dim=16,
            num_layers=1,
            num_heads=2,
            num_kv_heads=1,
            max_seq_len=128,
            moe=None,
            dense_intermediate_dim=32,
            seed=7,
        )
        draft = FP64MoETransformer(d_cfg)
        seq = np.array([[1, 10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 2]], dtype=np.int64)
        x, y = seq[:, :-1], seq[:, 1:]
        opt_t = FP64AdamW(target.named_parameters(), lr=1e-2, weight_decay=0.0)
        opt_d = FP64AdamW(draft.named_parameters(), lr=2e-2, weight_decay=0.0)
        for _ in range(45):
            train_step(target, opt_t, x, y)
            train_step(draft, opt_d, x, y)
        return target, draft

    d_cfg = ModelConfig(
        name="spec-draft",
        vocab_size=64,
        hidden_dim=16,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        max_seq_len=128,
        moe=MoEConfig(num_experts=2, num_experts_per_tok=1, num_shared_experts=0, expert_hidden_dim=24),
        seed=99,
    )
    return target, FP64MoETransformer(d_cfg)


@pytest.mark.parametrize("draft_steps", [1, 2, 4, 7])
@pytest.mark.parametrize("prompt", [[1, 5, 9], [1, 12, 24, 36, 48]])
def test_greedy_speculative_exact_match(draft_steps: int, prompt: list[int]) -> None:
    target, draft = _make_pair(aligned=False)
    decoder = SpeculativeDecoder(target, draft)

    spec_tokens, stats = decoder.generate(
        prompt_ids=prompt,
        max_new_tokens=20,
        config=SpeculativeConfig(
            draft_steps=draft_steps,
            adaptive_draft_steps=False,
            temperature=0.0,
        ),
        eos_token_id=None,
    )
    base_tokens, _ = autoregressive_generate(
        model=target,
        prompt_ids=prompt,
        max_new_tokens=20,
        temperature=0.0,
        eos_token_id=None,
    )
    assert spec_tokens == base_tokens
    assert len(spec_tokens) == 20
    assert stats.max_prob_sum_drift < 1e-14


def test_self_draft_achieves_100_percent_acceptance() -> None:
    target, _ = _make_pair(aligned=False)
    decoder = SpeculativeDecoder(target, target)
    prompt = [1, 10, 20, 30]
    spec_tokens, stats = decoder.generate(
        prompt_ids=prompt,
        max_new_tokens=19,
        config=SpeculativeConfig(
            draft_steps=4,
            adaptive_draft_steps=True,
            max_draft_steps=8,
            temperature=0.0,
        ),
        eos_token_id=None,
    )
    base_tokens, _ = autoregressive_generate(
        target, prompt, max_new_tokens=19, temperature=0.0, eos_token_id=None
    )
    assert spec_tokens == base_tokens
    assert stats.acceptance_rate == 1.0
    assert stats.final_draft_steps > 4
    assert stats.mean_tokens_per_round > 4.0


def test_aligned_draft_speculative_matches_and_accepts() -> None:
    target, draft = _make_pair(aligned=True)
    decoder = SpeculativeDecoder(target, draft)
    prompt = [1, 10, 20]
    spec_tokens, stats = decoder.generate(
        prompt_ids=prompt,
        max_new_tokens=12,
        config=SpeculativeConfig(draft_steps=4, temperature=0.0),
        eos_token_id=2,
    )
    base_tokens, _ = autoregressive_generate(
        target, prompt, max_new_tokens=12, temperature=0.0, eos_token_id=2
    )
    assert spec_tokens == base_tokens
    assert stats.acceptance_rate > 0.5


def test_stochastic_rejection_sampling_and_streaming() -> None:
    target, draft = _make_pair(aligned=False)
    decoder = SpeculativeDecoder(target, draft)
    cfg = SpeculativeConfig(
        draft_steps=3,
        adaptive_draft_steps=True,
        temperature=0.8,
        top_k=16,
        top_p=0.95,
        seed=2026,
    )
    chunks = list(
        decoder.generate_stream(
            prompt_ids=[1, 4, 8, 12],
            max_new_tokens=15,
            config=cfg,
            eos_token_id=2,
        )
    )
    assert len(chunks) >= 1
    assert chunks[-1].is_finished is True
    all_toks = [t for ch in chunks for t in ch.token_ids]
    assert 1 <= len(all_toks) <= 15
    assert chunks[-1].stats.max_prob_sum_drift < 1e-14
