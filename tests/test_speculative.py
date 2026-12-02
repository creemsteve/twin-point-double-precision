from __future__ import annotations

from dataclasses import replace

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
from fp64_moe.speculative import (
    SpeculativeStats,
    _filter_logits_fp64,
    _record_prob_sum_drift,
    _sample_from_probs,
    autoregressive_stream,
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
    assert stats.prefill_time_s > 0
    assert stats.decode_time_s > 0
    assert stats.prefill_time_s + stats.decode_time_s <= stats.total_time_s


def test_capacity_limited_target_matches_single_token_verification() -> None:
    model = FP64MoETransformer(ModelConfig(
        vocab_size=260,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=32,
        moe=MoEConfig(
            num_experts=4, num_experts_per_tok=1, num_shared_experts=0,
            expert_hidden_dim=48, capacity_factor=0.25,
        ),
        tie_word_embeddings=False,
        init_std=0.15,
    ))
    # This prompt diverged even under self-speculation with batched verification.
    prompt = [25, 27, 38, 47, 5, 10, 41, 47]
    expected, _ = autoregressive_generate(model, prompt, 16, eos_token_id=None)
    actual, stats = SpeculativeDecoder(model, model).generate(
        prompt, 16, config=SpeculativeConfig(draft_steps=4, adaptive_draft_steps=True), eos_token_id=None,
    )
    assert actual == expected
    assert len(actual) == 16
    assert stats.final_draft_steps == 1
    assert stats.acceptance_rate == 1.0


@pytest.mark.parametrize("remaining", [0, 1])
def test_decoders_share_target_context_limit(remaining: int) -> None:
    target, _ = _make_pair()
    target = FP64MoETransformer(replace(target.config, max_seq_len=8))
    prompt = [1] * (8 - remaining)
    expected, _ = autoregressive_generate(target, prompt, 3, eos_token_id=None)
    chunks = list(SpeculativeDecoder(target, target).generate_stream(prompt, 3, eos_token_id=None))
    actual = [token for chunk in chunks for token in chunk.token_ids]
    assert actual == expected
    assert len(actual) == remaining
    assert chunks[-1].is_finished


@pytest.mark.parametrize("prompt", [[1, 6, 9], [1, 6, 9, 12, 15]])
@pytest.mark.parametrize("temperature", [0.0, 0.8])
def test_shorter_draft_streams_target_only_outside_its_context(
    prompt: list[int], temperature: float,
) -> None:
    target, draft = _make_pair()
    target = FP64MoETransformer(replace(target.config, max_seq_len=8))
    draft = FP64MoETransformer(replace(draft.config, max_seq_len=4))
    config = SpeculativeConfig(temperature=temperature, seed=27)
    expected, baseline = autoregressive_generate(
        target, prompt, 8, temperature=temperature, eos_token_id=None, seed=config.seed,
    )
    stream = SpeculativeDecoder(target, draft).generate_stream(prompt, 8, config, eos_token_id=None)
    actual = []
    decode_time = 0.0
    for chunk in stream:
        assert len(chunk.token_ids) == 1
        actual.extend(chunk.token_ids)
        stats = chunk.stats
        assert stats.decode_time_s >= decode_time
        decode_time = stats.decode_time_s
        assert stats.generated_tokens == len(actual)
        assert stats.total_draft_proposed == 0
        assert stats.max_prob_sum_drift < 1e-14
    assert chunk.is_finished
    assert actual == expected
    assert len(actual) == target.config.max_seq_len - len(prompt)
    for run in (baseline, stats):
        timing = run.to_dict()
        assert timing["prefill_time_s"] > 0
        assert timing["decode_time_s"] > 0
        assert timing["prefill_time_s"] + timing["decode_time_s"] <= timing["total_time_s"]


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


def test_adaptive_draft_steps_preserves_depth_above_eight() -> None:
    target, _ = _make_pair(aligned=False)
    decoder = SpeculativeDecoder(target, target)
    prompt = [1, 10, 20, 30]
    cfg = SpeculativeConfig(
        draft_steps=10,
        adaptive_draft_steps=True,
        max_draft_steps=8,
        temperature=0.0,
    )
    spec_tokens, stats = decoder.generate(prompt, max_new_tokens=24, config=cfg, eos_token_id=None)
    base_tokens, _ = autoregressive_generate(target, prompt, max_new_tokens=24, temperature=0.0, eos_token_id=None)
    assert spec_tokens == base_tokens
    assert stats.acceptance_rate == 1.0
    assert stats.final_draft_steps >= 10


def test_max_new_tokens_one_skips_draft_and_remaining_one_skips_wasted_target_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target, draft = _make_pair(aligned=False)
    prompt = [1, 5, 9]

    draft_calls = 0
    orig_draft_forward = draft.forward

    def counted_draft_forward(*args, **kwargs):
        nonlocal draft_calls
        draft_calls += 1
        return orig_draft_forward(*args, **kwargs)

    monkeypatch.setattr(draft, "forward", counted_draft_forward)

    # max_new_tokens == 1 should skip draft prefill altogether
    for temp in (0.0, 0.8):
        draft_calls = 0
        cfg = SpeculativeConfig(draft_steps=4, temperature=temp, seed=11)
        spec_toks, spec_stats = SpeculativeDecoder(target, draft).generate(
            prompt, max_new_tokens=1, config=cfg, eos_token_id=None
        )
        base_toks, _ = autoregressive_generate(
            target, prompt, max_new_tokens=1, temperature=temp, eos_token_id=None, seed=11
        )
        assert draft_calls == 0
        assert spec_toks == base_toks
        assert len(spec_toks) == 1
        assert spec_stats.total_draft_proposed == 0
        assert spec_stats.prefill_time_s > 0
        assert spec_stats.decode_time_s > 0

    # remaining == 1 mid-generation (identical draft/target weights with draft_steps=3
    # emits 4 tokens in round 1, leaving 1 token for round 2).
    target_clone = FP64MoETransformer(replace(target.config))
    for name, p in target.named_parameters().items():
        target_clone.named_parameters()[name][...] = p
    target_calls = 0
    orig_target_forward = target.forward

    def counted_target_forward(*args, **kwargs):
        nonlocal target_calls
        target_calls += 1
        return orig_target_forward(*args, **kwargs)

    monkeypatch.setattr(target, "forward", counted_target_forward)
    spec_toks, spec_stats = SpeculativeDecoder(target, target_clone).generate(
        prompt,
        max_new_tokens=5,
        config=SpeculativeConfig(draft_steps=3, adaptive_draft_steps=False, temperature=0.0),
        eos_token_id=None,
    )
    # Round 1: prefill (1) + verify 3 draft tokens (1); Round 2 (remaining=1): flush pending bonus token (1).
    assert target_calls == 3
    base_toks, _ = autoregressive_generate(target, prompt, max_new_tokens=5, temperature=0.0, eos_token_id=None)
    assert spec_toks == base_toks
    assert spec_stats.total_draft_proposed == 3


@pytest.mark.parametrize("target_agrees", [True, False])
def test_draft_stops_early_on_eos_and_syncs_kv_caches(target_agrees: bool) -> None:
    cfg = ModelConfig(
        name="eos-test",
        vocab_size=16,
        hidden_dim=16,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        max_seq_len=32,
        moe=None,
        dense_intermediate_dim=32,
        tie_word_embeddings=False,
    )
    target = FP64MoETransformer(cfg)
    draft = FP64MoETransformer(cfg)
    for model in (target, draft):
        for p in model.named_parameters().values():
            p.fill(0.0)
        model.norm_f_w.fill(1.0)
        # Orthogonal basis embeddings: token 3 -> dim 0, token 5 -> dim 1, token 7 -> dim 2.
        model.embed_tokens[3, 0] = 1.0
        model.embed_tokens[5, 1] = 1.0
        model.embed_tokens[7, 2] = 1.0
        model.lm_head_w[5, 0] = 10.0  # token 3 predicts token 5
        model.lm_head_w[7, 2] = 10.0  # token 7 predicts token 7

    # Draft predicts EOS (2) after token 5.
    draft.lm_head_w[2, 1] = 10.0
    if target_agrees:
        target.lm_head_w[2, 1] = 10.0
    else:
        # Target rejects EOS (2) in favor of token 7, then continues with 7.
        target.lm_head_w[7, 1] = 10.0

    prompt = [1, 3]
    spec_tokens, stats = SpeculativeDecoder(target, draft).generate(
        prompt,
        max_new_tokens=6,
        config=SpeculativeConfig(draft_steps=5, adaptive_draft_steps=False, temperature=0.0),
        eos_token_id=2,
    )
    base_tokens, _ = autoregressive_generate(
        target, prompt, max_new_tokens=6, temperature=0.0, eos_token_id=2
    )
    assert spec_tokens == base_tokens
    if target_agrees:
        assert spec_tokens == [5, 2]
        assert stats.total_draft_proposed == 2
    else:
        assert len(spec_tokens) == 6
        # Round 1 proposed only 2 tokens (stopped at EOS) instead of 5.
        assert stats.round_acceptances[0] == 1
        assert stats.total_draft_proposed < 5 * stats.speculative_rounds


def test_speculative_chunk_stats_are_isolated_snapshots() -> None:
    target, draft = _make_pair(aligned=False)
    decoder = SpeculativeDecoder(target, draft)
    chunks = list(
        decoder.generate_stream(
            prompt_ids=[1, 4, 8],
            max_new_tokens=10,
            config=SpeculativeConfig(draft_steps=2, adaptive_draft_steps=False, temperature=0.0),
            eos_token_id=None,
        )
    )
    assert len(chunks) >= 2
    assert chunks[0].stats is not chunks[-1].stats
    assert chunks[0].stats.generated_tokens < chunks[-1].stats.generated_tokens
    assert len(chunks[0].stats.round_acceptances) == 1
    assert len(chunks[-1].stats.round_acceptances) == len(chunks)


def test_autoregressive_stream_matches_generate_and_snapshots() -> None:
    target, _ = _make_pair(aligned=False)
    prompt = [1, 4, 8]
    chunks = list(autoregressive_stream(target, prompt, max_new_tokens=6, temperature=0.8, seed=99, eos_token_id=None))
    expected, _ = autoregressive_generate(target, prompt, max_new_tokens=6, temperature=0.8, seed=99, eos_token_id=None)
    assert [t for c in chunks for t in c.token_ids] == expected
    assert len(chunks) == 6
    assert chunks[0].stats.generated_tokens == 1
    assert chunks[-1].stats.generated_tokens == 6
    assert chunks[-1].is_finished is True


def test_final_round_omits_wasted_last_draft_token_and_preserves_exactness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target, draft = _make_pair(aligned=False)
    prompt = [1, 5, 9]

    # Case 1: Self-drafting with draft_steps=4, max_new_tokens=4 -> k == remaining == 4 > 1.
    # Verification forward should receive k - 1 = 3 tokens instead of 4.
    verify_lengths: list[int] = []
    orig_target_forward = target.forward

    def spy_target_forward(input_ids, *args, **kwargs):
        if kwargs.get("last_only") is False:
            verify_lengths.append(len(input_ids))
        return orig_target_forward(input_ids, *args, **kwargs)

    monkeypatch.setattr(target, "forward", spy_target_forward)

    spec_self, stats_self = SpeculativeDecoder(target, target).generate(
        prompt,
        max_new_tokens=4,
        config=SpeculativeConfig(draft_steps=4, adaptive_draft_steps=False, temperature=0.0),
        eos_token_id=None,
    )
    base_4, _ = autoregressive_generate(target, prompt, max_new_tokens=4, temperature=0.0, eos_token_id=None)
    assert spec_self == base_4
    assert stats_self.total_draft_proposed == 4
    assert verify_lengths == [3]

    # Case 2: Mismatched draft with partial/all rejection on final-budget rounds (k == remaining > 1).
    for max_new_tokens in (2, 3, 4, 5, 6, 7):
        for draft_steps in (1, 2, 3, 4):
            verify_lengths.clear()
            spec_toks, spec_stats = SpeculativeDecoder(target, draft).generate(
                prompt,
                max_new_tokens=max_new_tokens,
                config=SpeculativeConfig(
                    draft_steps=draft_steps, adaptive_draft_steps=False, temperature=0.0
                ),
                eos_token_id=None,
            )
            base_toks, _ = autoregressive_generate(
                target, prompt, max_new_tokens=max_new_tokens, temperature=0.0, eos_token_id=None
            )
            assert spec_toks == base_toks
            assert spec_stats.max_prob_sum_drift < 1e-14
            if max_new_tokens > 1 and draft_steps > 1 and verify_lengths:
                # Round 2+ prepends 1 pending_target_token to verify_tokens.
                assert verify_lengths[0] <= draft_steps
                assert max(verify_lengths) <= draft_steps + 1

    # Case 3: max_seq_len clamping (k == room > 1 with max_new_tokens > room).
    clamped_target = FP64MoETransformer(replace(target.config, max_seq_len=len(prompt) + 3))
    clamped_draft = FP64MoETransformer(replace(clamped_target.config))
    for name, p in target.named_parameters().items():
        clamped_target.named_parameters()[name][...] = p
        clamped_draft.named_parameters()[name][...] = p

    clamped_verify_lengths: list[int] = []
    orig_clamped_forward = clamped_target.forward

    def spy_clamped_forward(input_ids, *args, **kwargs):
        if kwargs.get("last_only") is False:
            clamped_verify_lengths.append(len(input_ids))
        return orig_clamped_forward(input_ids, *args, **kwargs)

    monkeypatch.setattr(clamped_target, "forward", spy_clamped_forward)
    clamped_spec, clamped_stats = SpeculativeDecoder(clamped_target, clamped_draft).generate(
        prompt,
        max_new_tokens=16,
        config=SpeculativeConfig(draft_steps=4, adaptive_draft_steps=False, temperature=0.0),
        eos_token_id=None,
    )
    clamped_base, _ = autoregressive_generate(
        clamped_target, prompt, max_new_tokens=16, temperature=0.0, eos_token_id=None
    )
    assert clamped_spec == clamped_base
    assert len(clamped_spec) == 3
    assert clamped_verify_lengths == [2]
    assert clamped_stats.total_draft_proposed == 3

    # Case 4: Stochastic sampling on final round keeps FP64 drift < 1e-14.
    stoch_toks, stoch_stats = SpeculativeDecoder(target, draft).generate(
        prompt,
        max_new_tokens=4,
        config=SpeculativeConfig(
            draft_steps=4, adaptive_draft_steps=False, temperature=0.8, seed=123
        ),
        eos_token_id=None,
    )
    assert len(stoch_toks) == 4
    assert stoch_stats.max_prob_sum_drift < 1e-14


def test_tiny_positive_temperature_and_nan_drift_guard() -> None:
    logits = np.array([-5.0, 2.0, 10.0, 3.0], dtype=np.float64)
    probs = _filter_logits_fp64(logits, temperature=1e-300)
    assert np.all(np.isfinite(probs))
    assert np.isclose(np.sum(probs), 1.0, rtol=0.0, atol=1e-15)
    assert int(np.argmax(probs)) == 2
    assert probs[2] == 1.0

    # End-to-end SpeculativeDecoder with temperature=1e-300 matches greedy argmax (not token 0).
    cfg = ModelConfig(
        name="tiny-temp",
        vocab_size=16,
        hidden_dim=16,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        max_seq_len=32,
        moe=None,
        dense_intermediate_dim=32,
        tie_word_embeddings=False,
    )
    target = FP64MoETransformer(cfg)
    draft = FP64MoETransformer(cfg)
    for model in (target, draft):
        for p in model.named_parameters().values():
            p.fill(0.0)
        model.norm_f_w.fill(1.0)
        model.embed_tokens[3, 0] = 1.0
        model.lm_head_w[5, 0] = 10.0
        model.embed_tokens[5, 1] = 1.0
        model.lm_head_w[7, 1] = 10.0
        model.embed_tokens[7, 2] = 1.0
        model.lm_head_w[7, 2] = 10.0

    toks, stats = SpeculativeDecoder(target, draft).generate(
        [1, 3],
        max_new_tokens=3,
        config=SpeculativeConfig(draft_steps=2, adaptive_draft_steps=False, temperature=1e-300, seed=0),
        eos_token_id=None,
    )
    assert toks == [5, 7, 7]
    assert np.isfinite(stats.max_prob_sum_drift)
    assert stats.max_prob_sum_drift < 1e-14

    # _record_prob_sum_drift must propagate NaN instead of letting max(0.0, nan) return 0.0.
    nan_stats = SpeculativeStats()
    _record_prob_sum_drift(nan_stats, np.array([np.nan, 0.5], dtype=np.float64))
    assert np.isnan(nan_stats.max_prob_sum_drift)
    _record_prob_sum_drift(nan_stats, np.array([0.5, 0.5], dtype=np.float64))
    assert np.isnan(nan_stats.max_prob_sum_drift)


def test_sample_from_probs_cumsum_searchsorted_edges() -> None:
    rng = np.random.default_rng(1234)
    # Leading and trailing zero probabilities must never be sampled.
    probs = np.array([0.0, 0.25, 0.75, 0.0], dtype=np.float64)
    samples = {_sample_from_probs(probs, rng) for _ in range(100)}
    assert samples == {1, 2}

    # Explicit u == 0.0 and u == total boundary cases via fake RNG.
    class FakeRng:
        def __init__(self, val: float) -> None:
            self._val = val

        def random(self) -> float:
            return self._val

    assert _sample_from_probs(probs, FakeRng(0.0)) == 1  # type: ignore[arg-type]
    assert _sample_from_probs(probs, FakeRng(1.0)) == 2  # type: ignore[arg-type]


def test_step_zero_eos_draft_skips_wasted_target_verify(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = ModelConfig(
        name="eos-step0",
        vocab_size=16,
        hidden_dim=16,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        max_seq_len=32,
        moe=MoEConfig(num_experts=2, num_experts_per_tok=1, num_shared_experts=0, expert_hidden_dim=16),
        tie_word_embeddings=False,
    )
    target = FP64MoETransformer(cfg)
    draft = FP64MoETransformer(cfg)
    for model in (target, draft):
        for p in model.named_parameters().values():
            p.fill(0.0)
        model.norm_f_w.fill(1.0)
        model.embed_tokens[3, 0] = 1.0
    # Both draft and target predict EOS (2) immediately at step 0.
    draft.lm_head_w[2, 0] = 10.0
    target.lm_head_w[2, 0] = 10.0

    verify_calls = 0
    orig_target_forward = target.forward

    def spy_target_forward(*args, **kwargs):
        nonlocal verify_calls
        if kwargs.get("last_only") is False:
            verify_calls += 1
        return orig_target_forward(*args, **kwargs)

    monkeypatch.setattr(target, "forward", spy_target_forward)
    spec_toks, spec_stats = SpeculativeDecoder(target, draft).generate(
        [1, 3],
        max_new_tokens=4,
        config=SpeculativeConfig(draft_steps=4, adaptive_draft_steps=False, temperature=0.0),
        eos_token_id=2,
    )
    base_toks, base_stats = autoregressive_generate(
        target, [1, 3], max_new_tokens=4, temperature=0.0, eos_token_id=2
    )
    assert spec_toks == base_toks == [2]
    assert verify_calls == 0
    assert spec_stats.expert_counts == base_stats.expert_counts


def test_filter_logits_fp64_nan_with_top_p_leaves_no_nans() -> None:
    logits = np.array([1.0, np.nan, 2.0, 0.5], dtype=np.float64)
    probs = _filter_logits_fp64(logits, temperature=1.0, top_p=0.9)
    assert np.all(np.isfinite(probs))
    assert np.isclose(np.sum(probs), 1.0, rtol=0.0, atol=1e-15)


def test_single_target_forward_per_round_without_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target, draft = _make_pair(aligned=False)
    assert target.config.moe is not None
    assert target.config.moe.capacity_factor is None
    prompt = [1, 5, 9, 13]

    target_calls = 0
    orig_target_forward = target.forward

    def counted_target_forward(*args, **kwargs):
        nonlocal target_calls
        target_calls += 1
        return orig_target_forward(*args, **kwargs)

    monkeypatch.setattr(target, "forward", counted_target_forward)

    # Mismatched draft (mix of rejections and acceptances) under greedy decoding
    target_calls = 0
    greedy_cfg = SpeculativeConfig(draft_steps=3, adaptive_draft_steps=False, temperature=0.0)
    spec_toks, greedy_stats = SpeculativeDecoder(target, draft).generate(
        prompt, max_new_tokens=15, config=greedy_cfg, eos_token_id=None
    )
    spec_target_calls = target_calls
    base_toks, _ = autoregressive_generate(
        target, prompt, max_new_tokens=15, temperature=0.0, eos_token_id=None
    )
    assert spec_toks == base_toks
    assert greedy_stats.speculative_rounds >= 3
    assert spec_target_calls <= 1 + greedy_stats.speculative_rounds

    # Self-draft (100% acceptance + bonus tokens, including remaining==1 final round)
    target_clone = FP64MoETransformer(replace(target.config))
    for name, p in target.named_parameters().items():
        target_clone.named_parameters()[name][...] = p
    target_calls = 0
    self_toks, self_stats = SpeculativeDecoder(target, target_clone).generate(
        prompt, max_new_tokens=13, config=greedy_cfg, eos_token_id=None
    )
    self_target_calls = target_calls
    base_self_toks, _ = autoregressive_generate(
        target, prompt, max_new_tokens=13, temperature=0.0, eos_token_id=None
    )
    assert self_toks == base_self_toks
    assert self_stats.speculative_rounds >= 3
    assert self_target_calls <= 1 + self_stats.speculative_rounds

    # Stochastic decoding keeps FP64 probability-sum drift < 1e-14
    target_calls = 0
    stoch_cfg = SpeculativeConfig(
        draft_steps=3, adaptive_draft_steps=True, temperature=0.8, top_k=16, top_p=0.95, seed=42
    )
    stoch_toks, stoch_stats = SpeculativeDecoder(target, draft).generate(
        prompt, max_new_tokens=15, config=stoch_cfg, eos_token_id=None
    )
    assert len(stoch_toks) == 15
    assert stoch_stats.speculative_rounds >= 3
    assert target_calls <= 1 + stoch_stats.speculative_rounds
    assert stoch_stats.max_prob_sum_drift < 1e-14
