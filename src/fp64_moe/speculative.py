from __future__ import annotations

import math
import time
from collections.abc import Generator
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from .backend import BACKEND, Float64Array
from .config import SpeculativeConfig
from .model import FP64MoETransformer
from .ops import softmax_forward


def _filter_logits_fp64(
    logits: Float64Array,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> Float64Array:
    """Apply temperature, top-k, and top-p filtering in FP64 and return exact probabilities."""
    if temperature <= 0.0:
        probs = np.zeros_like(logits, dtype=np.float64)
        probs[int(np.argmax(logits))] = 1.0
        return probs

    # Subtract the maximum before dividing only for sub-unit temperatures (e.g. 1e-300)
    # where logits / temperature could overflow to +inf; softmax_forward already shifts by max.
    logits_f64 = logits.astype(np.float64, copy=False)
    temp = float(temperature)
    if temp == 1.0:
        scaled = logits_f64
    elif temp > 1.0:
        scaled = logits_f64 / temp
    else:
        scaled = (logits_f64 - np.max(logits_f64)) / temp
    if top_k > 0 and top_k < scaled.shape[0]:
        kth = np.partition(scaled, -top_k)[-top_k]
        scaled = np.where(scaled >= kth, scaled, -np.inf)

    probs = softmax_forward(scaled)
    if top_p < 1.0:
        sorted_idx = np.argsort(-probs, kind="stable")
        sorted_probs = probs[sorted_idx]
        cum_probs = np.cumsum(sorted_probs)
        # Keep at least the top token, mask tokens after cumulative mass exceeds top_p
        cutoff_mask = cum_probs - sorted_probs > top_p
        filtered_sorted = np.where(cutoff_mask, 0.0, sorted_probs)
        probs = np.zeros_like(probs)
        probs[sorted_idx] = filtered_sorted
        total = float(BACKEND.neumaier_sum(probs))
        if math.isfinite(total) and total > 0.0:
            probs /= total
        else:
            # Clear all entries first so NaN logits never leave NaNs in unmasked slots.
            probs.fill(0.0)
            probs[sorted_idx[0]] = 1.0
    return probs


def _record_prob_sum_drift_total(stats: SpeculativeStats, total: float) -> None:
    """Update max_prob_sum_drift from a precomputed sum while propagating NaN."""
    drift = abs(total - 1.0)
    if math.isnan(drift) or math.isnan(stats.max_prob_sum_drift):
        stats.max_prob_sum_drift = math.nan
    elif drift > stats.max_prob_sum_drift:
        stats.max_prob_sum_drift = drift


def _record_prob_sum_drift(stats: SpeculativeStats, probs: Float64Array) -> None:
    """Update max_prob_sum_drift while propagating NaN instead of masking it via max(0.0, nan)."""
    _record_prob_sum_drift_total(stats, float(np.sum(probs)))


def _sample_from_probs(
    probs: Float64Array,
    rng: np.random.Generator,
    *,
    stats: SpeculativeStats | None = None,
    verify_fp64_precision: bool = False,
    cdf: Float64Array | None = None,
) -> int:
    # Build the CDF once and reuse cdf[-1] for both drift verification and uniform scaling.
    if cdf is None:
        cdf = np.cumsum(probs, dtype=np.float64)
    total = float(cdf[-1]) if cdf.size else 0.0
    if verify_fp64_precision and stats is not None:
        _record_prob_sum_drift_total(stats, total)
    if total <= 0.0 or not np.isfinite(total):
        return int(np.argmax(probs))
    u = float(rng.random()) * total
    idx = int(np.searchsorted(cdf, u, side="right"))
    if idx >= probs.shape[0]:
        # Guard against rare float64 rounding where rng.random() * total == total.
        nonzero = np.flatnonzero(probs > 0.0)
        return int(nonzero[-1]) if nonzero.size else int(np.argmax(probs))
    return idx


def _select_token(
    logits: Float64Array,
    *,
    greedy: bool,
    temperature: float,
    top_k: int,
    top_p: float,
    verify_fp64_precision: bool,
    stats: SpeculativeStats,
    rng: np.random.Generator,
) -> int:
    """Select the next token via greedy argmax or FP64-verified sampling."""
    if greedy:
        return int(np.argmax(logits))
    probs = _filter_logits_fp64(logits, temperature=temperature, top_k=top_k, top_p=top_p)
    return _sample_from_probs(
        probs,
        rng,
        stats=stats,
        verify_fp64_precision=verify_fp64_precision,
    )


@dataclass
class SpeculativeStats:
    prompt_tokens: int = 0
    generated_tokens: int = 0
    speculative_rounds: int = 0
    total_draft_proposed: int = 0
    total_draft_accepted: int = 0
    total_bonus_or_corrected: int = 0
    draft_time_s: float = 0.0
    target_verify_time_s: float = 0.0
    total_time_s: float = 0.0
    max_prob_sum_drift: float = 0.0
    final_draft_steps: int = 0
    round_acceptances: list[int] = field(default_factory=list)
    expert_counts: list[int] | None = None
    prefill_time_s: float = 0.0
    decode_time_s: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        if self.total_draft_proposed == 0:
            return 0.0
        return self.total_draft_accepted / float(self.total_draft_proposed)

    @property
    def mean_tokens_per_round(self) -> float:
        if self.speculative_rounds == 0:
            return 0.0
        return self.generated_tokens / float(self.speculative_rounds)

    @property
    def tokens_per_second(self) -> float:
        if self.total_time_s <= 0.0:
            return 0.0
        return self.generated_tokens / self.total_time_s

    def to_dict(self) -> dict[str, float | int | list[int] | None]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "speculative_rounds": self.speculative_rounds,
            "total_draft_proposed": self.total_draft_proposed,
            "total_draft_accepted": self.total_draft_accepted,
            "total_bonus_or_corrected": self.total_bonus_or_corrected,
            "acceptance_rate": self.acceptance_rate,
            "mean_tokens_per_round": self.mean_tokens_per_round,
            "draft_time_s": self.draft_time_s,
            "target_verify_time_s": self.target_verify_time_s,
            "prefill_time_s": self.prefill_time_s,
            "decode_time_s": self.decode_time_s,
            "total_time_s": self.total_time_s,
            "tokens_per_second": self.tokens_per_second,
            "max_prob_sum_drift": self.max_prob_sum_drift,
            "final_draft_steps": self.final_draft_steps,
            "expert_counts": self.expert_counts,
        }


@dataclass
class SpeculativeChunk:
    token_ids: list[int]
    is_finished: bool
    stats: SpeculativeStats


def autoregressive_generate(
    model: FP64MoETransformer,
    prompt_ids: list[int],
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    eos_token_id: int | None | Literal["auto"] = "auto",
    seed: int | None = None,
) -> tuple[list[int], SpeculativeStats]:
    """Standard KV-cached FP64 autoregressive generation (baseline & reference)."""
    limit = _generation_budget(len(prompt_ids), model.config.max_seq_len, max_new_tokens)
    return _collect_chunks(_autoregressive_stream(
        model, prompt_ids, limit, temperature, top_k, top_p, eos_token_id, seed, stream_each_token=False,
    ))


def _generation_budget(prompt_length: int, context_length: int, requested: int) -> int:
    """Keep prompt and generated tokens inside the target context."""
    if not prompt_length:
        raise ValueError("prompt_ids must be non-empty")
    if prompt_length > context_length:
        raise ValueError(f"Prompt length {prompt_length} exceeds max_seq_len {context_length}")
    return max(0, min(requested, context_length - prompt_length))


def _collect_chunks(chunks: Generator[SpeculativeChunk, None, None]) -> tuple[list[int], SpeculativeStats]:
    tokens: list[int] = []
    stats = SpeculativeStats()
    for chunk in chunks:
        tokens.extend(chunk.token_ids)
        stats = chunk.stats
    return tokens, stats


def _snapshot_stats(stats: SpeculativeStats) -> SpeculativeStats:
    """Copy mutable collections so stored chunks are isolated from later rounds."""
    return replace(
        stats,
        round_acceptances=list(stats.round_acceptances),
        expert_counts=list(stats.expert_counts) if stats.expert_counts is not None else None,
    )


def autoregressive_stream(
    model: FP64MoETransformer,
    prompt_ids: list[int],
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    eos_token_id: int | None | Literal["auto"] = "auto",
    seed: int | None = None,
    *,
    verify_fp64_precision: bool = True,
) -> Generator[SpeculativeChunk, None, None]:
    """Stream KV-cached FP64 autoregressive generation token by token."""
    limit = _generation_budget(len(prompt_ids), model.config.max_seq_len, max_new_tokens)
    yield from _autoregressive_stream(
        model,
        prompt_ids,
        limit,
        temperature,
        top_k,
        top_p,
        eos_token_id,
        seed,
        stream_each_token=True,
        verify_fp64_precision=verify_fp64_precision,
    )


def _autoregressive_stream(
    model: FP64MoETransformer,
    prompt_ids: list[int],
    limit: int,
    temperature: float,
    top_k: int,
    top_p: float,
    eos_token_id: int | None | Literal["auto"],
    seed: int | None,
    *,
    stream_each_token: bool = True,
    verify_fp64_precision: bool = True,
) -> Generator[SpeculativeChunk, None, None]:
    """Share target-only generation between the baseline and streaming fallback."""
    t_start = time.perf_counter()
    stats = SpeculativeStats(prompt_tokens=len(prompt_ids))
    if not limit:
        stats.total_time_s = time.perf_counter() - t_start
        yield SpeculativeChunk(token_ids=[], is_finished=True, stats=_snapshot_stats(stats))
        return

    # TP4 assigns every nibble to its encoding, including the usual EOS ID.
    if eos_token_id == "auto":
        eos_token_id = None if model.config.tokenizer == "toki-pona" else 2
    rng = np.random.default_rng(seed)
    kv = model.create_kv_cache(batch_size=1)

    t_prefill = time.perf_counter()
    out = model.forward(prompt_ids, kv_cache=kv, start_pos=0, last_only=True)
    stats.prefill_time_s = time.perf_counter() - t_prefill
    expert_sum = out.expert_counts.copy() if out.expert_counts is not None else None

    tokens: list[int] = []
    greedy = temperature <= 0.0
    t_decode = time.perf_counter()
    for step in range(limit):
        if step:
            out = model.forward([next_tok], kv_cache=kv, start_pos=kv.seq_len, last_only=True)
            if expert_sum is not None and out.expert_counts is not None:
                expert_sum += out.expert_counts
        logits = out.logits[0, 0]
        next_tok = _select_token(
            logits,
            greedy=greedy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            verify_fp64_precision=verify_fp64_precision,
            stats=stats,
            rng=rng,
        )
        tokens.append(next_tok)
        done = next_tok == eos_token_id or step + 1 == limit
        # The benchmark baseline holds its output and records one final sample.
        if not done and not stream_each_token:
            continue
        stats.generated_tokens = stats.speculative_rounds = step + 1
        now = time.perf_counter()
        stats.decode_time_s += now - t_decode
        stats.total_time_s = now - t_start
        stats.expert_counts = expert_sum.tolist() if expert_sum is not None else None
        yield SpeculativeChunk(token_ids=tokens, is_finished=done, stats=_snapshot_stats(stats))
        if done:
            break
        # Exclude time spent by the consumer between streamed chunks.
        tokens = []
        t_decode = time.perf_counter()


class SpeculativeDecoder:
    """Lossless FP64 decoder with KV-cache rollback and adaptive depth.

    Capacity-limited targets use single-token verification. Requests outside
    the draft context use the target alone and report zero draft proposals.
    """

    def __init__(
        self,
        target_model: FP64MoETransformer,
        draft_model: FP64MoETransformer,
        default_config: SpeculativeConfig | None = None,
    ) -> None:
        if target_model.config.tokenizer != draft_model.config.tokenizer:
            raise ValueError("The target and draft must use the same tokenizer")
        if target_model.config.vocab_size != draft_model.config.vocab_size:
            raise ValueError(
                f"Vocab mismatch: target={target_model.config.vocab_size}, "
                f"draft={draft_model.config.vocab_size}"
            )
        self.target = target_model
        self.draft = draft_model
        self.default_config = default_config or SpeculativeConfig()

    def generate_stream(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 64,
        config: SpeculativeConfig | None = None,
        eos_token_id: int | None | Literal["auto"] = "auto",
    ) -> Generator[SpeculativeChunk, None, None]:
        """Yield verified chunks within the target context."""
        t_start = time.perf_counter()
        max_context = self.target.config.max_seq_len
        max_new_tokens = _generation_budget(len(prompt_ids), max_context, max_new_tokens)
        cfg = config or self.default_config
        # Skip draft prefill when at most one token can be generated (since target prefill
        # already yields the final logits) or when the draft context cannot hold the request.
        if max_new_tokens <= 1 or len(prompt_ids) + max_new_tokens > self.draft.config.max_seq_len:
            yield from _autoregressive_stream(
                self.target, prompt_ids, max_new_tokens, cfg.temperature, cfg.top_k, cfg.top_p,
                eos_token_id, cfg.seed, verify_fp64_precision=cfg.verify_fp64_precision,
            )
            return

        if eos_token_id == "auto":
            eos_token_id = None if self.target.config.tokenizer == "toki-pona" else 2
        rng = np.random.default_rng(cfg.seed)
        target_moe, draft_moe = self.target.config.moe, self.draft.config.moe
        target_has_capacity = target_moe is not None and target_moe.capacity_factor is not None
        draft_has_capacity = draft_moe is not None and draft_moe.capacity_factor is not None
        # Capacity selects expert assignments across all tokens in a forward.
        # Verify one token at a time so routing matches the reference decoder.
        gamma = 1 if target_has_capacity else cfg.draft_steps

        t_cache = self.target.create_kv_cache(batch_size=1)
        d_cache = self.draft.create_kv_cache(batch_size=1)

        # Prefill both models on the prompt
        t0 = time.perf_counter()
        t_out = self.target.forward(prompt_ids, kv_cache=t_cache, start_pos=0, last_only=True)
        t_verify_time = time.perf_counter() - t0
        t_next_logits = t_out.logits[0, 0]

        t1 = time.perf_counter()
        d_out = self.draft.forward(prompt_ids, kv_cache=d_cache, start_pos=0, last_only=True)
        d_time = time.perf_counter() - t1
        d_next_logits = d_out.logits[0, 0]

        expert_sum = (
            t_out.expert_counts.copy() if t_out.expert_counts is not None else None
        )
        stats = SpeculativeStats(
            prompt_tokens=len(prompt_ids),
            draft_time_s=d_time,
            target_verify_time_s=t_verify_time,
            final_draft_steps=gamma,
            prefill_time_s=t_verify_time + d_time,
        )

        cur_len = len(prompt_ids)
        produced = 0
        greedy = cfg.temperature <= 0.0
        # When not target_has_capacity, defer feeding the round's final
        # corrected/bonus token into t_cache so it can be batched with the next
        # round's draft tokens in a single target.forward() call.
        pending_target_token: int | None = None

        t_decode = time.perf_counter()
        while produced < max_new_tokens and cur_len < max_context:
            remaining = max_new_tokens - produced
            room = max_context - cur_len
            if min(remaining, room) == 1:
                # Only one token left; flush any pending target token so t_next_logits
                # reflects the full context before selecting the final token.
                if pending_target_token is not None:
                    tv1 = time.perf_counter()
                    t_step = self.target.forward(
                        [pending_target_token],
                        kv_cache=t_cache,
                        start_pos=t_cache.seq_len,
                        last_only=True,
                    )
                    stats.target_verify_time_s += time.perf_counter() - tv1
                    t_next_logits = t_step.logits[0, 0]
                    if expert_sum is not None and t_step.expert_counts is not None:
                        expert_sum += t_step.expert_counts
                    pending_target_token = None
                stats.speculative_rounds += 1
                final_tok = _select_token(
                    t_next_logits,
                    greedy=greedy,
                    temperature=cfg.temperature,
                    top_k=cfg.top_k,
                    top_p=cfg.top_p,
                    verify_fp64_precision=cfg.verify_fp64_precision,
                    stats=stats,
                    rng=rng,
                )
                stats.total_bonus_or_corrected += 1
                stats.round_acceptances.append(0)
                produced += 1
                stats.generated_tokens = produced
                now = time.perf_counter()
                stats.decode_time_s += now - t_decode
                stats.total_time_s = now - t_start
                stats.expert_counts = expert_sum.tolist() if expert_sum is not None else None
                yield SpeculativeChunk(token_ids=[final_tok], is_finished=True, stats=_snapshot_stats(stats))
                break

            k = min(gamma, remaining, room)
            if k <= 0:
                break

            stats.speculative_rounds += 1

            # 1. Draft up to k candidate tokens (stop early on EOS so target doesn't verify past EOS)
            td0 = time.perf_counter()
            draft_tokens: list[int] = []
            draft_probs: list[Float64Array] = []

            cur_d_logits = d_next_logits
            for step_i in range(k):
                if greedy:
                    tok_i = int(np.argmax(cur_d_logits))
                else:
                    q_i = _filter_logits_fp64(
                        cur_d_logits, temperature=cfg.temperature, top_k=cfg.top_k, top_p=cfg.top_p,
                    )
                    tok_i = _sample_from_probs(
                        q_i,
                        rng,
                        stats=stats,
                        verify_fp64_precision=cfg.verify_fp64_precision,
                    )
                    draft_probs.append(q_i)
                draft_tokens.append(tok_i)

                if eos_token_id is not None and tok_i == eos_token_id:
                    break

                if step_i + 1 < k:
                    d_step_out = self.draft.forward(
                        [tok_i], kv_cache=d_cache, start_pos=d_cache.seq_len, last_only=True
                    )
                    cur_d_logits = d_step_out.logits[0, 0]
            k = len(draft_tokens)
            stats.draft_time_s += time.perf_counter() - td0
            stats.total_draft_proposed += k

            # On the final round (k == remaining or k == room) or when draft ends on EOS,
            # no bonus token can be emitted. Omit draft_tokens[-1] from target verification
            # so its unused logits are not computed; when draft_tokens == [eos_token_id],
            # verify_tokens is empty and verification uses t_next_logits directly.
            need_bonus = (k < remaining and k < room) and not (
                eos_token_id is not None and draft_tokens[-1] == eos_token_id
            )
            verify_tokens = draft_tokens if need_bonus else draft_tokens[:-1]

            # 2. Target verifies draft tokens in a single parallel forward pass.
            # If a corrected/bonus token was deferred from the previous round, prepend
            # it so index 0 yields t_next_logits and indices 1.. verify verify_tokens.
            if pending_target_token is not None:
                batched_tokens = [pending_target_token] + verify_tokens
                tv0 = time.perf_counter()
                verify_out = self.target.forward(
                    batched_tokens, kv_cache=t_cache, start_pos=t_cache.seq_len, last_only=False
                )
                stats.target_verify_time_s += time.perf_counter() - tv0
                if expert_sum is not None and verify_out.expert_counts is not None:
                    expert_sum += verify_out.expert_counts
                verify_logits = verify_out.logits[0]  # [1 + len(verify_tokens), V]
                t_next_logits = verify_logits[0]
                target_logits_seq = [verify_logits[j] for j in range(len(batched_tokens))]
                pending_target_token = None
            elif verify_tokens:
                tv0 = time.perf_counter()
                verify_out = self.target.forward(
                    verify_tokens, kv_cache=t_cache, start_pos=cur_len, last_only=False
                )
                stats.target_verify_time_s += time.perf_counter() - tv0
                if expert_sum is not None and verify_out.expert_counts is not None:
                    expert_sum += verify_out.expert_counts
                verify_logits = verify_out.logits[0]  # [len(verify_tokens), V]
                target_logits_seq = [t_next_logits] + [
                    verify_logits[j] for j in range(len(verify_tokens))
                ]
            else:
                target_logits_seq = [t_next_logits]

            # 3. Lossless FP64 rejection sampling
            n_accepted = 0
            rejected = False
            corrected_or_bonus: int | None = None

            for i in range(k):
                cand = draft_tokens[i]
                # Only stochastic verification needs both full distributions.
                if greedy:
                    target_token = int(np.argmax(target_logits_seq[i]))
                    accept = cand == target_token
                else:
                    p_i = _filter_logits_fp64(
                        target_logits_seq[i], temperature=cfg.temperature, top_k=cfg.top_k, top_p=cfg.top_p,
                    )
                    if cfg.verify_fp64_precision:
                        _record_prob_sum_drift(stats, p_i)
                    q_i = draft_probs[i]
                    p_x = float(p_i[cand])
                    q_x = float(q_i[cand])
                    if q_x <= 0.0:
                        accept = False
                    elif p_x >= q_x:
                        accept = True
                    else:
                        u = float(rng.random())
                        accept = u < (p_x / q_x)

                if accept:
                    n_accepted += 1
                    if eos_token_id is not None and cand == eos_token_id:
                        # Accepted EOS terminates generation immediately
                        break
                else:
                    rejected = True
                    if greedy:
                        corrected_or_bonus = target_token
                    else:
                        residual = np.maximum(0.0, p_i - q_i)
                        res_cdf = np.cumsum(residual, dtype=np.float64)
                        res_sum = float(res_cdf[-1]) if res_cdf.size else 0.0
                        if res_sum > 0.0 and np.isfinite(res_sum):
                            corrected_or_bonus = _sample_from_probs(residual, rng, cdf=res_cdf)
                        else:
                            corrected_or_bonus = _sample_from_probs(p_i, rng)
                    break

            emitted = draft_tokens[:n_accepted]
            hit_eos = bool(
                eos_token_id is not None and emitted and emitted[-1] == eos_token_id
            )

            if not rejected and not hit_eos and n_accepted == k:
                # All k draft tokens accepted -> sample bonus token from target_logits_seq[k]
                if produced + k < max_new_tokens and cur_len + k < max_context:
                    bonus_logits = target_logits_seq[k]
                    if greedy:
                        bonus_tok = int(np.argmax(bonus_logits))
                    else:
                        p_bonus = _filter_logits_fp64(
                            bonus_logits, temperature=cfg.temperature, top_k=cfg.top_k, top_p=cfg.top_p,
                        )
                        bonus_tok = _sample_from_probs(
                            p_bonus,
                            rng,
                            stats=stats,
                            verify_fp64_precision=cfg.verify_fp64_precision,
                        )
                    corrected_or_bonus = bonus_tok
                    emitted.append(bonus_tok)
                    stats.total_bonus_or_corrected += 1
                    if eos_token_id is not None and bonus_tok == eos_token_id:
                        hit_eos = True
            elif rejected and corrected_or_bonus is not None:
                emitted.append(corrected_or_bonus)
                stats.total_bonus_or_corrected += 1
                if eos_token_id is not None and corrected_or_bonus == eos_token_id:
                    hit_eos = True

            stats.total_draft_accepted += n_accepted
            stats.round_acceptances.append(n_accepted)
            produced += len(emitted)
            stats.generated_tokens = produced
            cur_len += len(emitted)

            done = hit_eos or produced >= max_new_tokens or cur_len >= max_context

            # 4. Synchronize KV caches and prepare next logits if continuing
            if not done:
                if rejected:
                    assert corrected_or_bonus is not None
                    accepted_pos = cur_len - 1
                    t_cache.truncate(accepted_pos)
                    d_cache.truncate(accepted_pos)

                    if target_has_capacity:
                        # Capacity-limited routing depends on batch size, so step one token at a time.
                        tv1 = time.perf_counter()
                        t_step = self.target.forward(
                            [corrected_or_bonus],
                            kv_cache=t_cache,
                            start_pos=accepted_pos,
                            last_only=True,
                        )
                        stats.target_verify_time_s += time.perf_counter() - tv1
                        t_next_logits = t_step.logits[0, 0]
                        if expert_sum is not None and t_step.expert_counts is not None:
                            expert_sum += t_step.expert_counts
                    else:
                        # Defer target forward until next round's batched verification pass.
                        pending_target_token = corrected_or_bonus

                    td1 = time.perf_counter()
                    d_step = self.draft.forward(
                        [corrected_or_bonus],
                        kv_cache=d_cache,
                        start_pos=accepted_pos,
                        last_only=True,
                    )
                    stats.draft_time_s += time.perf_counter() - td1
                    d_next_logits = d_step.logits[0, 0]
                else:
                    # All k accepted + 1 bonus token
                    assert corrected_or_bonus is not None
                    if target_has_capacity:
                        tv1 = time.perf_counter()
                        t_step = self.target.forward(
                            [corrected_or_bonus],
                            kv_cache=t_cache,
                            start_pos=t_cache.seq_len,
                            last_only=True,
                        )
                        stats.target_verify_time_s += time.perf_counter() - tv1
                        t_next_logits = t_step.logits[0, 0]
                        if expert_sum is not None and t_step.expert_counts is not None:
                            expert_sum += t_step.expert_counts
                    else:
                        # Defer target forward until next round's batched verification pass.
                        pending_target_token = corrected_or_bonus

                    td1 = time.perf_counter()
                    catch_up = [draft_tokens[-1], corrected_or_bonus]
                    if draft_has_capacity:
                        # Preserve the per-token proposal distribution for
                        # capacity-limited drafts during full-round catch-up.
                        self.draft.forward(
                            [catch_up[0]], kv_cache=d_cache, start_pos=d_cache.seq_len, last_only=True,
                        )
                        catch_up = catch_up[1:]
                    d_step = self.draft.forward(
                        catch_up,
                        kv_cache=d_cache,
                        start_pos=d_cache.seq_len,
                        last_only=True,
                    )
                    stats.draft_time_s += time.perf_counter() - td1
                    d_next_logits = d_step.logits[0, 0]

                # Adaptive speculation depth; preserve user-configured draft_steps > max_draft_steps.
                if cfg.adaptive_draft_steps and not target_has_capacity:
                    effective_max = max(cfg.max_draft_steps, cfg.draft_steps)
                    if n_accepted == k:
                        gamma = min(effective_max, gamma + 1)
                    elif n_accepted == 0:
                        gamma = max(cfg.min_draft_steps, gamma - 1)
                    stats.final_draft_steps = gamma

            now = time.perf_counter()
            stats.decode_time_s += now - t_decode
            stats.total_time_s = now - t_start
            stats.expert_counts = expert_sum.tolist() if expert_sum is not None else None
            yield SpeculativeChunk(token_ids=emitted, is_finished=done, stats=_snapshot_stats(stats))
            if done:
                break
            # The total includes wall time, while decode time excludes pauses between chunks.
            t_decode = time.perf_counter()

    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 64,
        config: SpeculativeConfig | None = None,
        eos_token_id: int | None | Literal["auto"] = "auto",
    ) -> tuple[list[int], SpeculativeStats]:
        return _collect_chunks(self.generate_stream(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            config=config,
            eos_token_id=eos_token_id,
        ))
