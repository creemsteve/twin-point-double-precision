from __future__ import annotations

import time
from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .backend import Float64Array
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

    # Sampling and rejection correction keep FP64 probabilities for every model precision.
    scaled = logits.astype(np.float64, copy=False) / float(temperature)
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
        total = float(np.sum(probs))
        if total > 0.0:
            probs /= total
        else:
            probs[sorted_idx[0]] = 1.0
    return probs


def _sample_from_probs(probs: Float64Array, rng: np.random.Generator) -> int:
    # Ensure exact FP64 normalization for rng.choice
    total = float(np.sum(probs))
    if total <= 0.0 or not np.isfinite(total):
        return int(np.argmax(probs))
    p = probs / total
    return int(rng.choice(p.shape[0], p=p))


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
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    # TP4 assigns every nibble to its encoding, including the usual EOS ID.
    if eos_token_id == "auto":
        eos_token_id = None if model.config.tokenizer == "toki-pona" else 2
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    kv = model.create_kv_cache(batch_size=1)

    out = model.forward(prompt_ids, kv_cache=kv, start_pos=0, last_only=True)
    logits = out.logits[0, 0]
    expert_sum = out.expert_counts.copy() if out.expert_counts is not None else None

    generated: list[int] = []
    max_drift = 0.0
    for _ in range(max_new_tokens):
        probs = _filter_logits_fp64(logits, temperature=temperature, top_k=top_k, top_p=top_p)
        max_drift = max(max_drift, abs(float(np.sum(probs)) - 1.0))
        next_tok = int(np.argmax(logits)) if temperature <= 0.0 else _sample_from_probs(probs, rng)
        generated.append(next_tok)
        if eos_token_id is not None and next_tok == eos_token_id:
            break
        if len(generated) >= max_new_tokens or kv.seq_len >= model.config.max_seq_len:
            break
        out = model.forward([next_tok], kv_cache=kv, start_pos=kv.seq_len, last_only=True)
        logits = out.logits[0, 0]
        if expert_sum is not None and out.expert_counts is not None:
            expert_sum += out.expert_counts

    dt = time.perf_counter() - t0
    stats = SpeculativeStats(
        prompt_tokens=len(prompt_ids),
        generated_tokens=len(generated),
        speculative_rounds=len(generated),
        total_time_s=dt,
        max_prob_sum_drift=max_drift,
        expert_counts=expert_sum.tolist() if expert_sum is not None else None,
    )
    return generated, stats


class SpeculativeDecoder:
    """Lossless FP64 Speculative Decoder with KV-cache rollback and adaptive depth."""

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
        """Yield SpeculativeChunk batches as tokens are verified in FP64."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if eos_token_id == "auto":
            eos_token_id = None if self.target.config.tokenizer == "toki-pona" else 2
        cfg = config or self.default_config
        rng = np.random.default_rng(cfg.seed)
        t_start = time.perf_counter()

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
            final_draft_steps=cfg.draft_steps,
        )

        cur_len = len(prompt_ids)
        gamma = cfg.draft_steps
        produced = 0
        max_context = min(self.target.config.max_seq_len, self.draft.config.max_seq_len)

        while produced < max_new_tokens and cur_len < max_context:
            remaining = max_new_tokens - produced
            room = max_context - cur_len
            k = min(gamma, remaining, room)
            if k <= 0:
                break

            stats.speculative_rounds += 1

            # 1. Draft k candidate tokens
            td0 = time.perf_counter()
            draft_tokens: list[int] = []
            draft_probs: list[Float64Array] = []

            cur_d_logits = d_next_logits
            for step_i in range(k):
                q_i = _filter_logits_fp64(
                    cur_d_logits,
                    temperature=cfg.temperature,
                    top_k=cfg.top_k,
                    top_p=cfg.top_p,
                )
                if cfg.verify_fp64_precision:
                    stats.max_prob_sum_drift = max(
                        stats.max_prob_sum_drift, abs(float(np.sum(q_i)) - 1.0)
                    )
                tok_i = (
                    int(np.argmax(cur_d_logits))
                    if cfg.temperature <= 0.0
                    else _sample_from_probs(q_i, rng)
                )
                draft_tokens.append(tok_i)
                draft_probs.append(q_i)

                if step_i + 1 < k:
                    d_step_out = self.draft.forward(
                        [tok_i], kv_cache=d_cache, start_pos=d_cache.seq_len, last_only=True
                    )
                    cur_d_logits = d_step_out.logits[0, 0]
            stats.draft_time_s += time.perf_counter() - td0
            stats.total_draft_proposed += k

            # 2. Target verifies all k draft tokens in a single parallel forward pass
            tv0 = time.perf_counter()
            verify_out = self.target.forward(
                draft_tokens, kv_cache=t_cache, start_pos=cur_len, last_only=False
            )
            stats.target_verify_time_s += time.perf_counter() - tv0
            if expert_sum is not None and verify_out.expert_counts is not None:
                expert_sum += verify_out.expert_counts
            verify_logits = verify_out.logits[0]  # [k, V]

            # 3. Lossless FP64 rejection sampling
            target_logits_seq = [t_next_logits] + [verify_logits[j] for j in range(k)]
            n_accepted = 0
            rejected = False
            corrected_or_bonus: int | None = None

            for i in range(k):
                cand = draft_tokens[i]
                p_i = _filter_logits_fp64(
                    target_logits_seq[i],
                    temperature=cfg.temperature,
                    top_k=cfg.top_k,
                    top_p=cfg.top_p,
                )
                if cfg.verify_fp64_precision:
                    stats.max_prob_sum_drift = max(
                        stats.max_prob_sum_drift, abs(float(np.sum(p_i)) - 1.0)
                    )
                q_i = draft_probs[i]

                if cfg.temperature <= 0.0:
                    accept = cand == int(np.argmax(target_logits_seq[i]))
                else:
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
                    if cfg.temperature <= 0.0:
                        corrected_or_bonus = int(np.argmax(target_logits_seq[i]))
                    else:
                        residual = np.maximum(0.0, p_i - q_i)
                        res_sum = float(np.sum(residual))
                        if res_sum > 0.0:
                            residual /= res_sum
                            corrected_or_bonus = _sample_from_probs(residual, rng)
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
                    p_bonus = _filter_logits_fp64(
                        bonus_logits,
                        temperature=cfg.temperature,
                        top_k=cfg.top_k,
                        top_p=cfg.top_p,
                    )
                    if cfg.verify_fp64_precision:
                        stats.max_prob_sum_drift = max(
                            stats.max_prob_sum_drift, abs(float(np.sum(p_bonus)) - 1.0)
                        )
                    bonus_tok = (
                        int(np.argmax(bonus_logits))
                        if cfg.temperature <= 0.0
                        else _sample_from_probs(p_bonus, rng)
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

                    td1 = time.perf_counter()
                    d_step = self.draft.forward(
                        [draft_tokens[-1], corrected_or_bonus],
                        kv_cache=d_cache,
                        start_pos=d_cache.seq_len,
                        last_only=True,
                    )
                    stats.draft_time_s += time.perf_counter() - td1
                    d_next_logits = d_step.logits[0, 0]

                # Adaptive speculation depth
                if cfg.adaptive_draft_steps:
                    if n_accepted == k:
                        gamma = min(cfg.max_draft_steps, gamma + 1)
                    elif n_accepted == 0:
                        gamma = max(cfg.min_draft_steps, gamma - 1)
                    stats.final_draft_steps = gamma

            stats.total_time_s = time.perf_counter() - t_start
            stats.expert_counts = expert_sum.tolist() if expert_sum is not None else None
            yield SpeculativeChunk(token_ids=emitted, is_finished=done, stats=stats)
            if done:
                break

    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 64,
        config: SpeculativeConfig | None = None,
        eos_token_id: int | None | Literal["auto"] = "auto",
    ) -> tuple[list[int], SpeculativeStats]:
        all_tokens: list[int] = []
        last_stats = SpeculativeStats(prompt_tokens=len(prompt_ids))
        for chunk in self.generate_stream(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            config=config,
            eos_token_id=eos_token_id,
        ):
            all_tokens.extend(chunk.token_ids)
            last_stats = chunk.stats
        return all_tokens, last_stats
