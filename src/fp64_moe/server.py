from __future__ import annotations

import asyncio
import json
import math
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field, replace
from typing import Any

import anyio
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from .backend import backend_info
from .config import ModelConfig, ServerConfig, SpeculativeConfig
from .model import FP64MoETransformer
from .speculative import (
    SpeculativeChunk,
    SpeculativeDecoder,
    SpeculativeStats,
    autoregressive_generate,
    autoregressive_stream,
)
from .tokenizer import Tokenizer, create_tokenizer
from .toki_pona import TOKI_PONA_PROMPT


class CompletionRequest(BaseModel):
    model: str | None = Field(default=None, max_length=256)
    prompt: str = Field(..., max_length=262_144)
    max_tokens: int | None = Field(default=None, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    top_k: int = Field(default=0, ge=0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    stream: bool = False
    use_speculative: bool = True
    draft_steps: int | None = Field(default=None, ge=1, le=32)
    adaptive_draft_steps: bool = True
    seed: int | None = Field(default=None, ge=0)


class ChatMessage(BaseModel):
    role: str
    content: str = Field(..., max_length=262_144)


class ChatCompletionRequest(BaseModel):
    model: str | None = Field(default=None, max_length=256)
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=256)
    max_tokens: int | None = Field(default=None, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    top_k: int = Field(default=0, ge=0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    stream: bool = False
    use_speculative: bool = True
    draft_steps: int | None = Field(default=None, ge=1, le=32)
    adaptive_draft_steps: bool = True
    seed: int | None = Field(default=None, ge=0)


class BenchmarkRequest(BaseModel):
    prompt: str | None = Field(default=None, max_length=262_144)
    max_tokens: int = Field(default=32, ge=1, le=512)
    draft_steps: int | None = Field(default=None, ge=1, le=16)
    adaptive_draft_steps: bool = True
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    seed: int | None = Field(default=42, ge=0)


def _sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN, +/-Inf) with None for RFC-8259 JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(item) for item in value]
    return value


@dataclass
class ServerMetrics:
    total_requests: int = 0
    speculative_requests: int = 0
    autoregressive_requests: int = 0
    total_prompt_tokens: int = 0
    total_generated_tokens: int = 0
    total_draft_proposed: int = 0
    total_draft_accepted: int = 0
    max_prob_sum_drift: float = 0.0
    expert_routing_histogram: list[int] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def record(self, stats: SpeculativeStats, used_speculative: bool) -> None:
        with self._lock:
            self.total_requests += 1
            if used_speculative:
                self.speculative_requests += 1
            else:
                self.autoregressive_requests += 1
            self.total_prompt_tokens += stats.prompt_tokens
            self.total_generated_tokens += stats.generated_tokens
            self.total_draft_proposed += stats.total_draft_proposed
            self.total_draft_accepted += stats.total_draft_accepted
            # Propagate NaN instead of masking it via max(0.0, nan).
            if math.isnan(stats.max_prob_sum_drift) or math.isnan(self.max_prob_sum_drift):
                self.max_prob_sum_drift = math.nan
            elif stats.max_prob_sum_drift > self.max_prob_sum_drift:
                self.max_prob_sum_drift = stats.max_prob_sum_drift
            if stats.expert_counts is not None:
                if not self.expert_routing_histogram:
                    self.expert_routing_histogram = [0] * len(stats.expert_counts)
                for idx, cnt in enumerate(stats.expert_counts):
                    if idx < len(self.expert_routing_histogram):
                        self.expert_routing_histogram[idx] += int(cnt)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            mean_accept = (
                self.total_draft_accepted / float(self.total_draft_proposed)
                if self.total_draft_proposed > 0
                else 0.0
            )
            return {
                "total_requests": self.total_requests,
                "speculative_requests": self.speculative_requests,
                "autoregressive_requests": self.autoregressive_requests,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_generated_tokens": self.total_generated_tokens,
                "total_draft_proposed": self.total_draft_proposed,
                "total_draft_accepted": self.total_draft_accepted,
                "mean_acceptance_rate": mean_accept,
                "max_prob_sum_drift": self.max_prob_sum_drift,
                # Return a snapshot copy so concurrent record() calls cannot mutate caller views.
                "expert_routing_histogram": list(self.expert_routing_histogram),
            }


_CHAT_ROLES_TOKI_PONA = {
    "system": "lawa",
    "developer": "lawa",
    "user": "jan",
    "assistant": "ilo",
    "tool": "ilo pali",
}
_ALLOWED_CHAT_ROLES = frozenset(_CHAT_ROLES_TOKI_PONA)


def _format_chat_prompt(
    messages: list[ChatMessage],
    *,
    toki_pona: bool = False,
    max_chars: int | None = None,
) -> str:
    parts: list[str] = []
    suffix = "ilo.\n" if toki_pona else "<|assistant|>\n"
    total_chars = len(suffix)
    for message in messages:
        # Validate chat roles consistently across all tokenizers.
        if message.role not in _ALLOWED_CHAT_ROLES:
            raise HTTPException(status_code=400, detail=f"Unsupported chat role {message.role!r}")
        if toki_pona:
            # Role labels must also be representable in the model vocabulary.
            part = f"{_CHAT_ROLES_TOKI_PONA[message.role]}.\n{message.content}"
        else:
            part = f"<|{message.role}|>\n{message.content}"
        total_chars += len(part) + 1
        if max_chars is not None and total_chars > max_chars:
            raise HTTPException(
                status_code=400,
                detail=f"Prompt text length exceeds maximum allowed {max_chars} characters",
            )
        parts.append(part)
    parts.append(suffix)
    return "\n".join(parts)


@dataclass
class _AsyncWaiter:
    """Tracks an async semaphore waiter bound to its originating event loop."""

    loop: asyncio.AbstractEventLoop
    future: asyncio.Future[None]
    granted: bool = False


def _resolve_waiter(future: asyncio.Future[None]) -> None:
    if not future.done():
        future.set_result(None)


class _InferenceSemaphore:
    """Bounded concurrency guard that binds async waiters lazily per active event loop
    while preserving synchronous acquire(blocking=False)/release() for tests.
    """

    def __init__(self, value: int) -> None:
        if value < 1:
            raise ValueError("Semaphore value must be >= 1")
        self._value = value
        self._available = value
        self._lock = threading.Lock()
        self._sync_cond = threading.Condition(self._lock)
        # Waiters are bound to whichever event loop calls acquire_async(), avoiding
        # cross-loop RuntimeError when an app is exercised across multiple loops.
        self._async_waiters: deque[_AsyncWaiter] = deque()

    def _release_locked(self) -> None:
        """Transfer a freed slot to the next live async waiter or wake a sync waiter."""
        while self._async_waiters:
            waiter = self._async_waiters.popleft()
            if waiter.future.done():
                continue
            waiter.granted = True
            try:
                waiter.loop.call_soon_threadsafe(_resolve_waiter, waiter.future)
                return
            except RuntimeError:
                # The waiter's event loop was closed before notification; skip it.
                waiter.granted = False
        if self._available >= self._value:
            raise ValueError("Semaphore released too many times")
        self._available += 1
        self._sync_cond.notify()

    async def acquire_async(self, timeout_s: float) -> bool:
        """Acquire a concurrency slot on the active event loop, returning False on timeout."""
        loop = asyncio.get_running_loop()
        waiter: _AsyncWaiter | None = None
        with self._lock:
            if self._available > 0:
                self._available -= 1
                return True
            if timeout_s <= 0.0:
                return False
            waiter = _AsyncWaiter(loop=loop, future=loop.create_future())
            self._async_waiters.append(waiter)

        try:
            await asyncio.wait_for(waiter.future, timeout=timeout_s)
            return True
        except asyncio.TimeoutError:
            with self._lock:
                if waiter.granted:
                    # A slot was transferred right as wait_for timed out; return it.
                    self._release_locked()
                else:
                    try:
                        self._async_waiters.remove(waiter)
                    except ValueError:
                        pass
            return False
        except BaseException:
            with self._lock:
                if waiter.granted:
                    self._release_locked()
                else:
                    try:
                        self._async_waiters.remove(waiter)
                    except ValueError:
                        pass
            raise

    def release_async(self) -> None:
        """Release a slot previously acquired via acquire_async."""
        self.release()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        """Synchronous acquire for test/diagnostic hooks."""
        with self._sync_cond:
            if self._available > 0:
                self._available -= 1
                return True
            if not blocking:
                return False
            if timeout < 0:
                while self._available == 0:
                    self._sync_cond.wait()
                self._available -= 1
                return True
            deadline = time.monotonic() + timeout
            while self._available == 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._sync_cond.wait(timeout=remaining)
            self._available -= 1
            return True

    def release(self) -> None:
        """Synchronous release paired with acquire() or acquire_async()."""
        with self._lock:
            self._release_locked()


class _SlotReleasingStreamingResponse(StreamingResponse):
    """StreamingResponse that guarantees on_close runs even on unstarted or aborted streams."""

    def __init__(self, *args: Any, on_close: Callable[[], None], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._on_close()


def create_app(
    target_model: FP64MoETransformer | None = None,
    draft_model: FP64MoETransformer | None = None,
    tokenizer: Tokenizer | None = None,
    server_config: ServerConfig | None = None,
) -> FastAPI:
    """Create FastAPI speculative decoding server backed by FP64 MoE models."""
    cfg = server_config or ServerConfig()
    target = target_model or FP64MoETransformer(ModelConfig.tiny_target())
    # Propagate target precision and context length so the default draft matches target capabilities.
    draft = draft_model or FP64MoETransformer(
        replace(
            ModelConfig.tiny_draft(vocab_size=target.config.vocab_size),
            tokenizer=target.config.tokenizer,
            precision=target.config.precision,
            max_seq_len=target.config.max_seq_len,
        )
    )
    tok = tokenizer or create_tokenizer(target.config.tokenizer, target.config.vocab_size)
    if tok.name != target.config.tokenizer or tok.vocab_size != target.config.vocab_size:
        raise ValueError("The tokenizer must match the target model configuration")
    decoder = SpeculativeDecoder(target, draft)
    metrics = ServerMetrics()
    # Bound prompt character length before tokenizing to prevent memory-amplification DoS,
    # while leaving ample headroom (8x) for multi-char combining sequences (e.g. NFD in ITA2).
    max_prompt_chars = max(1, target.config.max_seq_len) * 8
    # Guard CPU-bound inference concurrency with a bounded semaphore.
    configured_concurrency = getattr(cfg, "max_concurrent_requests", None)
    max_concurrent = (
        max(1, min(4, os.cpu_count() or 1))
        if configured_concurrency is None
        else max(1, int(configured_concurrency))
    )
    inference_semaphore = _InferenceSemaphore(max_concurrent)
    configured_timeout = getattr(cfg, "inference_timeout_s", None)
    inference_timeout_s = (
        30.0 if configured_timeout is None else max(0.0, float(configured_timeout))
    )
    # Cache static parameter counts once so /health and /v1/models avoid re-walking layers.
    target_total_params = target.parameter_count()
    target_active_params = target.active_parameter_count()
    draft_total_params = draft.parameter_count()
    draft_active_params = draft.active_parameter_count()

    app = FastAPI(
        title="Twin Point Double Precision",
        version="0.1.0",
        description="Lossless speculative decoding server for Mixture-of-Experts LMs",
    )
    app.state.target_model = target
    app.state.draft_model = draft
    app.state.tokenizer = tok
    app.state.decoder = decoder
    app.state.metrics = metrics
    app.state.server_config = cfg
    app.state.inference_semaphore = inference_semaphore
    app.state.inference_timeout_s = inference_timeout_s

    async def _acquire_inference_slot_or_503() -> None:
        timeout_s = max(0.0, float(app.state.inference_timeout_s))
        if not await inference_semaphore.acquire_async(timeout_s):
            raise HTTPException(
                status_code=503,
                detail="Server busy; inference concurrency limit reached",
                headers={"Retry-After": "1"},
            )

    def _fp64_precision_payload(stats: SpeculativeStats) -> dict[str, Any]:
        return {
            "precision": target.config.precision,
            "dtype": target.config.compute_dtype.name,
            "compute_dtype": target.config.compute_dtype.name,
            "sampling_dtype": "float64",
            "max_prob_sum_drift": stats.max_prob_sum_drift,
        }

    # Status endpoints are async def so they run on the event loop without waiting
    # behind queued synchronous inference requests in the worker threadpool.
    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_id": cfg.model_id,
            "compute_dtype": target.config.compute_dtype.name,
            "backend": backend_info(),
            "target_model": {
                "name": target.config.name,
                "precision": target.config.precision,
                "parameter_dtype": target.config.parameter_storage,
                "compute_dtype": target.config.compute_dtype.name,
                "total_params": target_total_params,
                "active_params_per_token": target_active_params,
                "num_layers": target.config.num_layers,
                "hidden_dim": target.config.hidden_dim,
                "moe": target.config.moe.to_dict() if target.config.moe else None,
            },
            "draft_model": {
                "name": draft.config.name,
                "precision": draft.config.precision,
                "parameter_dtype": draft.config.parameter_storage,
                "compute_dtype": draft.config.compute_dtype.name,
                "total_params": draft_total_params,
                "active_params_per_token": draft_active_params,
                "num_layers": draft.config.num_layers,
                "hidden_dim": draft.config.hidden_dim,
                "moe": draft.config.moe.to_dict() if draft.config.moe else None,
            },
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": cfg.model_id,
                    "object": "model",
                    "owned_by": "twin-point-double-precision",
                    "precision": target.config.precision,
                    "dtype": target.config.parameter_storage,
                    "compute_dtype": target.config.compute_dtype.name,
                    "target_params": target_total_params,
                    "draft_params": draft_total_params,
                }
            ],
        }

    @app.get("/v1/metrics")
    async def get_metrics() -> dict[str, Any]:
        return _sanitize_json_value({
            "server_metrics": metrics.to_dict(),
            "target_precision": target.precision_tracker.summary(),
            "backend": backend_info(),
        })

    def _encode_prompt(prompt_text: str) -> list[int]:
        if len(prompt_text) > max_prompt_chars:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Prompt text length {len(prompt_text)} exceeds maximum allowed "
                    f"{max_prompt_chars} characters for max_seq_len {target.config.max_seq_len}"
                ),
            )
        try:
            ids = tok.encode(prompt_text, add_bos=True, add_eos=False)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not ids:
            raise HTTPException(status_code=400, detail="Prompt encoded to empty sequence")
        if len(ids) >= target.config.max_seq_len:
            raise HTTPException(
                status_code=400,
                detail=f"Prompt length {len(ids)} exceeds max_seq_len {target.config.max_seq_len}",
            )
        return ids

    def _finish_reason(token_ids: list[int], *, finished: bool = True) -> str | None:
        if not finished:
            return None
        # Both token limits and an exhausted context finish with the length reason.
        return "stop" if token_ids and token_ids[-1] == tok.eos_token_id else "length"

    def _resolve_generation_params(
        req: CompletionRequest | ChatCompletionRequest,
    ) -> tuple[int, SpeculativeConfig]:
        max_tokens = cfg.default_max_tokens if req.max_tokens is None else req.max_tokens
        draft_steps = cfg.default_draft_steps if req.draft_steps is None else req.draft_steps
        spec_cfg = SpeculativeConfig(
            draft_steps=draft_steps,
            max_draft_steps=max(8, draft_steps),
            adaptive_draft_steps=req.adaptive_draft_steps,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            seed=req.seed,
        )
        return max_tokens, spec_cfg

    def _stream_chunks(
        prompt_ids: list[int],
        max_tokens: int,
        req: CompletionRequest | ChatCompletionRequest,
        spec_cfg: SpeculativeConfig,
    ) -> Iterator[SpeculativeChunk]:
        if req.use_speculative:
            return decoder.generate_stream(
                prompt_ids=prompt_ids,
                max_new_tokens=max_tokens,
                config=spec_cfg,
                eos_token_id=tok.eos_token_id,
            )
        return autoregressive_stream(
            model=target,
            prompt_ids=prompt_ids,
            max_new_tokens=max_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            eos_token_id=tok.eos_token_id,
            seed=req.seed,
        )

    def _generate_tokens(
        prompt_ids: list[int],
        max_tokens: int,
        req: CompletionRequest | ChatCompletionRequest,
        spec_cfg: SpeculativeConfig,
    ) -> tuple[list[int], SpeculativeStats]:
        if req.use_speculative:
            return decoder.generate(
                prompt_ids=prompt_ids,
                max_new_tokens=max_tokens,
                config=spec_cfg,
                eos_token_id=tok.eos_token_id,
            )
        return autoregressive_generate(
            model=target,
            prompt_ids=prompt_ids,
            max_new_tokens=max_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            eos_token_id=tok.eos_token_id,
            seed=req.seed,
        )

    _stream_end = object()

    def _make_sse_response(
        *,
        prompt_ids: list[int],
        max_tokens: int,
        req: CompletionRequest | ChatCompletionRequest,
        spec_cfg: SpeculativeConfig,
        build_payload: Callable[[int, SpeculativeChunk, str], dict[str, Any]],
    ) -> StreamingResponse:
        # Idempotent guard + worker coordination so the semaphore and generator
        # are finalized at most once, and never while next(gen) is still executing
        # in a worker thread after an early client disconnect.
        slot_released = False
        metrics_recorded = False
        last_stats: SpeculativeStats | None = None
        state_lock = threading.Lock()
        worker_idle = threading.Event()
        worker_idle.set()
        in_flight = False
        close_deferred = False
        gen_closed = False
        gen: Iterator[SpeculativeChunk] | None = None
        try:
            stream_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            stream_loop = None

        def _close_gen_if_needed() -> None:
            close_fn = getattr(gen, "close", None) if gen is not None else None
            if callable(close_fn):
                close_fn()

        def _finalize_stream() -> None:
            nonlocal slot_released, metrics_recorded
            with state_lock:
                should_record = not metrics_recorded and last_stats is not None
                if should_record:
                    metrics_recorded = True
                stats_to_record = last_stats
                should_release = not slot_released
                if should_release:
                    slot_released = True
            if should_record and stats_to_record is not None:
                metrics.record(stats_to_record, used_speculative=req.use_speculative)
            if should_release:
                inference_semaphore.release_async()

        def _schedule_finalize_on_loop() -> None:
            if stream_loop is not None and not stream_loop.is_closed():
                try:
                    stream_loop.call_soon_threadsafe(_finalize_stream)
                    return
                except RuntimeError:
                    pass
            _finalize_stream()

        def _request_close_and_finalize() -> None:
            nonlocal close_deferred, gen_closed
            should_close_now = False
            with state_lock:
                close_deferred = True
                if in_flight:
                    # A worker thread is inside next(gen); defer gen.close() and
                    # semaphore release until _next_chunk() exits its finally block.
                    return
                if not gen_closed:
                    gen_closed = True
                    should_close_now = True
            if should_close_now:
                try:
                    _close_gen_if_needed()
                finally:
                    _finalize_stream()
            else:
                _finalize_stream()

        def _next_chunk() -> Any:
            nonlocal in_flight, gen_closed
            with state_lock:
                if close_deferred or gen_closed or gen is None:
                    return _stream_end
                in_flight = True
                worker_idle.clear()
            try:
                return next(gen, _stream_end)
            finally:
                should_finalize = False
                with state_lock:
                    in_flight = False
                    worker_idle.set()
                    if close_deferred and not gen_closed:
                        gen_closed = True
                        should_finalize = True
                if should_finalize:
                    try:
                        _close_gen_if_needed()
                    finally:
                        _schedule_finalize_on_loop()

        async def event_stream() -> AsyncIterator[str]:
            nonlocal last_stats, gen, stream_loop
            stream_loop = asyncio.get_running_loop()
            decode_chunk = tok.decoder(prompt_ids)
            with state_lock:
                if close_deferred:
                    return
                gen = _stream_chunks(prompt_ids, max_tokens, req, spec_cfg)
            idx = 0
            try:
                while True:
                    chunk = await anyio.to_thread.run_sync(_next_chunk)
                    if chunk is _stream_end:
                        break
                    assert isinstance(chunk, SpeculativeChunk)
                    last_stats = chunk.stats
                    text_piece = decode_chunk(chunk.token_ids, final=chunk.is_finished)
                    payload = build_payload(idx, chunk, text_piece)
                    if chunk.is_finished:
                        payload["speculative_stats"] = chunk.stats.to_dict()
                    yield f"data: {json.dumps(_sanitize_json_value(payload), allow_nan=False)}\n\n"
                    idx += 1
                yield "data: [DONE]\n\n"
            finally:
                _request_close_and_finalize()

        try:
            return _SlotReleasingStreamingResponse(
                event_stream(),
                media_type="text/event-stream",
                background=BackgroundTask(_request_close_and_finalize),
                on_close=_request_close_and_finalize,
            )
        except BaseException:
            _request_close_and_finalize()
            raise

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest) -> Any:
        prompt_ids = _encode_prompt(req.prompt)
        req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        max_tokens, spec_cfg = _resolve_generation_params(req)
        model_name = cfg.model_id if req.model is None else req.model

        # Acquire before returning StreamingResponse or running compute so busy servers return 503.
        await _acquire_inference_slot_or_503()

        if req.stream:
            def _build_completion_chunk(_idx: int, chunk: SpeculativeChunk, text_piece: str) -> dict[str, Any]:
                return {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "text": text_piece,
                            "token_ids": chunk.token_ids,
                            "finish_reason": _finish_reason(chunk.token_ids, finished=chunk.is_finished),
                        }
                    ],
                }

            return _make_sse_response(
                prompt_ids=prompt_ids,
                max_tokens=max_tokens,
                req=req,
                spec_cfg=spec_cfg,
                build_payload=_build_completion_chunk,
            )

        try:
            gen_ids, stats = await anyio.to_thread.run_sync(
                _generate_tokens, prompt_ids, max_tokens, req, spec_cfg
            )
        finally:
            inference_semaphore.release_async()
        metrics.record(stats, used_speculative=req.use_speculative)
        text = tok.decoder(prompt_ids)(gen_ids, final=True)
        finish_reason = _finish_reason(gen_ids)
        return _sanitize_json_value({
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "text": text,
                    "token_ids": gen_ids,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(gen_ids),
                "total_tokens": len(prompt_ids) + len(gen_ids),
            },
            "speculative_stats": stats.to_dict(),
            "fp64_precision": _fp64_precision_payload(stats),
        })

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> Any:
        prompt_text = _format_chat_prompt(
            req.messages,
            toki_pona=tok.name == "toki-pona",
            max_chars=max_prompt_chars,
        )
        prompt_ids = _encode_prompt(prompt_text)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        max_tokens, spec_cfg = _resolve_generation_params(req)
        model_name = cfg.model_id if req.model is None else req.model

        await _acquire_inference_slot_or_503()

        if req.stream:
            def _build_chat_chunk(idx: int, chunk: SpeculativeChunk, text_piece: str) -> dict[str, Any]:
                delta: dict[str, Any] = {"content": text_piece}
                if idx == 0:
                    delta["role"] = "assistant"
                return {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": _finish_reason(chunk.token_ids, finished=chunk.is_finished),
                        }
                    ],
                }

            return _make_sse_response(
                prompt_ids=prompt_ids,
                max_tokens=max_tokens,
                req=req,
                spec_cfg=spec_cfg,
                build_payload=_build_chat_chunk,
            )

        try:
            gen_ids, stats = await anyio.to_thread.run_sync(
                _generate_tokens, prompt_ids, max_tokens, req, spec_cfg
            )
        finally:
            inference_semaphore.release_async()
        metrics.record(stats, used_speculative=req.use_speculative)
        text = tok.decoder(prompt_ids)(gen_ids, final=True)
        finish_reason = _finish_reason(gen_ids)
        return _sanitize_json_value({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(gen_ids),
                "total_tokens": len(prompt_ids) + len(gen_ids),
            },
            "speculative_stats": stats.to_dict(),
            "fp64_precision": _fp64_precision_payload(stats),
        })

    @app.post("/v1/speculative/benchmark")
    async def benchmark(req: BenchmarkRequest) -> dict[str, Any]:
        default = (TOKI_PONA_PROMPT if tok.name == "toki-pona"
                   else "Explain why FP64 precision matters in Mixture-of-Experts routing:")
        prompt_ids = _encode_prompt(default if req.prompt is None else req.prompt)
        draft_steps = cfg.default_draft_steps if req.draft_steps is None else req.draft_steps
        spec_cfg = SpeculativeConfig(
            draft_steps=draft_steps,
            max_draft_steps=max(8, draft_steps),
            adaptive_draft_steps=req.adaptive_draft_steps,
            temperature=req.temperature,
            seed=req.seed,
        )

        def _run_benchmark() -> tuple[list[int], SpeculativeStats, list[int], SpeculativeStats]:
            s_tokens, s_stats = decoder.generate(
                prompt_ids=prompt_ids,
                max_new_tokens=req.max_tokens,
                config=spec_cfg,
                eos_token_id=tok.eos_token_id,
            )
            b_tokens, b_stats = autoregressive_generate(
                model=target,
                prompt_ids=prompt_ids,
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
                eos_token_id=tok.eos_token_id,
                seed=req.seed,
            )
            return s_tokens, s_stats, b_tokens, b_stats

        await _acquire_inference_slot_or_503()
        try:
            spec_tokens, spec_stats, base_tokens, base_stats = await anyio.to_thread.run_sync(_run_benchmark)
        finally:
            inference_semaphore.release_async()

        speedup = (
            base_stats.total_time_s / spec_stats.total_time_s
            if spec_stats.total_time_s > 0.0
            else 0.0
        )
        return _sanitize_json_value({
            "exact_greedy_match": (spec_tokens == base_tokens) if req.temperature == 0.0 else None,
            "speedup_ratio": speedup,
            "speculative": spec_stats.to_dict(),
            "autoregressive": base_stats.to_dict(),
            "fp64_precision": {
                "precision": target.config.precision,
                "compute_dtype": target.config.compute_dtype.name,
                "sampling_dtype": "float64",
                "speculative_max_prob_sum_drift": spec_stats.max_prob_sum_drift,
                "autoregressive_max_prob_sum_drift": base_stats.max_prob_sum_drift,
            },
        })

    return app
