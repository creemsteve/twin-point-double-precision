from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .backend import backend_info
from .config import ModelConfig, ServerConfig, SpeculativeConfig
from .model import FP64MoETransformer
from .speculative import SpeculativeDecoder, SpeculativeStats, autoregressive_generate
from .tokenizer import Tokenizer, create_tokenizer
from .toki_pona import TOKI_PONA_PROMPT


class CompletionRequest(BaseModel):
    model: str = "fp64-moe-spec"
    prompt: str
    max_tokens: int = Field(default=64, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    top_k: int = Field(default=0, ge=0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    stream: bool = False
    use_speculative: bool = True
    draft_steps: int = Field(default=4, ge=1, le=32)
    adaptive_draft_steps: bool = True
    seed: int | None = None


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "fp64-moe-spec"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=64, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    top_k: int = Field(default=0, ge=0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    stream: bool = False
    use_speculative: bool = True
    draft_steps: int = Field(default=4, ge=1, le=32)
    adaptive_draft_steps: bool = True
    seed: int | None = None


class BenchmarkRequest(BaseModel):
    prompt: str | None = None
    max_tokens: int = Field(default=32, ge=1, le=512)
    draft_steps: int = Field(default=4, ge=1, le=16)
    adaptive_draft_steps: bool = True
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    seed: int | None = 42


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

    def record(self, stats: SpeculativeStats, used_speculative: bool) -> None:
        self.total_requests += 1
        if used_speculative:
            self.speculative_requests += 1
        else:
            self.autoregressive_requests += 1
        self.total_prompt_tokens += stats.prompt_tokens
        self.total_generated_tokens += stats.generated_tokens
        self.total_draft_proposed += stats.total_draft_proposed
        self.total_draft_accepted += stats.total_draft_accepted
        self.max_prob_sum_drift = max(self.max_prob_sum_drift, stats.max_prob_sum_drift)
        if stats.expert_counts is not None:
            if not self.expert_routing_histogram:
                self.expert_routing_histogram = [0] * len(stats.expert_counts)
            for idx, cnt in enumerate(stats.expert_counts):
                if idx < len(self.expert_routing_histogram):
                    self.expert_routing_histogram[idx] += int(cnt)

    def to_dict(self) -> dict[str, Any]:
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
            "expert_routing_histogram": self.expert_routing_histogram,
        }


def _format_chat_prompt(messages: list[ChatMessage], *, toki_pona: bool = False) -> str:
    if toki_pona:
        # Role labels must also be representable in the model vocabulary.
        roles = {"system": "lawa", "developer": "lawa", "user": "jan", "assistant": "ilo", "tool": "ilo pali"}
        try:
            turns = [f"{roles[message.role]}.\n{message.content}" for message in messages]
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=f"Unsupported chat role {exc.args[0]!r}") from exc
        return "\n".join([*turns, "ilo.\n"])
    parts = [f"<|{m.role}|>\n{m.content}" for m in messages]
    parts.append("<|assistant|>\n")
    return "\n".join(parts)


def create_app(
    target_model: FP64MoETransformer | None = None,
    draft_model: FP64MoETransformer | None = None,
    tokenizer: Tokenizer | None = None,
    server_config: ServerConfig | None = None,
) -> FastAPI:
    """Create FastAPI speculative decoding server backed by FP64 MoE models."""
    cfg = server_config or ServerConfig()
    target = target_model or FP64MoETransformer(ModelConfig.tiny_target())
    draft = draft_model or FP64MoETransformer(
        replace(ModelConfig.tiny_draft(vocab_size=target.config.vocab_size), tokenizer=target.config.tokenizer,
                precision="int4" if target.config.precision == "int4" else "fp64")
    )
    tok = tokenizer or create_tokenizer(target.config.tokenizer, target.config.vocab_size)
    if tok.name != target.config.tokenizer or tok.vocab_size != target.config.vocab_size:
        raise ValueError("The tokenizer must match the target model configuration")
    decoder = SpeculativeDecoder(target, draft)
    metrics = ServerMetrics()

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

    @app.get("/health")
    def health() -> dict[str, Any]:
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
                "total_params": target.parameter_count(),
                "active_params_per_token": target.active_parameter_count(),
                "num_layers": target.config.num_layers,
                "hidden_dim": target.config.hidden_dim,
                "moe": target.config.moe.to_dict() if target.config.moe else None,
            },
            "draft_model": {
                "name": draft.config.name,
                "precision": draft.config.precision,
                "parameter_dtype": draft.config.parameter_storage,
                "compute_dtype": draft.config.compute_dtype.name,
                "total_params": draft.parameter_count(),
                "active_params_per_token": draft.active_parameter_count(),
                "num_layers": draft.config.num_layers,
                "hidden_dim": draft.config.hidden_dim,
                "moe": draft.config.moe.to_dict() if draft.config.moe else None,
            },
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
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
                    "target_params": target.parameter_count(),
                    "draft_params": draft.parameter_count(),
                }
            ],
        }

    @app.get("/v1/metrics")
    def get_metrics() -> dict[str, Any]:
        return {
            "server_metrics": metrics.to_dict(),
            "target_precision": target.precision_tracker.summary(),
            "backend": backend_info(),
        }

    def _encode_prompt(prompt_text: str) -> list[int]:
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

    @app.post("/v1/completions")
    def completions(req: CompletionRequest) -> Any:
        prompt_ids = _encode_prompt(req.prompt)
        req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream and req.use_speculative:
            spec_cfg = SpeculativeConfig(
                draft_steps=req.draft_steps,
                adaptive_draft_steps=req.adaptive_draft_steps,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                seed=req.seed,
            )

            def event_stream() -> Iterator[str]:
                decode_chunk = tok.decoder(prompt_ids)
                last_stats: SpeculativeStats | None = None
                for chunk in decoder.generate_stream(
                    prompt_ids=prompt_ids,
                    max_new_tokens=req.max_tokens,
                    config=spec_cfg,
                    eos_token_id=tok.eos_token_id,
                ):
                    last_stats = chunk.stats
                    text_piece = decode_chunk(chunk.token_ids)
                    payload = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": req.model,
                        "choices": [
                            {
                                "index": 0,
                                "text": text_piece,
                                "token_ids": chunk.token_ids,
                                "finish_reason": ("length" if tok.eos_token_id is None else "stop")
                                if chunk.is_finished else None,
                            }
                        ],
                    }
                    if chunk.is_finished:
                        payload["speculative_stats"] = chunk.stats.to_dict()
                    yield f"data: {json.dumps(payload)}\n\n"
                if last_stats is not None:
                    metrics.record(last_stats, used_speculative=True)
                yield "data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        if req.use_speculative:
            spec_cfg = SpeculativeConfig(
                draft_steps=req.draft_steps,
                adaptive_draft_steps=req.adaptive_draft_steps,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                seed=req.seed,
            )
            gen_ids, stats = decoder.generate(
                prompt_ids=prompt_ids,
                max_new_tokens=req.max_tokens,
                config=spec_cfg,
                eos_token_id=tok.eos_token_id,
            )
        else:
            gen_ids, stats = autoregressive_generate(
                model=target,
                prompt_ids=prompt_ids,
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                eos_token_id=tok.eos_token_id,
                seed=req.seed,
            )

        metrics.record(stats, used_speculative=req.use_speculative)
        text = tok.decoder(prompt_ids)(gen_ids)
        finish_reason = (
            "stop" if (gen_ids and gen_ids[-1] == tok.eos_token_id) else "length"
        )
        return {
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": req.model,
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
            "fp64_precision": {
                "dtype": "float64",
                "max_prob_sum_drift": stats.max_prob_sum_drift,
            },
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest) -> Any:
        prompt_text = _format_chat_prompt(req.messages, toki_pona=tok.name == "toki-pona")
        prompt_ids = _encode_prompt(prompt_text)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream and req.use_speculative:
            spec_cfg = SpeculativeConfig(
                draft_steps=req.draft_steps,
                adaptive_draft_steps=req.adaptive_draft_steps,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                seed=req.seed,
            )

            def chat_stream() -> Iterator[str]:
                decode_chunk = tok.decoder(prompt_ids)
                last_stats: SpeculativeStats | None = None
                for idx, chunk in enumerate(
                    decoder.generate_stream(
                        prompt_ids=prompt_ids,
                        max_new_tokens=req.max_tokens,
                        config=spec_cfg,
                        eos_token_id=tok.eos_token_id,
                    )
                ):
                    last_stats = chunk.stats
                    text_piece = decode_chunk(chunk.token_ids)
                    delta: dict[str, Any] = {"content": text_piece}
                    if idx == 0:
                        delta["role"] = "assistant"
                    payload: dict[str, Any] = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta,
                                "finish_reason": ("length" if tok.eos_token_id is None else "stop")
                                if chunk.is_finished else None,
                            }
                        ],
                    }
                    if chunk.is_finished:
                        payload["speculative_stats"] = chunk.stats.to_dict()
                    yield f"data: {json.dumps(payload)}\n\n"
                if last_stats is not None:
                    metrics.record(last_stats, used_speculative=True)
                yield "data: [DONE]\n\n"

            return StreamingResponse(chat_stream(), media_type="text/event-stream")

        if req.use_speculative:
            spec_cfg = SpeculativeConfig(
                draft_steps=req.draft_steps,
                adaptive_draft_steps=req.adaptive_draft_steps,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                seed=req.seed,
            )
            gen_ids, stats = decoder.generate(
                prompt_ids=prompt_ids,
                max_new_tokens=req.max_tokens,
                config=spec_cfg,
                eos_token_id=tok.eos_token_id,
            )
        else:
            gen_ids, stats = autoregressive_generate(
                model=target,
                prompt_ids=prompt_ids,
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                eos_token_id=tok.eos_token_id,
                seed=req.seed,
            )

        metrics.record(stats, used_speculative=req.use_speculative)
        text = tok.decoder(prompt_ids)(gen_ids)
        finish_reason = (
            "stop" if (gen_ids and gen_ids[-1] == tok.eos_token_id) else "length"
        )
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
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
        }

    @app.post("/v1/speculative/benchmark")
    def benchmark(req: BenchmarkRequest) -> dict[str, Any]:
        default = (TOKI_PONA_PROMPT if tok.name == "toki-pona"
                   else "Explain why FP64 precision matters in Mixture-of-Experts routing:")
        prompt_ids = _encode_prompt(default if req.prompt is None else req.prompt)
        spec_cfg = SpeculativeConfig(
            draft_steps=req.draft_steps,
            adaptive_draft_steps=req.adaptive_draft_steps,
            temperature=req.temperature,
            seed=req.seed,
        )
        spec_tokens, spec_stats = decoder.generate(
            prompt_ids=prompt_ids,
            max_new_tokens=req.max_tokens,
            config=spec_cfg,
            eos_token_id=tok.eos_token_id,
        )
        base_tokens, base_stats = autoregressive_generate(
            model=target,
            prompt_ids=prompt_ids,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            eos_token_id=tok.eos_token_id,
            seed=req.seed,
        )
        speedup = (
            base_stats.total_time_s / spec_stats.total_time_s
            if spec_stats.total_time_s > 0.0
            else 0.0
        )
        return {
            "exact_greedy_match": (spec_tokens == base_tokens) if req.temperature == 0.0 else None,
            "speedup_ratio": speedup,
            "speculative": spec_stats.to_dict(),
            "autoregressive": base_stats.to_dict(),
            "fp64_precision": {
                "speculative_max_prob_sum_drift": spec_stats.max_prob_sum_drift,
                "autoregressive_max_prob_sum_drift": base_stats.max_prob_sum_drift,
            },
        }

    return app
