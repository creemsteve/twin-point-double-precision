from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Literal, get_args

import numpy as np

from .tokenizer import TOKENIZERS, TokenizerName, create_tokenizer


Precision = Literal["fp64", "fp32", "fp16", "fp8", "fp4", "int4", "int2", "int1"]
PRECISIONS = get_args(Precision)
QUANTIZED_PRECISIONS = ("fp8", "fp4", "int2", "int1")


@dataclass
class MoEConfig:
    """Configuration for Mixture-of-Experts FFN layers in FP64."""

    num_experts: int = 8
    num_experts_per_tok: int = 2
    num_shared_experts: int = 1
    expert_hidden_dim: int = 256
    shared_expert_hidden_dim: int | None = None
    router_jitter_noise: float = 0.0
    aux_loss_coef: float = 0.01
    router_z_loss_coef: float = 0.001
    capacity_factor: float | None = None
    norm_topk_prob: bool = True

    def __post_init__(self) -> None:
        if self.num_experts < 1:
            raise ValueError("num_experts must be >= 1")
        if not (1 <= self.num_experts_per_tok <= self.num_experts):
            raise ValueError("num_experts_per_tok must be in [1, num_experts]")
        if self.num_shared_experts < 0:
            raise ValueError("num_shared_experts must be >= 0")
        if self.expert_hidden_dim <= 0:
            raise ValueError("expert_hidden_dim must be positive")
        if self.shared_expert_hidden_dim is None:
            self.shared_expert_hidden_dim = self.expert_hidden_dim
        if self.shared_expert_hidden_dim <= 0:
            raise ValueError("shared_expert_hidden_dim must be positive")
        if self.capacity_factor is not None and (
            not math.isfinite(self.capacity_factor) or self.capacity_factor <= 0.0
        ):
            raise ValueError("capacity_factor must be positive and finite")
        if not math.isfinite(self.router_jitter_noise) or self.router_jitter_noise < 0.0:
            raise ValueError("router_jitter_noise must be finite and >= 0.0")
        if not math.isfinite(self.aux_loss_coef) or self.aux_loss_coef < 0.0:
            raise ValueError("aux_loss_coef must be finite and >= 0.0")
        if not math.isfinite(self.router_z_loss_coef) or self.router_z_loss_coef < 0.0:
            raise ValueError("router_z_loss_coef must be finite and >= 0.0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MoEConfig:
        return cls(**data)


@dataclass
class ModelConfig:
    """Configuration for a Transformer (MoE or Dense Draft)."""

    name: str = "fp64-moe-target"
    vocab_size: int = 512
    hidden_dim: int = 128
    num_layers: int = 4
    num_heads: int = 4
    num_kv_heads: int = 2
    head_dim: int | None = None
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-12
    tie_word_embeddings: bool = True
    dense_intermediate_dim: int = 256
    moe: MoEConfig | None = field(default_factory=MoEConfig)
    init_std: float = 0.02
    seed: int = 42
    precision: Precision = "fp64"
    tokenizer: TokenizerName = "byte"

    def __post_init__(self) -> None:
        if self.tokenizer not in TOKENIZERS:
            raise ValueError(f"Unknown tokenizer: {self.tokenizer!r}")
        if self.tokenizer != "byte":
            create_tokenizer(self.tokenizer, self.vocab_size)
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {self.precision!r}")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if self.num_kv_heads <= 0:
            raise ValueError("num_kv_heads must be positive")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if self.head_dim is None:
            if self.hidden_dim % self.num_heads != 0:
                raise ValueError("hidden_dim must be divisible by num_heads")
            self.head_dim = self.hidden_dim // self.num_heads
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.head_dim <= 0:
            raise ValueError("head_dim must be positive")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0.0:
            raise ValueError("rope_theta must be positive and finite")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0:
            raise ValueError("rms_norm_eps must be positive")
        if self.moe is None and self.dense_intermediate_dim <= 0:
            raise ValueError("dense_intermediate_dim must be positive when moe is None")
        if not math.isfinite(self.init_std) or self.init_std < 0.0:
            raise ValueError("init_std must be finite and >= 0.0")

    @property
    def parameter_dtype(self) -> np.dtype:
        # INT4 uses FP32 at the math boundary. Its persistent buffers are packed.
        return np.dtype({"fp64": np.float64, "fp16": np.float16}.get(self.precision, np.float32))

    @property
    def parameter_storage(self) -> str:
        return "int4" if self.precision == "int4" else self.parameter_dtype.name

    @property
    def compute_dtype(self) -> np.dtype:
        # Half precision saves storage. Reductions and gradients use at least FP32.
        return np.result_type(self.parameter_dtype, np.float32)

    @property
    def num_kv_groups(self) -> int:
        return self.num_heads // self.num_kv_heads

    @classmethod
    def tiny_target(cls, vocab_size: int = 512, seed: int = 42, *, precision: Precision = "fp64") -> ModelConfig:
        return cls(
            name="fp64-moe-tiny-target",
            vocab_size=vocab_size,
            hidden_dim=128,
            num_layers=4,
            num_heads=4,
            num_kv_heads=2,
            max_seq_len=1024,
            rms_norm_eps=1e-12,
            moe=MoEConfig(
                num_experts=8,
                num_experts_per_tok=2,
                num_shared_experts=1,
                expert_hidden_dim=192,
            ),
            seed=seed,
            precision=precision,
        )

    @classmethod
    def tiny_draft(cls, vocab_size: int = 512, seed: int = 101, *, precision: Precision = "fp64") -> ModelConfig:
        return cls(
            name="fp64-moe-tiny-draft",
            vocab_size=vocab_size,
            hidden_dim=64,
            num_layers=2,
            num_heads=2,
            num_kv_heads=1,
            max_seq_len=1024,
            rms_norm_eps=1e-12,
            dense_intermediate_dim=128,
            moe=MoEConfig(
                num_experts=4,
                num_experts_per_tok=1,
                num_shared_experts=0,
                expert_hidden_dim=96,
            ),
            seed=seed,
            precision=precision,
        )

    @classmethod
    def small_target(cls, vocab_size: int = 1024, seed: int = 42, *, precision: Precision = "fp64") -> ModelConfig:
        return cls(
            name="fp64-moe-small-target",
            vocab_size=vocab_size,
            hidden_dim=256,
            num_layers=6,
            num_heads=8,
            num_kv_heads=2,
            max_seq_len=2048,
            rms_norm_eps=1e-12,
            moe=MoEConfig(
                num_experts=16,
                num_experts_per_tok=2,
                num_shared_experts=2,
                expert_hidden_dim=384,
            ),
            seed=seed,
            precision=precision,
        )

    @classmethod
    def small_draft(cls, vocab_size: int = 1024, seed: int = 101, *, precision: Precision = "fp64") -> ModelConfig:
        return cls(
            name="fp64-moe-small-draft",
            vocab_size=vocab_size,
            hidden_dim=128,
            num_layers=2,
            num_heads=4,
            num_kv_heads=1,
            max_seq_len=2048,
            rms_norm_eps=1e-12,
            dense_intermediate_dim=256,
            moe=None,
            seed=seed,
            precision=precision,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        payload = dict(data)
        moe_data = payload.get("moe")
        if moe_data is not None and isinstance(moe_data, dict):
            payload["moe"] = MoEConfig.from_dict(moe_data)
        return cls(**payload)


@dataclass
class SpeculativeConfig:
    """Configuration for lossless FP64 speculative decoding."""

    draft_steps: int = 4
    adaptive_draft_steps: bool = True
    min_draft_steps: int = 1
    max_draft_steps: int = 8
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int | None = None
    verify_fp64_precision: bool = True

    def __post_init__(self) -> None:
        if self.draft_steps < 1:
            raise ValueError("draft_steps must be >= 1")
        if self.min_draft_steps < 1 or self.min_draft_steps > self.max_draft_steps:
            raise ValueError("invalid min_draft_steps / max_draft_steps")
        # Adaptive speculation preserves user-configured draft_steps > max_draft_steps,
        # so only enforce the lower bound against min_draft_steps.
        if self.adaptive_draft_steps and self.draft_steps < self.min_draft_steps:
            raise ValueError(
                "draft_steps must be >= min_draft_steps when adaptive_draft_steps is True"
            )
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError("temperature must be finite and >= 0.0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0.0, 1.0]")


@dataclass
class ServerConfig:
    """Configuration for the FastAPI Speculative Decoding Server."""

    host: str = "0.0.0.0"
    port: int = 8000
    model_id: str = "fp64-moe-spec"
    default_max_tokens: int = 128
    default_draft_steps: int = 4
    max_concurrent_requests: int | None = None
    inference_timeout_s: float | None = None

    def __post_init__(self) -> None:
        if self.default_max_tokens < 1:
            raise ValueError("default_max_tokens must be >= 1")
        if self.default_draft_steps < 1:
            raise ValueError("default_draft_steps must be >= 1")
        if self.max_concurrent_requests is not None and self.max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be >= 1")
        if self.inference_timeout_s is not None and (
            not math.isfinite(self.inference_timeout_s) or self.inference_timeout_s < 0.0
        ):
            raise ValueError("inference_timeout_s must be finite and >= 0.0")
