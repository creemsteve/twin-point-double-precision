from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from .backend import backend_info
from .config import ModelConfig, ServerConfig, SpeculativeConfig
from .model import FP64MoETransformer
from .server import create_app
from .speculative import SpeculativeDecoder, autoregressive_generate
from .tokenizer import ByteTokenizer


def _load_or_create_models(
    target_ckpt: str | None,
    draft_ckpt: str | None,
    preset: str = "tiny",
) -> tuple[FP64MoETransformer, FP64MoETransformer]:
    if target_ckpt:
        target = FP64MoETransformer.load_checkpoint(target_ckpt)
    else:
        t_cfg = (
            ModelConfig.small_target() if preset == "small" else ModelConfig.tiny_target()
        )
        target = FP64MoETransformer(t_cfg)

    if draft_ckpt:
        draft = FP64MoETransformer.load_checkpoint(draft_ckpt)
    else:
        d_cfg = (
            ModelConfig.small_draft(vocab_size=target.config.vocab_size)
            if preset == "small"
            else ModelConfig.tiny_draft(vocab_size=target.config.vocab_size)
        )
        draft = FP64MoETransformer(d_cfg)
    return target, draft


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="fp64-moe",
        description="FP64 Mixture-of-Experts LM & Speculative Decoding Server CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show FP64 backend & AVX2/FMA kernel status")
    p_info.add_argument("--preset", choices=["tiny", "small"], default="tiny")

    p_init = sub.add_parser("init-checkpoint", help="Initialize and save FP64 target/draft checkpoints")
    p_init.add_argument("--out-dir", type=Path, required=True)
    p_init.add_argument("--preset", choices=["tiny", "small"], default="tiny")

    p_bench = sub.add_parser("benchmark", help="Run FP64 speculative vs autoregressive benchmark")
    p_bench.add_argument("--prompt", default="FP64 precision enables exact MoE routing:")
    p_bench.add_argument("--max-tokens", type=int, default=32)
    p_bench.add_argument("--draft-steps", type=int, default=4)
    p_bench.add_argument("--temperature", type=float, default=0.0)
    p_bench.add_argument("--preset", choices=["tiny", "small"], default="tiny")
    p_bench.add_argument("--target-ckpt", default=None)
    p_bench.add_argument("--draft-ckpt", default=None)

    p_serve = sub.add_parser("serve", help="Start the FastAPI speculative decoding server")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--preset", choices=["tiny", "small"], default="tiny")
    p_serve.add_argument("--target-ckpt", default=None)
    p_serve.add_argument("--draft-ckpt", default=None)

    args = parser.parse_args()

    if args.command == "info":
        target, draft = _load_or_create_models(None, None, preset=args.preset)
        print(
            json.dumps(
                {
                    "backend": backend_info(),
                    "target_params": target.parameter_count(),
                    "target_active_params": target.active_parameter_count(),
                    "draft_params": draft.parameter_count(),
                },
                indent=2,
            )
        )
    elif args.command == "init-checkpoint":
        target, draft = _load_or_create_models(None, None, preset=args.preset)
        target_dir = target.save_checkpoint(args.out_dir / "target")
        draft_dir = draft.save_checkpoint(args.out_dir / "draft")
        print(f"Saved FP64 checkpoints to {target_dir} and {draft_dir}")
    elif args.command == "benchmark":
        target, draft = _load_or_create_models(
            args.target_ckpt, args.draft_ckpt, preset=args.preset
        )
        tok = ByteTokenizer(vocab_size=target.config.vocab_size)
        prompt_ids = tok.encode(args.prompt)
        decoder = SpeculativeDecoder(target, draft)
        spec_tokens, spec_stats = decoder.generate(
            prompt_ids,
            max_new_tokens=args.max_tokens,
            config=SpeculativeConfig(
                draft_steps=args.draft_steps,
                temperature=args.temperature,
                seed=42,
            ),
            eos_token_id=tok.eos_token_id,
        )
        base_tokens, base_stats = autoregressive_generate(
            target,
            prompt_ids,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            eos_token_id=tok.eos_token_id,
            seed=42,
        )
        print(
            json.dumps(
                {
                    "exact_greedy_match": spec_tokens == base_tokens if args.temperature == 0.0 else None,
                    "speedup": base_stats.total_time_s / max(spec_stats.total_time_s, 1e-12),
                    "speculative": spec_stats.to_dict(),
                    "autoregressive": base_stats.to_dict(),
                },
                indent=2,
            )
        )
    elif args.command == "serve":
        target, draft = _load_or_create_models(
            args.target_ckpt, args.draft_ckpt, preset=args.preset
        )
        app = create_app(
            target_model=target,
            draft_model=draft,
            server_config=ServerConfig(host=args.host, port=args.port),
        )
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
