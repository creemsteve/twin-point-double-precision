from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from threading import Event

import uvicorn

from .backend import BACKEND, backend_info
from .benchmark_results import save_benchmark_result
from .config import PRECISIONS, ModelConfig, Precision, ServerConfig, SpeculativeConfig
from .model import FP64MoETransformer
from .server import create_app
from .speculative import SpeculativeDecoder, autoregressive_generate
from .tokenizer import TOKENIZERS, TokenizerName, TokiPonaTokenizer, create_tokenizer
from .toki_pona import TOKI_PONA_PROMPT, iter_tp4_codes


def _build_model_configs(
    preset: str = "tiny",
    precision: Precision | None = None,
    tokenizer: TokenizerName | None = None,
) -> tuple[ModelConfig, ModelConfig]:
    t_cfg = ModelConfig.small_target() if preset == "small" else ModelConfig.tiny_target()
    if tokenizer is not None and tokenizer != "byte":
        t_cfg = replace(t_cfg, vocab_size=create_tokenizer(tokenizer).vocab_size, tokenizer=tokenizer)
    t_cfg = replace(t_cfg, precision=precision or t_cfg.precision)

    d_cfg = (
        ModelConfig.small_draft(vocab_size=t_cfg.vocab_size)
        if preset == "small"
        else ModelConfig.tiny_draft(vocab_size=t_cfg.vocab_size)
    )
    d_cfg = replace(d_cfg, precision=precision or t_cfg.precision, tokenizer=t_cfg.tokenizer)
    return t_cfg, d_cfg


def _estimate_parameter_counts(cfg: ModelConfig) -> tuple[int, int]:
    """Compute total and active parameter counts analytically without allocating weights."""
    assert cfg.head_dim is not None
    h = cfg.hidden_dim
    embed = cfg.vocab_size * h
    lm_head = 0 if cfg.tie_word_embeddings else embed
    norms_per_block = 2 * h
    attn = 2 * h * (cfg.num_heads * cfg.head_dim + cfg.num_kv_heads * cfg.head_dim)
    if cfg.moe is None:
        ffn_total = 3 * h * cfg.dense_intermediate_dim
        ffn_active = ffn_total
    else:
        moe = cfg.moe
        shared_dim = moe.shared_expert_hidden_dim or moe.expert_hidden_dim
        per_expert = 3 * h * moe.expert_hidden_dim
        per_shared = 3 * h * shared_dim
        router = moe.num_experts * h
        ffn_total = router + moe.num_experts * per_expert + moe.num_shared_experts * per_shared
        active_experts = min(moe.num_experts, moe.num_experts_per_tok)
        ffn_active = router + active_experts * per_expert + moe.num_shared_experts * per_shared
    total = embed + h + lm_head + cfg.num_layers * (norms_per_block + attn + ffn_total)
    active = embed + h + lm_head + cfg.num_layers * (norms_per_block + attn + ffn_active)
    return total, active


def _load_or_create_models(
    target_ckpt: str | Path | None,
    draft_ckpt: str | Path | None,
    preset: str = "tiny",
    precision: Precision | None = None,
    tokenizer: TokenizerName | None = None,
) -> tuple[FP64MoETransformer, FP64MoETransformer]:
    default_t_cfg, default_d_cfg = _build_model_configs(
        preset=preset, precision=precision, tokenizer=tokenizer
    )
    if target_ckpt:
        target = FP64MoETransformer.load_checkpoint(target_ckpt, precision=precision)
        if tokenizer is not None and tokenizer != target.config.tokenizer:
            raise ValueError("The requested tokenizer differs from the target checkpoint")
    else:
        target = FP64MoETransformer(default_t_cfg)

    if draft_ckpt:
        draft = FP64MoETransformer.load_checkpoint(draft_ckpt, precision=precision)
    else:
        d_cfg = (
            ModelConfig.small_draft(vocab_size=target.config.vocab_size)
            if preset == "small"
            else ModelConfig.tiny_draft(vocab_size=target.config.vocab_size)
        )
        if target_ckpt is None:
            d_cfg = default_d_cfg
        else:
            d_cfg = replace(
                d_cfg,
                precision=precision or target.config.precision,
                tokenizer=target.config.tokenizer,
                max_seq_len=target.config.max_seq_len,
            )
        draft = FP64MoETransformer(d_cfg)
    return target, draft


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="fp64-moe",
        description="FP64 Mixture-of-Experts LM & Speculative Decoding Server CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show FP64 CPU and CUDA backend status")
    p_info.add_argument("--preset", choices=["tiny", "small"], default="tiny")

    p_init = sub.add_parser("init-checkpoint", help="Initialize and save target/draft checkpoints")
    p_init.add_argument("--out-dir", type=Path, required=True)
    p_init.add_argument("--preset", choices=["tiny", "small"], default="tiny")

    p_bench = sub.add_parser("benchmark", help="Run speculative vs autoregressive benchmark")
    p_bench.add_argument("--prompt", help="Text to continue. Defaults to a prompt for the selected tokenizer.")
    p_bench.add_argument("--max-tokens", type=int, default=32)
    p_bench.add_argument("--draft-steps", type=int, default=4)
    p_bench.add_argument("--temperature", type=float, default=0.0)
    p_bench.add_argument("--preset", choices=["tiny", "small"], default="tiny")
    p_bench.add_argument("--target-ckpt", default=None)
    p_bench.add_argument("--draft-ckpt", default=None)
    p_bench.add_argument("--results-dir", type=Path, default=Path("checkpoints"),
                         help="Folder for timestamped benchmark reports (default: checkpoints)")

    p_eval = sub.add_parser("benchmark-qa", help="Evaluate QuAC or TriviaQA question answering")
    p_eval.add_argument("dataset", choices=["quac", "triviaqa"])
    p_eval.add_argument("--data", type=Path, required=True, help="Local labeled dataset JSON")
    source = p_eval.add_mutually_exclusive_group(required=True)
    source.add_argument("--predictions", type=Path, help="Score a saved prediction file")
    source.add_argument("--target-ckpt", type=Path, help="Generate answers using a model checkpoint")
    p_eval.add_argument("--limit", type=int, help="Limit to the first N QuAC dialogues or TriviaQA examples")
    p_eval.add_argument("--max-answer-tokens", type=int, help="Generated token budget (default: 64)")
    p_eval.add_argument("--evidence-dir", type=Path, help="TriviaQA evidence directory for generation")
    p_eval.add_argument("--save-predictions", type=Path, help="Write generated answers as a JSON ID map")
    p_eval.add_argument("--results-dir", type=Path, default=Path("checkpoints"),
                        help="Folder for timestamped benchmark reports (default: checkpoints)")

    p_serve = sub.add_parser("serve", help="Start the FastAPI speculative decoding server")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--preset", choices=["tiny", "small"], default="tiny")
    p_serve.add_argument("--target-ckpt", default=None)
    p_serve.add_argument("--draft-ckpt", default=None)

    p_studio = sub.add_parser("train-gui", help="Open the cross-platform Python Training Studio")
    p_studio.add_argument("--output-dir", type=Path, help="Override the checkpoint folder for this window")
    p_studio.add_argument("--settings-dir", type=Path, help="Choose where Studio settings are stored")

    p_pack = sub.add_parser("pack-tp4", help="Pack Toki Pona text files into a .tp4 corpus")
    p_pack.add_argument("inputs", nargs="+", type=Path)
    p_pack.add_argument("--output", "-o", type=Path, required=True)
    p_pack.add_argument("--append", action="store_true", help="Append to an existing TP4 corpus")

    p_unpack = sub.add_parser("unpack-tp4", help="Decode a .tp4 corpus to standard output")
    p_unpack.add_argument("input", type=Path)

    for command in (p_info, p_bench, p_eval, p_serve):
        command.add_argument(
            "--cuda-devices",
            default=None,
            help="Comma-separated CUDA device indices or 'all' for multi-GPU cuBLAS acceleration.",
        )

    for command in (p_info, p_init, p_bench, p_serve):
        command.add_argument("--tokenizer", choices=TOKENIZERS,
                             help="Text encoding for new models. Defaults to byte or the checkpoint tokenizer.")
        command.add_argument(
            "--precision", choices=PRECISIONS,
            type=lambda value: {"4": "int4", "2": "int2", "1": "int1"}.get(value, value),
            help="Model precision. Accepts 4, 2, and 1 as aliases for int4, int2, and int1. Defaults to checkpoint precision or FP64.",
        )

    args = parser.parse_args()
    if getattr(args, "cuda_devices", None) is not None:
        os.environ["FP64_MOE_CUDA_DEVICES"] = args.cuda_devices
        BACKEND.reload()

    if args.command == "info":
        t_cfg, d_cfg = _build_model_configs(
            preset=args.preset, precision=args.precision, tokenizer=args.tokenizer
        )
        target_params, target_active_params = _estimate_parameter_counts(t_cfg)
        draft_params, _ = _estimate_parameter_counts(d_cfg)
        print(
            json.dumps(
                {
                    "backend": backend_info(),
                    "precision": t_cfg.precision,
                    "tokenizer": t_cfg.tokenizer,
                    "parameter_dtype": t_cfg.parameter_storage,
                    "compute_dtype": t_cfg.compute_dtype.name,
                    "target_params": target_params,
                    "target_active_params": target_active_params,
                    "draft_params": draft_params,
                },
                indent=2,
            )
        )
    elif args.command == "init-checkpoint":
        try:
            target, draft = _load_or_create_models(
                None, None, preset=args.preset, precision=args.precision, tokenizer=args.tokenizer
            )
            target_dir = target.save_checkpoint(args.out_dir / "target")
            draft_dir = draft.save_checkpoint(args.out_dir / "draft")
        except (OSError, ValueError, KeyError) as exc:
            p_init.error(str(exc))
        print(f"Saved {target.config.precision.upper()} checkpoints to {target_dir} and {draft_dir}")
    elif args.command == "benchmark":
        if args.max_tokens < 1:
            p_bench.error("--max-tokens must be >= 1")
        if args.draft_steps < 1:
            p_bench.error("--draft-steps must be >= 1")
        if not math.isfinite(args.temperature) or args.temperature < 0.0:
            p_bench.error("--temperature must be >= 0.0")
        try:
            target, draft = _load_or_create_models(
                args.target_ckpt, args.draft_ckpt, preset=args.preset, precision=args.precision, tokenizer=args.tokenizer
            )
            tok = create_tokenizer(target.config.tokenizer, target.config.vocab_size)
            default = (TOKI_PONA_PROMPT if tok.name == "toki-pona"
                       else "FP64 precision enables exact MoE routing:")
            prompt_ids = tok.encode(default if args.prompt is None else args.prompt)
            decoder = SpeculativeDecoder(target, draft)
            spec_tokens, spec_stats = decoder.generate(
                prompt_ids,
                max_new_tokens=args.max_tokens,
                config=SpeculativeConfig(
                    draft_steps=args.draft_steps,
                    max_draft_steps=max(8, args.draft_steps),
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
            report = {
                "target_precision": target.config.precision,
                "tokenizer": target.config.tokenizer,
                "draft_precision": draft.config.precision,
                "exact_greedy_match": spec_tokens == base_tokens if args.temperature == 0.0 else None,
                "speedup": (
                    base_stats.total_time_s / spec_stats.total_time_s
                    if spec_stats.total_time_s > 0.0
                    else 0.0
                ),
                "speculative": spec_stats.to_dict(),
                "autoregressive": base_stats.to_dict(),
            }
            result_path = save_benchmark_result(args.results_dir, "speculative", report)
        except (OSError, ValueError, KeyError) as exc:
            p_bench.error(str(exc))
        # Keep stdout parseable as a single JSON document for CLI consumers.
        print(json.dumps(report, indent=2))
        print(f"Saved benchmark results to {result_path}", file=sys.stderr)
    elif args.command == "benchmark-qa":
        from .qa_benchmark import evaluate_benchmark

        if args.predictions and any(
            option is not None for option in (args.max_answer_tokens, args.evidence_dir, args.save_predictions)
        ):
            p_eval.error("generation options require --target-ckpt")
        if args.evidence_dir and args.dataset != "triviaqa":
            p_eval.error("--evidence-dir applies to TriviaQA")

        try:
            if args.save_predictions:
                inputs = [args.data, args.target_ckpt / "config.json", args.target_ckpt / "weights_fp64.npz"]
                output = args.save_predictions.resolve()
                if any(output == path.resolve() for path in inputs):
                    raise ValueError("--save-predictions must differ from the dataset and checkpoint files")
                if output.is_dir():
                    raise ValueError(f"--save-predictions must not be a directory: {args.save_predictions}")
                if not output.parent.is_dir():
                    raise ValueError(
                        f"--save-predictions parent directory does not exist: {output.parent}"
                    )
            report, answers = evaluate_benchmark(
                args.dataset, args.data, prediction_file=args.predictions, checkpoint=args.target_ckpt,
                limit=args.limit, evidence_dir=args.evidence_dir,
                max_answer_tokens=64 if args.max_answer_tokens is None else args.max_answer_tokens,
            )
            if args.save_predictions:
                payload = json.dumps(answers, ensure_ascii=False, indent=2) + "\n"
                fd, tmp_name = tempfile.mkstemp(
                    dir=output.parent,
                    prefix=f".{output.name}.",
                    suffix=".tmp",
                )
                tmp_path = Path(tmp_name)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as handle:
                        handle.write(payload)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(tmp_path, output)
                except BaseException:
                    tmp_path.unlink(missing_ok=True)
                    raise
            result_path = save_benchmark_result(args.results_dir, args.dataset, report)
            answers_path = (
                save_benchmark_result(args.results_dir, f"{args.dataset}-answers", answers)
                if answers is not None else None
            )
        except (OSError, ValueError, KeyError) as exc:
            p_eval.error(str(exc))
        # Keep stdout parseable as a single JSON document for CLI consumers.
        print(json.dumps(report, indent=2))
        print(f"Saved benchmark results to {result_path}", file=sys.stderr)
        if answers_path is not None:
            print(f"Saved generated answers to {answers_path}", file=sys.stderr)
    elif args.command == "serve":
        try:
            target, draft = _load_or_create_models(
                args.target_ckpt, args.draft_ckpt, preset=args.preset, precision=args.precision, tokenizer=args.tokenizer
            )
            app = create_app(
                target_model=target,
                draft_model=draft,
                server_config=ServerConfig(host=args.host, port=args.port),
            )
        except (OSError, ValueError, KeyError) as exc:
            p_serve.error(str(exc))
        uvicorn.run(app, host=args.host, port=args.port)
    elif args.command == "pack-tp4":
        from .studio import export_corpus

        try:
            export_corpus(tuple(args.inputs), args.output, Event(),
                          pdf_cache=args.output.parent / ".pdf-text-cache", progress=lambda _: None,
                          tokenizer_name="toki-pona", append=args.append)
        except (OSError, ValueError) as exc:
            p_pack.error(str(exc))
    elif args.command == "unpack-tp4":
        from .studio import _check_append_complete

        try:
            path = args.input.resolve()
            # A complete-looking last frame may still belong to an interrupted append.
            _check_append_complete(path)
            with path.open("rb") as source:
                decode = TokiPonaTokenizer().decoder()
                for codes in iter_tp4_codes(source.read, os.fstat(source.fileno()).st_size, 1024 * 1024):
                    sys.stdout.write(decode(codes))
        except BrokenPipeError:
            # Exit cleanly without argparse error when downstream closes stdout early (e.g. `head`).
            try:
                sys.stdout.close()
            except OSError:
                pass
        except (OSError, ValueError) as exc:
            p_unpack.error(str(exc))
    elif args.command == "train-gui":
        from .studio_ui import main as studio_main

        studio_args = []
        if args.output_dir:
            studio_args.extend(("--output-dir", str(args.output_dir)))
        if args.settings_dir:
            studio_args.extend(("--settings-dir", str(args.settings_dir)))
        studio_main(studio_args)


if __name__ == "__main__":
    main()
