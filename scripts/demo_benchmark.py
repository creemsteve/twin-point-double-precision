from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from fp64_moe import (
    ByteTokenizer,
    FP64AdamW,
    FP64MoETransformer,
    ModelConfig,
    SpeculativeConfig,
    SpeculativeDecoder,
    autoregressive_generate,
    backend_info,
    train_step,
)
from fp64_moe.benchmark_results import save_benchmark_result


def main() -> None:
    print("=== Twin Point Double Precision (FP64 MoE & Speculative Decoding) Demo ===")
    print("Backend:", backend_info())

    target_cfg = ModelConfig.tiny_target(vocab_size=300, seed=42)
    draft_cfg = ModelConfig.tiny_draft(vocab_size=300, seed=42)
    target = FP64MoETransformer(target_cfg)
    draft = FP64MoETransformer(draft_cfg)
    tok = ByteTokenizer(vocab_size=300)

    print(
        f"Target model: {target.parameter_count():,} total params "
        f"({target.active_parameter_count():,} active/token), "
        f"experts={target_cfg.moe.num_experts if target_cfg.moe else 0}"
    )
    print(f"Draft model:  {draft.parameter_count():,} total params")

    # Quick FP64 training demo on a repeating pattern
    text = "FP64 compute gives exact Mixture-of-Experts routing and lossless speculative decoding. "
    ids = tok.encode(text * 2, add_bos=True, add_eos=True)
    x = np.asarray([ids[:-1]], dtype=np.int64)
    y = np.asarray([ids[1:]], dtype=np.int64)

    opt_t = FP64AdamW(target.named_parameters(), lr=3e-3, weight_decay=0.0)
    opt_d = FP64AdamW(draft.named_parameters(), lr=5e-3, weight_decay=0.0)
    print("\nTraining target MoE + draft model for 12 FP64 AdamW steps...")
    t0 = time.perf_counter()
    for step in range(1, 13):
        rt = train_step(target, opt_t, x, y)
        rd = train_step(draft, opt_d, x, y)
        if step in (1, 6, 12):
            print(
                f"  step {step:2d} | target ce={rt.ce_loss:.4f} aux={rt.aux_loss:.4f} | "
                f"draft ce={rd.ce_loss:.4f}"
            )
    print(f"Training completed in {time.perf_counter() - t0:.2f}s")

    # Speculative vs Autoregressive comparison
    prompt = "FP64 compute gives exact"
    prompt_ids = tok.encode(prompt, add_bos=True, add_eos=False)
    decoder = SpeculativeDecoder(target, draft)
    spec_tokens, spec_stats = decoder.generate(
        prompt_ids,
        max_new_tokens=36,
        config=SpeculativeConfig(draft_steps=4, adaptive_draft_steps=True, temperature=0.0),
        eos_token_id=tok.eos_token_id,
    )
    base_tokens, base_stats = autoregressive_generate(
        target,
        prompt_ids,
        max_new_tokens=36,
        temperature=0.0,
        eos_token_id=tok.eos_token_id,
    )
    assert spec_tokens == base_tokens, "Greedy speculative output must match autoregressive exactly!"

    speedup = base_stats.total_time_s / max(spec_stats.total_time_s, 1e-12)
    print("\n=== Speculative vs Autoregressive ===")
    print(f"Prompt:              {prompt!r}")
    print(f"Generated:           {tok.decode(spec_tokens)!r}")
    print(f"Exact greedy match:  {spec_tokens == base_tokens}")
    print(f"Acceptance rate:     {spec_stats.acceptance_rate:.1%}")
    print(f"Mean tokens/round:   {spec_stats.mean_tokens_per_round:.2f}")
    print(f"Autoregressive time: {base_stats.total_time_s*1000:.2f} ms")
    print(f"Speculative time:    {spec_stats.total_time_s*1000:.2f} ms ({speedup:.2f}x)")
    print(f"Max prob sum drift:  {spec_stats.max_prob_sum_drift:.3e} (FP64)")
    print(f"Target expert counts:{spec_stats.expert_counts}")
    report = {
        "prompt": prompt,
        "generated": tok.decode(spec_tokens),
        "exact_greedy_match": spec_tokens == base_tokens,
        "speedup": speedup,
        "speculative": spec_stats.to_dict(),
        "autoregressive": base_stats.to_dict(),
    }
    result_path = save_benchmark_result(Path("checkpoints"), "demo", report)
    print(f"Benchmark results saved to {result_path}")


if __name__ == "__main__":
    main()
