from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from fp64_moe import (
    BACKEND,
    ByteTokenizer,
    FP64MoETransformer,
    ITA2Tokenizer,
    ModelConfig,
    ServerConfig,
    SpeculativeStats,
    TokiPonaTokenizer,
    create_app,
)
from fp64_moe import cli
from fp64_moe.server import ServerMetrics


def _create_test_client() -> TestClient:
    target = FP64MoETransformer(ModelConfig.tiny_target(vocab_size=300, seed=42))
    draft = FP64MoETransformer(ModelConfig.tiny_draft(vocab_size=300, seed=42))
    tok = ByteTokenizer(vocab_size=300)
    app = create_app(
        target_model=target,
        draft_model=draft,
        tokenizer=tok,
        server_config=ServerConfig(model_id="fp64-moe-test"),
    )
    return TestClient(app)


def test_health_and_models_endpoints() -> None:
    client = _create_test_client()
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["compute_dtype"] == "float64"
    # Health should report the active backend, including an explicit NumPy fallback.
    assert data["backend"]["native_loaded"] is BACKEND.status().native_loaded
    assert data["target_model"]["active_params_per_token"] < data["target_model"]["total_params"]

    rm = client.get("/v1/models")
    assert rm.status_code == 200
    assert rm.json()["data"][0]["id"] == "fp64-moe-test"


def test_completions_speculative_matches_autoregressive() -> None:
    client = _create_test_client()
    r_spec = client.post(
        "/v1/completions",
        json={
            "prompt": "Hello FP64 MoE",
            "max_tokens": 12,
            "temperature": 0.0,
            "use_speculative": True,
            "draft_steps": 4,
        },
    )
    assert r_spec.status_code == 200
    d_spec = r_spec.json()

    r_base = client.post(
        "/v1/completions",
        json={
            "prompt": "Hello FP64 MoE",
            "max_tokens": 12,
            "temperature": 0.0,
            "use_speculative": False,
        },
    )
    assert r_base.status_code == 200
    d_base = r_base.json()

    assert d_spec["choices"][0]["token_ids"] == d_base["choices"][0]["token_ids"]
    assert d_spec["fp64_precision"]["max_prob_sum_drift"] < 1e-14


def test_sse_streaming_completions_and_chat() -> None:
    client = _create_test_client()
    with client.stream(
        "POST",
        "/v1/completions",
        json={
            "prompt": "Stream test",
            "max_tokens": 10,
            "temperature": 0.0,
            "stream": True,
            "use_speculative": True,
        },
    ) as resp:
        assert resp.status_code == 200
        lines = [ln for ln in resp.iter_lines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    payloads = [json.loads(ln[6:]) for ln in lines[:-1]]
    assert len(payloads) >= 1
    assert "speculative_stats" in payloads[-1]

    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 8,
            "temperature": 0.0,
            "use_speculative": True,
        },
    )
    assert r_chat.status_code == 200
    assert r_chat.json()["choices"][0]["message"]["role"] == "assistant"


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("expected_reason", ["length", "stop"])
def test_streaming_matches_target_context_and_eos(chat: bool, expected_reason: str) -> None:
    tok = ByteTokenizer(vocab_size=260)
    prompt = "<|user|>\nHi\n<|assistant|>\n" if chat else "Hi"
    prompt_tokens = len(tok.encode(prompt, add_bos=True, add_eos=False))
    config = ModelConfig.tiny_draft(vocab_size=260)
    target = FP64MoETransformer(replace(config, max_seq_len=prompt_tokens + 2))
    draft = FP64MoETransformer(replace(config, max_seq_len=prompt_tokens - 1))
    output_id = tok.eos_token_id if expected_reason == "stop" else tok.encode("X", add_bos=False)[0]
    # A zeroed residual stack and tied embeddings give a fixed greedy output.
    for param in target.named_parameters().values():
        param.fill(0)
    target.norm_f_w.fill(1)
    target.embed_tokens[:, 0] = 1
    target.embed_tokens[output_id, 0] = 2
    client = TestClient(create_app(target_model=target, draft_model=draft, tokenizer=tok))

    endpoint = "/v1/chat/completions" if chat else "/v1/completions"
    request = {"messages": [{"role": "user", "content": "Hi"}]} if chat else {"prompt": prompt}
    request.update({"max_tokens": 4, "temperature": 0.0})
    baseline = client.post(endpoint, json={**request, "use_speculative": False})
    assert baseline.status_code == 200
    reference = baseline.json()
    assert reference["choices"][0]["finish_reason"] == expected_reason

    with client.stream("POST", endpoint, json={**request, "stream": True, "use_speculative": True}) as response:
        assert response.status_code == 200
        lines = [line[6:] for line in response.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(line) for line in lines[:-1]]
    assert chunks[-1]["choices"][0]["finish_reason"] == expected_reason
    assert all(chunk["choices"][0]["finish_reason"] is None for chunk in chunks[:-1])
    stats = chunks[-1]["speculative_stats"]
    assert stats["total_draft_proposed"] == 0
    assert stats["generated_tokens"] == reference["usage"]["completion_tokens"]
    assert stats["generated_tokens"] == (1 if expected_reason == "stop" else 2)
    if chat:
        content = "".join(chunk["choices"][0]["delta"]["content"] for chunk in chunks)
        assert content == reference["choices"][0]["message"]["content"]
    else:
        token_ids = [token for chunk in chunks for token in chunk["choices"][0]["token_ids"]]
        assert token_ids == reference["choices"][0]["token_ids"]


def test_benchmark_and_metrics_endpoints() -> None:
    client = _create_test_client()
    rb = client.post(
        "/v1/speculative/benchmark",
        json={"prompt": "Benchmark FP64", "max_tokens": 12, "draft_steps": 3},
    )
    assert rb.status_code == 200
    bench = rb.json()
    assert bench["exact_greedy_match"] is True
    assert bench["speedup_ratio"] > 0.0

    # Trigger one completion so metrics are populated
    client.post("/v1/completions", json={"prompt": "Metrics check", "max_tokens": 6})
    rm = client.get("/v1/metrics")
    assert rm.status_code == 200
    m = rm.json()["server_metrics"]
    assert m["total_requests"] >= 1
    assert len(m["expert_routing_histogram"]) == 8


def test_byte_tokenizer_streaming_multibyte_utf8_and_special_tokens() -> None:
    tok = ByteTokenizer(vocab_size=260)
    text = "Hello € 😀!"
    ids = tok.encode(text, add_bos=False)

    # Stream 1 token at a time; multi-byte chars must assemble cleanly with no U+FFFD.
    dec = tok.decoder()
    pieces = [dec([tid]) for tid in ids]
    assert "".join(pieces) == text
    assert "\ufffd" not in "".join(pieces)

    # Flush incomplete UTF-8 before special tokens when skip_special_tokens=False.
    dec_special = tok.decoder(skip_special_tokens=False)
    assert dec_special([4 + 0xE2]) == ""
    assert dec_special([tok.bos_token_id, 4 + 0x61]) == "\ufffd<bos>a"

    # Negative and extended token IDs emit <tid> placeholders in both decode() and decoder().
    assert tok.decode([-1, 4 + 0x41, 260, -7]) == "<-1>A<260><-7>"
    assert tok.decode([-1], skip_special_tokens=False) == "<-1>"
    assert tok.decoder()([-3, 4 + 0x42]) == "<-3>B"


def test_sse_streaming_non_speculative_completions_and_chat() -> None:
    client = _create_test_client()

    # Completions: stream=True, use_speculative=False
    base_cmpl = client.post(
        "/v1/completions",
        json={"prompt": "Stream AR", "max_tokens": 6, "temperature": 0.0, "use_speculative": False},
    ).json()
    with client.stream(
        "POST",
        "/v1/completions",
        json={
            "prompt": "Stream AR",
            "max_tokens": 6,
            "temperature": 0.0,
            "stream": True,
            "use_speculative": False,
        },
    ) as resp:
        assert resp.status_code == 200
        lines = [ln for ln in resp.iter_lines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    payloads = [json.loads(ln[6:]) for ln in lines[:-1]]
    assert len(payloads) == len(base_cmpl["choices"][0]["token_ids"])
    assert [t for p in payloads for t in p["choices"][0]["token_ids"]] == base_cmpl["choices"][0]["token_ids"]
    assert payloads[-1]["speculative_stats"]["total_draft_proposed"] == 0

    # Chat completions: stream=True, use_speculative=False
    base_chat = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 5,
            "temperature": 0.0,
            "use_speculative": False,
        },
    ).json()
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 5,
            "temperature": 0.0,
            "stream": True,
            "use_speculative": False,
        },
    ) as resp:
        assert resp.status_code == 200
        chat_lines = [ln for ln in resp.iter_lines() if ln.startswith("data: ")]
    assert chat_lines[-1] == "data: [DONE]"
    chat_payloads = [json.loads(ln[6:]) for ln in chat_lines[:-1]]
    assert chat_payloads[0]["choices"][0]["delta"]["role"] == "assistant"
    assert "".join(p["choices"][0]["delta"]["content"] for p in chat_payloads) == (
        base_chat["choices"][0]["message"]["content"]
    )
    assert chat_payloads[-1]["speculative_stats"]["total_draft_proposed"] == 0

    metrics = client.get("/v1/metrics").json()["server_metrics"]
    assert metrics["autoregressive_requests"] == 4


def test_server_metrics_thread_safety() -> None:
    metrics = ServerMetrics()
    workers = 8
    iters = 100

    def worker(idx: int) -> None:
        stats = SpeculativeStats(
            prompt_tokens=3,
            generated_tokens=5,
            total_draft_proposed=4,
            total_draft_accepted=2,
            max_prob_sum_drift=1e-16 * (idx + 1),
            expert_counts=[1, 2, 3, 4],
        )
        for j in range(iters):
            metrics.record(stats, used_speculative=(j % 2 == 0))
            snap = metrics.to_dict()
            assert len(snap["expert_routing_histogram"]) == 4

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(worker, range(workers)))

    final = metrics.to_dict()
    total = workers * iters
    assert final["total_requests"] == total
    assert final["speculative_requests"] == total // 2
    assert final["autoregressive_requests"] == total // 2
    assert final["total_prompt_tokens"] == total * 3
    assert final["total_generated_tokens"] == total * 5
    assert final["total_draft_proposed"] == total * 4
    assert final["total_draft_accepted"] == total * 2
    assert final["expert_routing_histogram"] == [total, 2 * total, 3 * total, 4 * total]


def test_create_app_defaults_validation_and_draft_propagation() -> None:
    target = FP64MoETransformer(
        replace(ModelConfig.tiny_target(vocab_size=300, seed=42), precision="fp32", max_seq_len=128)
    )
    app = create_app(
        target_model=target,
        server_config=ServerConfig(model_id="custom", default_max_tokens=5, default_draft_steps=2),
    )
    assert app.state.draft_model.config.precision == "fp32"
    assert app.state.draft_model.config.max_seq_len == 128

    client = TestClient(app)
    assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 422

    resp = client.post("/v1/completions", json={"prompt": "Defaults"})
    assert resp.status_code == 200
    assert resp.json()["usage"]["completion_tokens"] <= 5


def test_cli_benchmark_clean_json_stdout_and_info_analytical_params(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fp64-moe",
            "benchmark",
            "--max-tokens",
            "4",
            "--draft-steps",
            "2",
            "--results-dir",
            str(tmp_path),
        ],
    )
    cli.main()
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["exact_greedy_match"] is True
    assert "Saved benchmark results to " in captured.err

    # Negative/zero CLI inputs fail cleanly via parser.error (exit code 2).
    for bad_args in (
        ["fp64-moe", "benchmark", "--max-tokens", "0"],
        ["fp64-moe", "benchmark", "--draft-steps", "0"],
        ["fp64-moe", "benchmark", "--temperature", "-0.5"],
    ):
        monkeypatch.setattr(sys, "argv", bad_args)
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2
        capsys.readouterr()

    # cli info computes parameter counts analytically without allocating FP64MoETransformer.
    def fail_alloc(*args, **kwargs):
        raise AssertionError("cli info should not instantiate FP64MoETransformer")

    monkeypatch.setattr(cli, "FP64MoETransformer", fail_alloc)
    monkeypatch.setattr(sys, "argv", ["fp64-moe", "info", "--preset", "tiny"])
    cli.main()
    info_payload = json.loads(capsys.readouterr().out)
    assert info_payload["target_params"] > info_payload["target_active_params"]
    assert info_payload["draft_params"] > 0


def test_trailing_utf8_flush_in_tokenizers_and_server() -> None:
    byte_tok = ByteTokenizer(vocab_size=260)
    dec = byte_tok.decoder()
    assert dec([4 + ord("A"), 4 + 0xE2], final=False) == "A"
    assert dec([], final=True) == "\ufffd"
    assert byte_tok.decoder()([4 + 0xE2], final=True) == byte_tok.decode([4 + 0xE2])

    # Other tokenizers accept final=True/False as a uniform interface.
    assert ITA2Tokenizer().decoder()([7], final=True) == "A"
    assert TokiPonaTokenizer().decoder()([0], final=True) == "a"

    # Server flushes trailing incomplete UTF-8 sequences in both non-streaming and SSE modes.
    cfg = replace(
        ModelConfig.tiny_draft(vocab_size=260),
        max_seq_len=32,
        tie_word_embeddings=False,
    )
    target = FP64MoETransformer(cfg)
    draft = FP64MoETransformer(cfg)
    for param in target.named_parameters().values():
        param.fill(0)
    target.norm_f_w.fill(1)
    # Orthogonal basis embeddings: 'H' (dim 0) -> 'A', 'A' (dim 1) -> incomplete UTF-8 0xE2.
    target.embed_tokens[4 + ord("H"), 0] = 1.0
    target.embed_tokens[4 + ord("A"), 1] = 1.0
    target.lm_head_w[4 + ord("A"), 0] = 10.0
    target.lm_head_w[4 + 0xE2, 1] = 10.0

    client = TestClient(create_app(target_model=target, draft_model=draft, tokenizer=byte_tok))
    non_stream = client.post(
        "/v1/completions",
        json={"prompt": "H", "max_tokens": 2, "temperature": 0.0, "use_speculative": False},
    )
    assert non_stream.status_code == 200
    assert non_stream.json()["choices"][0]["text"] == "A\ufffd"

    with client.stream(
        "POST",
        "/v1/completions",
        json={"prompt": "H", "max_tokens": 2, "temperature": 0.0, "stream": True, "use_speculative": False},
    ) as resp:
        assert resp.status_code == 200
        lines = [ln[6:] for ln in resp.iter_lines() if ln.startswith("data: ")]
    payloads = [json.loads(ln) for ln in lines[:-1]]
    assert "".join(p["choices"][0]["text"] for p in payloads) == "A\ufffd"


def test_sse_disconnect_records_metrics_and_releases_semaphore() -> None:
    client = _create_test_client()
    for endpoint, body in (
        ("/v1/completions", {"prompt": "Disconnect", "max_tokens": 8, "stream": True, "use_speculative": False}),
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "Disconnect"}], "max_tokens": 8, "stream": True, "use_speculative": False},
        ),
    ):
        with client.stream("POST", endpoint, json=body) as resp:
            assert resp.status_code == 200
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    break

    m = client.get("/v1/metrics").json()["server_metrics"]
    assert m["total_requests"] == 2
    assert m["autoregressive_requests"] == 2
    # Semaphore was released on disconnect, so subsequent requests succeed.
    assert client.post("/v1/completions", json={"prompt": "After", "max_tokens": 2}).status_code == 200


def test_oversized_prompt_rejected_before_tokenizing(monkeypatch: pytest.MonkeyPatch) -> None:
    target = FP64MoETransformer(replace(ModelConfig.tiny_draft(vocab_size=260), max_seq_len=16))
    tok = ByteTokenizer(vocab_size=260)
    app = create_app(target_model=target, draft_model=target, tokenizer=tok)
    client = TestClient(app)

    encode_calls = 0
    orig_encode = tok.encode

    def spy_encode(*args, **kwargs):
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(tok, "encode", spy_encode)
    oversized = "a" * (16 * 8 + 1)

    for endpoint, body in (
        ("/v1/completions", {"prompt": oversized, "max_tokens": 2}),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": oversized}], "max_tokens": 2}),
        ("/v1/speculative/benchmark", {"prompt": oversized, "max_tokens": 2}),
    ):
        resp = client.post(endpoint, json=body)
        assert resp.status_code == 400
    assert encode_calls == 0

    # Legitimate ITA2 prompt near max_seq_len tokens (with combining marks) is not falsely rejected.
    ita_target = FP64MoETransformer(
        replace(ModelConfig.tiny_draft(vocab_size=36), tokenizer="ita2", max_seq_len=16)
    )
    ita_client = TestClient(create_app(target_model=ita_target, draft_model=ita_target))
    ok = ita_client.post("/v1/completions", json={"prompt": "e\u0301" * 10, "max_tokens": 2})
    assert ok.status_code == 200


def test_chat_role_validation_consistent_across_tokenizers() -> None:
    for tok_name, vocab in (("byte", 260), ("toki-pona", 16), ("ita2", 36)):
        cfg = replace(ModelConfig.tiny_draft(vocab_size=vocab), tokenizer=tok_name, max_seq_len=64)
        model = FP64MoETransformer(cfg)
        client = TestClient(create_app(target_model=model, draft_model=model))

        bad = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "moderator", "content": "toki"}], "max_tokens": 2},
        )
        assert bad.status_code == 400
        assert "Unsupported chat role" in bad.json()["detail"]

        for role in ("system", "developer", "user", "assistant", "tool"):
            good = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": role, "content": "toki"}], "max_tokens": 2},
            )
            assert good.status_code == 200


def test_completions_reports_actual_precision_and_fp64_sampling() -> None:
    target = FP64MoETransformer(ModelConfig.tiny_draft(vocab_size=260, precision="fp32"))
    client = TestClient(create_app(target_model=target))
    resp = client.post(
        "/v1/completions",
        json={"prompt": "Precision", "max_tokens": 4, "temperature": 0.8, "seed": 5},
    )
    assert resp.status_code == 200
    prec = resp.json()["fp64_precision"]
    assert prec["precision"] == "fp32"
    assert prec["dtype"] == "float32"
    assert prec["compute_dtype"] == "float32"
    assert prec["sampling_dtype"] == "float64"
    assert prec["max_prob_sum_drift"] < 1e-14


def test_cli_load_or_create_models_propagates_max_seq_len(tmp_path) -> None:
    target_cfg = replace(
        ModelConfig.tiny_target(vocab_size=260, precision="fp32"),
        max_seq_len=96,
    )
    ckpt_dir = FP64MoETransformer(target_cfg).save_checkpoint(tmp_path / "target")
    target, draft = cli._load_or_create_models(ckpt_dir, None, preset="tiny")
    assert target.config.max_seq_len == 96
    assert draft.config.max_seq_len == 96
    assert draft.config.precision == "fp32"
    assert draft.config.tokenizer == target.config.tokenizer


def test_inference_semaphore_guards_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SimpleNamespace(
        host="127.0.0.1",
        port=8000,
        model_id="sem-test",
        default_max_tokens=4,
        default_draft_steps=2,
        max_concurrent_requests=1,
    )
    target = FP64MoETransformer(ModelConfig.tiny_draft(vocab_size=260))
    app = create_app(target_model=target, draft_model=target, server_config=cfg)  # type: ignore[arg-type]
    sem = app.state.inference_semaphore

    orig_forward = target.forward
    saw_locked = False

    def spy_forward(*args, **kwargs):
        nonlocal saw_locked
        # Semaphore must be held while target.forward executes.
        acquired = sem.acquire(blocking=False)
        if acquired:
            sem.release()
        else:
            saw_locked = True
        return orig_forward(*args, **kwargs)

    monkeypatch.setattr(target, "forward", spy_forward)
    client = TestClient(app)

    for fn in (
        lambda: client.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 2}),
        lambda: client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 2}),
        lambda: client.post("/v1/speculative/benchmark", json={"prompt": "Hi", "max_tokens": 2}),
    ):
        saw_locked = False
        assert fn().status_code == 200
        assert saw_locked is True
        # Semaphore must be released after request completes.
        assert sem.acquire(blocking=False) is True
        sem.release()

    # Also verify streaming holds the semaphore during generation and releases on completion.
    saw_locked = False
    with client.stream("POST", "/v1/completions", json={"prompt": "Hi", "max_tokens": 2, "stream": True}) as resp:
        assert resp.status_code == 200
        list(resp.iter_lines())
    assert saw_locked is True
    assert sem.acquire(blocking=False) is True
    sem.release()


def test_negative_seed_returns_422_and_chat_defaults_and_precision() -> None:
    client = _create_test_client()
    for endpoint, body in (
        ("/v1/completions", {"prompt": "Hi", "seed": -1}),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "seed": -1}),
        ("/v1/speculative/benchmark", {"prompt": "Hi", "seed": -1}),
    ):
        resp = client.post(endpoint, json=body)
        assert resp.status_code == 422

    # Omitting model defaults to cfg.model_id ("fp64-moe-test"), and chat includes fp64_precision.
    cmpl = client.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 2})
    assert cmpl.status_code == 200
    assert cmpl.json()["model"] == "fp64-moe-test"

    chat = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 2, "temperature": 0.5, "seed": 7},
    )
    assert chat.status_code == 200
    chat_body = chat.json()
    assert chat_body["model"] == "fp64-moe-test"
    assert chat_body["fp64_precision"]["precision"] == "fp64"
    assert chat_body["fp64_precision"]["compute_dtype"] == "float64"
    assert chat_body["fp64_precision"]["sampling_dtype"] == "float64"
    assert chat_body["fp64_precision"]["max_prob_sum_drift"] < 1e-14


def test_semaphore_timeout_returns_503_with_retry_after_and_status_stays_responsive() -> None:
    cfg = SimpleNamespace(
        host="127.0.0.1",
        port=8000,
        model_id="busy-test",
        default_max_tokens=4,
        default_draft_steps=2,
        max_concurrent_requests=1,
        inference_timeout_s=0.01,
    )
    target = FP64MoETransformer(ModelConfig.tiny_draft(vocab_size=260))
    app = create_app(target_model=target, draft_model=target, server_config=cfg)  # type: ignore[arg-type]
    client = TestClient(app)

    # Hold the single inference slot.
    assert app.state.inference_semaphore.acquire(blocking=False) is True
    try:
        # Status endpoints remain responsive (async def) while inference slot is occupied.
        assert client.get("/health").status_code == 200
        assert client.get("/v1/models").status_code == 200
        assert client.get("/v1/metrics").status_code == 200

        for endpoint, body in (
            ("/v1/completions", {"prompt": "Hi", "max_tokens": 2}),
            ("/v1/completions", {"prompt": "Hi", "max_tokens": 2, "stream": True}),
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 2}),
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 2, "stream": True}),
            ("/v1/speculative/benchmark", {"prompt": "Hi", "max_tokens": 2}),
        ):
            busy = client.post(endpoint, json=body)
            assert busy.status_code == 503
            assert "Retry-After" in busy.headers
    finally:
        app.state.inference_semaphore.release()

    # Once released, requests succeed again.
    assert client.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 2}).status_code == 200


def test_byte_tokenizer_flushes_split_utf8_across_skipped_special_tokens() -> None:
    tok = ByteTokenizer(vocab_size=260)
    # 0xE2 0x82 0xAC is '€'; splitting across <eos> must NOT glue them into '€'.
    split_ids = [4 + 0xE2, tok.eos_token_id, 4 + 0x82, 4 + 0xAC]
    assert tok.decode(split_ids, skip_special_tokens=True) == "\ufffd\ufffd\ufffd"
    assert tok.decoder(skip_special_tokens=True)(split_ids, final=True) == "\ufffd\ufffd\ufffd"
    # Same when split across <pad>.
    pad_split = [4 + 0xE2, tok.pad_token_id, 4 + 0x82, 4 + 0xAC]
    assert tok.decode(pad_split, skip_special_tokens=True) == "\ufffd\ufffd\ufffd"
    # TokiPonaTokenizer.decoder accepts skip_special_tokens keyword for API consistency.
    assert TokiPonaTokenizer().decoder(skip_special_tokens=False)([0], final=True) == "a"


def test_cli_serve_catches_create_app_error_and_benchmark_qa_validates_save_path(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Mismatched target/draft checkpoints fail cleanly via p_serve.error (exit code 2).
    t_dir = FP64MoETransformer(ModelConfig.tiny_draft(vocab_size=260)).save_checkpoint(tmp_path / "t")
    d_dir = FP64MoETransformer(ModelConfig.tiny_draft(vocab_size=270)).save_checkpoint(tmp_path / "d")
    monkeypatch.setattr(
        sys, "argv", ["fp64-moe", "serve", "--target-ckpt", str(t_dir), "--draft-ckpt", str(d_dir)]
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "Vocab mismatch" in capsys.readouterr().err

    # --save-predictions pointing to an existing directory or missing parent fails BEFORE evaluate_benchmark.
    data_file = tmp_path / "quac.json"
    data_file.write_text("{}", encoding="utf-8")
    for bad_dest in (tmp_path, tmp_path / "missing_parent" / "preds.json"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "fp64-moe",
                "benchmark-qa",
                "quac",
                "--data",
                str(data_file),
                "--target-ckpt",
                str(t_dir),
                "--save-predictions",
                str(bad_dest),
            ],
        )
        with pytest.raises(SystemExit) as exc_qa:
            cli.main()
        assert exc_qa.value.code == 2
        capsys.readouterr()


def test_unstarted_and_aborted_sse_stream_releases_semaphore(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    from fp64_moe.server import _SlotReleasingStreamingResponse

    cfg = SimpleNamespace(
        host="127.0.0.1",
        port=8000,
        model_id="sse-leak-test",
        default_max_tokens=4,
        default_draft_steps=2,
        max_concurrent_requests=1,
        inference_timeout_s=0.05,
    )
    target = FP64MoETransformer(ModelConfig.tiny_draft(vocab_size=260))
    app = create_app(target_model=target, draft_model=target, server_config=cfg)  # type: ignore[arg-type]
    sem = app.state.inference_semaphore

    # Simulate an unstarted/aborted SSE response where StreamingResponse.__call__
    # raises OSError (ClientDisconnect) before body_iterator is ever iterated.
    async def abort_unstarted() -> None:
        assert await sem.acquire_async(0.1) is True

        async def _never_started():
            raise AssertionError("body_iterator should not be iterated")
            yield ""  # pragma: no cover

        released = False

        def _release() -> None:
            nonlocal released
            if not released:
                released = True
                sem.release_async()

        resp = _SlotReleasingStreamingResponse(
            _never_started(),
            media_type="text/event-stream",
            on_close=_release,
        )

        async def _fail_send(_msg: dict) -> None:
            raise OSError("client disconnected before body")

        async def _noop_receive() -> dict:
            return {"type": "http.disconnect"}

        with pytest.raises(Exception):
            await resp({"type": "http", "asgi": {"spec_version": "2.4"}}, _noop_receive, _fail_send)

    asyncio.run(abort_unstarted())
    assert sem.acquire(blocking=False) is True
    sem.release()

    # Also verify via TestClient that closing a streaming request without reading any body
    # releases the single slot for both /v1/completions and /v1/chat/completions.
    client = TestClient(app)
    for endpoint, body in (
        ("/v1/completions", {"prompt": "Hi", "max_tokens": 4, "stream": True}),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4, "stream": True}),
    ):
        with client.stream("POST", endpoint, json=body) as resp:
            assert resp.status_code == 200
        assert sem.acquire(blocking=False) is True
        sem.release()
        assert client.post("/v1/completions", json={"prompt": "Ok", "max_tokens": 2}).status_code == 200


def test_nan_drift_preserved_in_metrics_and_sanitized_in_json_and_sse(monkeypatch: pytest.MonkeyPatch) -> None:
    import math
    from fp64_moe.speculative import SpeculativeStats, SpeculativeChunk

    metrics = ServerMetrics()
    nan_stats = SpeculativeStats(prompt_tokens=2, generated_tokens=1, max_prob_sum_drift=math.nan)
    metrics.record(nan_stats, used_speculative=True)
    assert math.isnan(metrics.max_prob_sum_drift)
    assert math.isnan(metrics.to_dict()["max_prob_sum_drift"])

    # Subsequent finite stats must not overwrite NaN.
    metrics.record(SpeculativeStats(prompt_tokens=2, generated_tokens=1, max_prob_sum_drift=0.0), used_speculative=False)
    assert math.isnan(metrics.max_prob_sum_drift)

    # HTTP endpoints (/v1/completions, /v1/metrics, SSE) must sanitize NaN/Inf to null.
    target = FP64MoETransformer(ModelConfig.tiny_draft(vocab_size=260))
    app = create_app(target_model=target, draft_model=target)
    client = TestClient(app)

    monkeypatch.setattr(
        app.state.decoder,
        "generate",
        lambda **_kwargs: ([4], SpeculativeStats(prompt_tokens=2, generated_tokens=1, max_prob_sum_drift=math.nan)),
    )
    resp = client.post("/v1/completions", json={"prompt": "NaN", "max_tokens": 1})
    assert resp.status_code == 200
    body = resp.json()
    assert body["fp64_precision"]["max_prob_sum_drift"] is None
    assert body["speculative_stats"]["max_prob_sum_drift"] is None

    metrics_body = client.get("/v1/metrics").json()
    assert metrics_body["server_metrics"]["max_prob_sum_drift"] is None

    monkeypatch.setattr(
        app.state.decoder,
        "generate_stream",
        lambda **_kwargs: iter([
            SpeculativeChunk(
                token_ids=[4],
                is_finished=True,
                stats=SpeculativeStats(prompt_tokens=2, generated_tokens=1, max_prob_sum_drift=math.inf),
            )
        ]),
    )
    with client.stream("POST", "/v1/completions", json={"prompt": "Inf", "max_tokens": 1, "stream": True}) as sresp:
        assert sresp.status_code == 200
        lines = [ln[6:] for ln in sresp.iter_lines() if ln.startswith("data: ")]
    chunk_payload = json.loads(lines[0])
    assert chunk_payload["speculative_stats"]["max_prob_sum_drift"] is None


def test_sse_disconnect_mid_worker_defers_close_and_semaphore_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import threading
    from fp64_moe.speculative import SpeculativeChunk, SpeculativeStats

    cfg = SimpleNamespace(
        host="127.0.0.1",
        port=8000,
        model_id="sse-race-test",
        default_max_tokens=4,
        default_draft_steps=2,
        max_concurrent_requests=1,
        inference_timeout_s=0.05,
    )
    target = FP64MoETransformer(ModelConfig.tiny_draft(vocab_size=260))
    app = create_app(target_model=target, draft_model=target, server_config=cfg)  # type: ignore[arg-type]
    sem = app.state.inference_semaphore

    entered_worker = threading.Event()
    allow_worker_exit = threading.Event()
    gen_closed = False
    close_error: BaseException | None = None

    def slow_stream(**_kwargs):
        nonlocal gen_closed, close_error
        try:
            yield SpeculativeChunk(
                token_ids=[4],
                is_finished=False,
                stats=SpeculativeStats(prompt_tokens=2, generated_tokens=1, max_prob_sum_drift=0.0),
            )
            # Signal that the worker thread is actively inside next(gen) for chunk 2.
            entered_worker.set()
            assert allow_worker_exit.wait(timeout=5.0)
            yield SpeculativeChunk(
                token_ids=[5],
                is_finished=True,
                stats=SpeculativeStats(prompt_tokens=2, generated_tokens=2, max_prob_sum_drift=0.0),
            )
        except BaseException as exc:
            if not isinstance(exc, GeneratorExit):
                close_error = exc
            raise
        finally:
            gen_closed = True

    monkeypatch.setattr(app.state.decoder, "generate_stream", slow_stream)

    async def run_disconnect_during_worker() -> None:
        req_body = json.dumps({"prompt": "Hi", "max_tokens": 2, "stream": True}).encode("utf-8")
        req_sent = False
        disconnect_event = asyncio.Event()
        sent_messages: list[dict] = []

        async def receive() -> dict:
            nonlocal req_sent
            if not req_sent:
                req_sent = True
                return {"type": "http.request", "body": req_body, "more_body": False}
            await disconnect_event.wait()
            return {"type": "http.disconnect"}

        async def send(msg: dict) -> None:
            sent_messages.append(msg)

        scope = {
            "type": "http",
            "asgi": {"spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/completions",
            "raw_path": b"/v1/completions",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
        }

        app_task = asyncio.create_task(app(scope, receive, send))
        # Wait until the worker thread is blocked inside the second next(gen) call.
        while not entered_worker.is_set():
            await asyncio.sleep(0.002)

        # Trigger client disconnect while next(gen) is still executing in the worker thread.
        disconnect_event.set()
        await asyncio.sleep(0.02)

        # Semaphore must NOT be released while worker is still inside next(gen).
        assert sem.acquire(blocking=False) is False
        assert gen_closed is False

        # Let the worker thread exit next(gen) and wait for ASGI teardown to finish.
        allow_worker_exit.set()
        await app_task

        assert any(m.get("type") == "http.response.start" and m.get("status") == 200 for m in sent_messages)

    asyncio.run(run_disconnect_during_worker())
    assert close_error is None
    assert gen_closed is True
    # Semaphore is now released after the worker exited next(gen).
    assert sem.acquire(blocking=False) is True
    sem.release()


def test_inference_semaphore_and_app_across_multiple_event_loops() -> None:
    import asyncio

    cfg = SimpleNamespace(
        host="127.0.0.1",
        port=8000,
        model_id="multi-loop-test",
        default_max_tokens=4,
        default_draft_steps=2,
        max_concurrent_requests=1,
        inference_timeout_s=0.02,
    )
    target = FP64MoETransformer(ModelConfig.tiny_draft(vocab_size=260))
    app = create_app(target_model=target, draft_model=target, server_config=cfg)  # type: ignore[arg-type]
    sem = app.state.inference_semaphore

    async def exercise_loop(hold_and_wake: bool) -> None:
        assert await sem.acquire_async(0.1) is True
        # Contended acquire_async times out cleanly on this loop.
        assert await sem.acquire_async(0.01) is False
        if hold_and_wake:
            loop = asyncio.get_running_loop()
            loop.call_later(0.005, sem.release_async)
            assert await sem.acquire_async(0.2) is True
        sem.release_async()

    # Run across multiple independent event loops without cross-loop RuntimeError.
    asyncio.run(exercise_loop(hold_and_wake=True))
    asyncio.run(exercise_loop(hold_and_wake=False))
    asyncio.run(exercise_loop(hold_and_wake=True))

    # Also interleave with TestClient (which runs its own AnyIO event loop).
    client = TestClient(app)
    assert client.post("/v1/completions", json={"prompt": "Loop1", "max_tokens": 2}).status_code == 200
    with client.stream("POST", "/v1/completions", json={"prompt": "Loop1", "max_tokens": 2, "stream": True}) as resp:
        assert resp.status_code == 200
        list(resp.iter_lines())

    # Holding the slot causes 503 on TestClient, and another asyncio.run still works afterwards.
    assert sem.acquire(blocking=False) is True
    try:
        assert client.post("/v1/completions", json={"prompt": "Busy", "max_tokens": 2}).status_code == 503
    finally:
        sem.release()

    asyncio.run(exercise_loop(hold_and_wake=True))
    assert sem.acquire(blocking=False) is True
    sem.release()
