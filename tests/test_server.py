from __future__ import annotations

import json

from fastapi.testclient import TestClient

from fp64_moe import (
    ByteTokenizer,
    FP64MoETransformer,
    ModelConfig,
    ServerConfig,
    create_app,
)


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
    assert data["backend"]["native_loaded"] is True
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
