from concurrent.futures import CancelledError
from io import BytesIO
import json
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fp64_moe import (
    FP64AdamW, FP64MoETransformer, ModelConfig, MoEConfig, SpeculativeConfig,
    SpeculativeDecoder, TokiPonaTokenizer, autoregressive_generate, create_app, train_step,
)
from fp64_moe import studio
from fp64_moe.quantization import PackedInt4
from fp64_moe.toki_pona import TP4TokenReader, TP4Writer, iter_tp4_codes


def test_tp4_code_mapping_and_unaligned_windows():
    tokenizer = TokiPonaTokenizer()
    codes = bytes(tokenizer.encode("AEIJKLMNOPSTUW . ,\r\nw"))
    assert codes == bytes([*range(15), 15, 0, 14, 15, 1, 15, 2, 13])
    assert tokenizer.decode(codes) == "aeijklmnopstuw . ,\nw"
    assert tokenizer.decoder([15])([1]) == ","
    assert tokenizer.eos_token_id is None
    with pytest.raises(ValueError, match="Unsupported TP4 character"):
        tokenizer.encode("toki pona!")

    frame = BytesIO()
    writer = TP4Writer(frame)
    writer.write_codes(codes[:5])
    writer.write_codes(codes[5:])
    writer.finish()
    binary = frame.getvalue()
    assert binary[:12] == b"TP4\x01" + len(codes).to_bytes(8, "big")
    assert binary[12:16] == bytes.fromhex("01234567")
    assert binary[-1] == 0xD0
    frame.seek(0)
    assert b"".join(iter_tp4_codes(frame.read, len(binary), 1)) == codes
    reader = TP4TokenReader(frame, len(codes))
    for start in range(len(codes) + 1):
        reader.seek(start)
        assert reader.read(5) == codes[start:start + 5]


@pytest.mark.parametrize("bad_payload", [b"\x01", b"\xf0", b"\x80\x00"])
def test_tp4_rejects_invalid_padding_incomplete_escape_and_trailing_garbage(bad_payload):
    data = BytesIO(b"TP4\x01" + (1).to_bytes(8, "big") + bad_payload)
    with pytest.raises(ValueError):
        list(iter_tp4_codes(data.read, len(data.getvalue()), 1))


def test_tp4_corpus_append_and_train(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "DATA_CHUNK_BYTES", 1)
    first = tmp_path / "first.txt"
    first.write_bytes(b"JAN li toki, jan li kute.\r\n" * 15 + b"a")
    second = tmp_path / "second.txt"
    second.write_text("toki pona li pona.", encoding="utf-8")
    destination = tmp_path / "corpus.tp4"
    options = dict(pdf_cache=tmp_path / "cache", tokenizer_name="toki-pona")
    studio.export_corpus((first,), destination, Event(), progress=lambda _: None, **options)

    original = destination.read_bytes()
    cancel = Event()

    def cancel_append(update):
        if update.stage == "appending" and update.processed_bytes:
            cancel.set()

    with pytest.raises(CancelledError):
        studio.export_corpus((second,), destination, cancel, progress=cancel_append, append=True, **options)
    assert destination.read_bytes() == original
    studio.export_corpus((second,), destination, Event(), progress=lambda _: None, append=True, **options)
    assert destination.read_bytes().startswith(original)
    with destination.open("rb") as corpus:
        decode = TokiPonaTokenizer().decoder()
        text = "".join(decode(chunk) for chunk in iter_tp4_codes(corpus.read, destination.stat().st_size, 1))
    assert text == "jan li toki, jan li kute.\n" * 15 + "a\ntoki pona li pona."

    trainer = studio.TrainingStudio(tmp_path / "checkpoints")
    trainer.start(studio.TrainingSettings(
        source="file", input_paths=(destination, second), tokenizer="toki-pona", precision="int4",
        steps=1, context=8, batch_size=1,
    ))
    trainer.worker.join(timeout=15)
    run = trainer.snapshot()
    assert run["status"] == "complete", run["error"]
    assert run["settings"]["training_tokens"] > 0
    model = FP64MoETransformer.load_checkpoint(Path(run["checkpoint"]))
    assert model.config.vocab_size == 16
    assert isinstance(model.embed_tokens, PackedInt4)
    assert trainer.generate(studio.SampleRequest(run_id=run["id"], prompt="toki pona"))["text"]


def test_packed_int4_update_checkpoint_and_cached_decoding(tmp_path):
    config = ModelConfig(
        tokenizer="toki-pona", precision="int4", vocab_size=16, hidden_dim=12,
        num_layers=1, num_heads=2, num_kv_heads=1, max_seq_len=64, tie_word_embeddings=False,
        moe=MoEConfig(num_experts=2, num_experts_per_tok=1, expert_hidden_dim=15),
    )
    model = FP64MoETransformer(config)
    params = model.named_parameters()
    assert all(isinstance(weight, PackedInt4) for weight in params.values())
    odd = params["blocks.0.ffn.experts.0.w_down"]
    assert odd.codes.shape == (12, 8)
    assert not np.any(odd.codes[..., -1] & 15)
    assert odd.codes.dtype == np.uint8
    assert odd.peaks.dtype == np.float32

    ids = TokiPonaTokenizer().encode("toki")
    optimizer = FP64AdamW(params)
    before = model.embed_tokens.unpack()
    step = train_step(model, optimizer, ids[:-1], ids[1:])
    assert np.isfinite(step.total_loss)
    assert not np.array_equal(before, model.embed_tokens.unpack())
    for states in (optimizer.m, optimizer.v, optimizer.comp):
        assert all(isinstance(state, PackedInt4) for state in states.values())
    assert all(state.log_unsigned for state in optimizer.v.values())

    full = model.forward(ids).logits
    cache = model.create_kv_cache()
    assert isinstance(cache.layers[0].k, PackedInt4)
    model.forward(ids[:3], kv_cache=cache)
    cache.rollback(1)
    cached = model.forward(ids[2:], kv_cache=cache, start_pos=2).logits
    np.testing.assert_allclose(cached, full[:, 2:], rtol=1e-5, atol=1e-6)

    path = model.save_checkpoint(tmp_path)
    with np.load(path / "weights_fp64.npz") as checkpoint:
        assert checkpoint["embed_tokens"].shape == (16, 6)
        assert checkpoint["embed_tokens"].dtype == np.uint8
    restored = FP64MoETransformer.load_checkpoint(path)
    np.testing.assert_array_equal(restored.forward(ids).logits, full)
    widened = FP64MoETransformer.load_checkpoint(path, precision="fp64")
    np.testing.assert_array_equal(widened.embed_tokens, model.embed_tokens.unpack())
    restored_from_float = FP64MoETransformer.load_checkpoint(
        widened.save_checkpoint(tmp_path / "float"), precision="int4",
    )
    np.testing.assert_array_equal(restored_from_float.forward(ids).logits, full)

    draft = FP64MoETransformer(ModelConfig.from_dict({**config.to_dict(), "seed": 14}))
    decoder = SpeculativeDecoder(restored, draft)
    tokens, _ = decoder.generate(ids, max_new_tokens=12)
    expected, _ = autoregressive_generate(restored, ids, max_new_tokens=12)
    assert tokens == expected and len(tokens) == 12
    _, stats = decoder.generate(ids, max_new_tokens=12, config=SpeculativeConfig(temperature=0.8, seed=14))
    assert stats.max_prob_sum_drift < 1e-14

    client = TestClient(create_app(target_model=restored, draft_model=draft))
    request = {"prompt": "toki.", "max_tokens": 8, "seed": 42}
    plain = client.post("/v1/completions", json=request)
    assert plain.status_code == 200
    streamed = client.post("/v1/completions", json={**request, "stream": True})
    chunks = [json.loads(line[6:])["choices"][0] for line in streamed.text.splitlines()
              if line.startswith("data: {")]
    assert "".join(chunk["text"] for chunk in chunks) == plain.json()["choices"][0]["text"]
    assert chunks[-1]["finish_reason"] == "length"
    chat = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "toki pona."}], "max_tokens": 4,
    })
    assert chat.status_code == 200
    assert client.post("/v1/completions", json={**request, "prompt": "toki?"}).status_code == 400
