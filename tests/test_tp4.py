from concurrent.futures import CancelledError
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from threading import Event

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fp64_moe import (
    FP64AdamW, FP64MoETransformer, ModelConfig, MoEConfig, SpeculativeConfig,
    SpeculativeDecoder, TokiPonaTokenizer, autoregressive_generate, create_app, train_step,
)
from fp64_moe import cli, studio
from fp64_moe.quantization import PackedInt4
from fp64_moe.toki_pona import TP4TokenReader, TP4Writer, encode_codes, index_tp4, iter_tp4_codes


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


def test_unpack_cli_rejects_a_pending_append_even_with_complete_frames(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "corpus.tp4"
    with corpus.open("wb") as output:
        writer = TP4Writer(output)
        writer.write_codes(b"\x01")
        writer.finish()
    studio._append_journal_path(corpus.resolve()).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["fp64-moe", "unpack-tp4", str(corpus)])
    with pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 2
    result = capsys.readouterr()
    assert result.out == ""
    assert "Interrupted corpus append" in result.err


def test_tp4_index_reads_original_frames_across_padding_and_empty_frames():
    source = BytesIO()
    frames = (b"\x01\x02\x03", b"", b"\x05\x0f\x02\x07\x09", b"\x08\x06")
    for frame in frames:
        writer = TP4Writer(source)
        for offset in range(0, len(frame), 2):
            writer.write_codes(frame[offset:offset + 2])
        writer.finish()

    original = source.getvalue()
    digest = hashlib.sha256()
    offsets = []
    index = index_tp4(source, len(original), 1, report=offsets.append, digest=digest.update)
    reader = TP4TokenReader(source, index)
    expected = b"".join(frames)
    assert reader.count == len(expected)
    assert digest.digest() == hashlib.sha256(original).digest()
    assert offsets[0] == 0 and offsets[-1] == len(original)
    # Windows cross frame boundaries without reading a header or odd-frame padding.
    for start in reversed(range(len(expected) + 1)):
        for size in range(len(expected) + 1):
            reader.seek(start)
            assert reader.read(size) == expected[start:start + size]


def test_tp4_writer_rejects_out_of_range_codes_without_changing_frame():
    source = BytesIO()
    writer = TP4Writer(source)
    writer.write_codes(b"\x02")
    with pytest.raises(ValueError, match="between 0 and 15"):
        writer.write_codes(b"\x10\x05")
    writer.write_codes(b"\x03")
    writer.finish()
    source.seek(0)
    assert b"".join(iter_tp4_codes(source.read, len(source.getvalue()), 1)) == b"\x02\x03"


@pytest.mark.parametrize("bad_payload", [b"\x01", b"\xf0", b"\x80\x00"])
def test_tp4_rejects_invalid_padding_incomplete_escape_and_trailing_garbage(bad_payload):
    data = BytesIO(b"TP4\x01" + (1).to_bytes(8, "big") + bad_payload)
    with pytest.raises(ValueError):
        list(iter_tp4_codes(data.read, len(data.getvalue()), 1))
    with pytest.raises(ValueError):
        index_tp4(data, len(data.getvalue()), 1)


def test_tp4_export_attributes_unencodable_text_to_its_source(tmp_path):
    first = tmp_path / "first.txt"
    first.write_text("toki pona", encoding="utf-8")
    second = tmp_path / "second.txt"
    second.write_text("toki?", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Unsupported TP4 character .* Affected file: .*second\.txt"):
        studio.export_corpus((first, second), tmp_path / "corpus.tp4", Event(),
                             pdf_cache=tmp_path / "cache", progress=lambda _: None, tokenizer_name="toki-pona")


def test_tp4_direct_training_reuses_index_only_for_unchanged_corpus(tmp_path, monkeypatch):
    from fp64_moe import toki_pona

    destination = tmp_path / "direct.tp4"
    with destination.open("wb") as output:
        for frame in (b"\x01\x02\x03" * 12, b"\x04\x05\x06" * 12):
            writer = TP4Writer(output)
            writer.write_codes(frame)
            writer.finish()
    trainer = studio.TrainingStudio(tmp_path / "checkpoints")

    def unexpected_stage(*args, **kwargs):
        pytest.fail("direct TP4 training restaged an already packed corpus")

    monkeypatch.setattr(studio, "_write_tp4_stream", unexpected_stage)
    settings = studio.TrainingSettings(source="corpus", file_path=destination, tokenizer="toki-pona",
                                       steps=1, context=8, batch_size=1)
    index_calls = []
    index_original = toki_pona.index_tp4

    def tracked_index(*args, **kwargs):
        index_calls.append(1)
        return index_original(*args, **kwargs)

    monkeypatch.setattr(toki_pona, "index_tp4", tracked_index)
    for _ in range(2):
        trainer.start(settings)
        trainer.worker.join(timeout=15)
        run = trainer.snapshot()
        assert run["status"] == "complete", run["error"]
    assert len(index_calls) == 1

    # A corrupted cache can preserve the packed byte length while shifting logical offsets.
    cache = next((trainer.output_dir / ".tp4-index-cache").glob("*.json"))
    metadata = json.loads(cache.read_text(encoding="utf-8"))
    metadata["counts"][0] -= 1
    cache.write_text(json.dumps(metadata), encoding="utf-8")
    trainer.start(settings)
    trainer.worker.join(timeout=15)
    run = trainer.snapshot()
    assert run["status"] == "complete", run["error"]
    assert len(index_calls) == 2
    assert run["settings"]["training_tokens"] + run["settings"]["validation_tokens"] == 72

    # Overwrite the first packed byte with an invalid escape without changing file size.
    with destination.open("r+b") as output:
        output.seek(12)
        output.write(b"\xfa")
    trainer.start(settings)
    trainer.worker.join(timeout=15)
    run = trainer.snapshot()
    assert run["status"] == "failed"
    assert "Invalid TP4 punctuation escape" in run["error"]
    assert len(index_calls) == 3


def test_tp4_append_reuses_index_across_committed_appends(tmp_path, monkeypatch):
    from fp64_moe import toki_pona

    source = tmp_path / "source.txt"
    source.write_text("toki pona", encoding="utf-8")
    destination = tmp_path / "corpus.tp4"
    options = dict(pdf_cache=tmp_path / "cache", tokenizer_name="toki-pona", progress=lambda _: None)
    studio.export_corpus((source,), destination, Event(), **options)

    def unexpected_scan(*args, **kwargs):
        pytest.fail("TP4 append rescanned a corpus with an up-to-date index")

    monkeypatch.setattr(toki_pona, "index_tp4", unexpected_scan)
    for _ in range(3):
        studio.export_corpus((source,), destination, Event(), append=True, **options)
    with destination.open("rb") as packed:
        codes = b"".join(iter_tp4_codes(packed.read, destination.stat().st_size, 8))
    assert TokiPonaTokenizer().decode(codes) == "\n".join(["toki pona"] * 4)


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


def test_tp4_writer_finish_idempotent_and_trailing_escape_rejected_before_yield() -> None:
    # Odd and even lengths with repeated finish() calls must produce identical valid frames.
    for codes in (b"\x01\x02\x03", b"\x04\x05"):
        buf = BytesIO()
        writer = TP4Writer(buf)
        writer.write_codes(codes)
        first_size = writer.finish()
        snapshot = buf.getvalue()
        second_size = writer.finish()
        assert first_size == second_size == len(snapshot)
        assert writer.pending == b""
        assert writer._finished is True
        assert buf.getvalue() == snapshot
        with pytest.raises(ValueError, match="finished"):
            writer.write_codes(b"\x01")
        buf.seek(0)
        assert b"".join(iter_tp4_codes(buf.read, len(snapshot), 1)) == codes

    # Trailing incomplete escape must fail BEFORE yielding the final chunk containing ESCAPE.
    for count, payload in ((3, b"\x01\xf0"), (2, b"\x0f")):
        stream = BytesIO(b"TP4\x01" + count.to_bytes(8, "big") + payload)
        it = iter_tp4_codes(stream.read, len(stream.getvalue()), 1)
        seen: list[bytes] = []
        with pytest.raises(ValueError, match="Incomplete TP4 punctuation escape"):
            for chunk in it:
                seen.append(chunk)
        # Only the valid leading chunk (if any) was yielded; the final chunk with ESCAPE was not.
        assert len(seen) == (1 if count == 3 else 0)


def test_tp4_encode_codes_translate_and_invalid_chars() -> None:
    assert encode_codes("TOKI\r\npona,\r.") == bytes([
        11, 8, 4, 2, 15, 2, 9, 8, 7, 0, 15, 1, 15, 2, 15, 0
    ])
    for bad in ("\x00", "\x0f", "!", "?", "é", "😀"):
        with pytest.raises(ValueError, match="Unsupported TP4 character"):
            encode_codes(f"toki{bad}")


def test_tp4_writer_validates_escapes_and_packs_odd_chunk_boundaries() -> None:
    # Invalid escape pair within one chunk must fail without mutating state.
    buf = BytesIO()
    writer = TP4Writer(buf)
    writer.write_codes(b"\x01")
    with pytest.raises(ValueError, match="Invalid TP4 punctuation escape"):
        writer.write_codes(b"\x0f\x03")
    with pytest.raises(ValueError, match="Invalid TP4 punctuation escape"):
        writer.write_codes(b"\x0f\x0f\x00")
    writer.write_codes(b"\x02\x03")
    writer.finish()
    buf.seek(0)
    assert b"".join(iter_tp4_codes(buf.read, len(buf.getvalue()), 2)) == b"\x01\x02\x03"

    # Escape split across chunk boundary: valid (15 then 0..2) succeeds, invalid fails,
    # and trailing 15 on finish() is rejected.
    buf2 = BytesIO()
    writer2 = TP4Writer(buf2)
    writer2.write_codes(b"\x01\x0f")
    with pytest.raises(ValueError, match="Invalid TP4 punctuation escape"):
        writer2.write_codes(b"\x04")
    with pytest.raises(ValueError, match="Incomplete TP4 punctuation escape"):
        writer2.finish()
    # Completing the escape and appending an odd chunk packs across boundaries cleanly.
    writer2.write_codes(b"\x01\x02\x03")
    writer2.write_codes(b"\x04\x05")
    writer2.finish()
    buf2.seek(0)
    assert b"".join(iter_tp4_codes(buf2.read, len(buf2.getvalue()), 1)) == b"\x01\x0f\x01\x02\x03\x04\x05"
