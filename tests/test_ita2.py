import io
from contextlib import closing
from pathlib import Path
from threading import Event

import pytest

from fp64_moe import FP64MoETransformer, ITA2Tokenizer
from fp64_moe import studio
from fp64_moe.server import create_app
from fp64_moe.studio import TrainingSettings, TrainingStudio
from fp64_moe.tokenizer import _approximate_ita2


def test_ita2_code_values_and_shifted_continuation():
    tokenizer = ITA2Tokenizer()
    # Standard code values, with four reserved model IDs before the ITA2 codes.
    assert tokenizer.encode("a1b", add_bos=False) == [7, 31, 27, 35, 29]
    assert tokenizer.decode(tokenizer.encode("a1b – café!")) == "A1B - CAFE."
    assert tokenizer.decode(tokenizer.encode("“œuf”\tß; ½ × ２… 😀")) == "'OEUF' SS: 1/2 X 2... �"

    decode = tokenizer.decoder(tokenizer.encode("A1"))
    assert decode([27]) == "1"
    assert decode([35]) == ""
    assert decode([29]) == "B"
    assert tokenizer.decoder()([29]) == "B"


@pytest.mark.parametrize("binary", [False, True])
def test_studio_trains_and_serves_an_ita2_checkpoint(tmp_path, monkeypatch, binary):
    # Force UTF-8 and shift state to cross read boundaries in the Studio spool.
    monkeypatch.setattr("fp64_moe.studio.DATA_CHUNK_BYTES", 5)
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Pass 1234, café.\n" * 10, encoding="utf-8")
    if binary:
        destination = corpus.with_suffix(".ita2")
        studio.export_corpus((corpus,), destination, Event(), pdf_cache=tmp_path / "cache",
                             progress=lambda _: None, tokenizer_name="ita2")
        corpus = destination
    trainer = TrainingStudio(tmp_path / "checkpoints")
    trainer.start(TrainingSettings(source="file", input_paths=(corpus,), tokenizer="ita2",
                                   context=8, steps=1, batch_size=1))
    trainer.worker.join(timeout=15)
    run = trainer.snapshot()
    assert run["status"] == "complete", run["error"]
    assert run["settings"]["training_tokens"] > 0

    model = FP64MoETransformer.load_checkpoint(Path(run["checkpoint"]))
    assert model.config.tokenizer == "ita2"
    assert model.config.vocab_size == 36
    app = create_app(target_model=model)
    assert app.state.tokenizer.decode(app.state.tokenizer.encode("a1")) == "A1"
    assert app.state.draft_model.config.tokenizer == "ita2"


def test_binary_ita2_corpus_round_trip(tmp_path, monkeypatch):
    # Split the UTF-8 input and shift sequences across reads.
    monkeypatch.setattr(studio, "DATA_CHUNK_BYTES", 1)
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "a.txt").write_text("a1", encoding="utf-8")
    (sources / "b.ita2").write_bytes(bytes([25, 27, 23]))  # B, FIGS, 1
    (sources / "c.txt").write_text("2e\u0301😀", encoding="utf-8")
    destination = tmp_path / "corpus.ita2"
    result = studio.export_corpus((sources,), destination, Event(), pdf_cache=tmp_path / "cache",
                                  progress=lambda _: None, tokenizer_name="ita2")

    # A1, LF, LTRS, B1, LF, 2E?; every byte is a raw code without model offsets.
    expected = bytes([3, 27, 23, 2, 31, 25, 27, 23, 2, 19, 31, 1, 27, 25])
    assert destination.read_bytes() == expected
    assert result.total_bytes == len(expected)
    with closing(studio._FileCorpus((destination,), Event())) as corpus:
        tokens = io.BytesIO()
        trainer = TrainingStudio(tmp_path / "checkpoints")
        run = studio.Run("round-trip", {})
        assert trainer._encode_ita2_corpus(corpus, corpus.size, tokens, run) == len(expected)
        assert tokens.getvalue() == bytes(code + 4 for code in expected)


def test_invalid_binary_ita2_preserves_existing_export(tmp_path):
    source = tmp_path / "bad.ita2"
    source.write_bytes(b"\x20")
    destination = tmp_path / "corpus.ita2"
    destination.write_bytes(b"\x03")
    with pytest.raises(ValueError, match=r"Invalid ITA2 data.*bad\.ita2"):
        studio.export_corpus((source,), destination, Event(), pdf_cache=tmp_path / "cache",
                             progress=lambda _: None, tokenizer_name="ita2")
    assert destination.read_bytes() == b"\x03"


def test_append_binary_ita2_resets_figures_at_the_boundary(tmp_path):
    destination = tmp_path / "corpus.ita2"
    original = bytes([3, 27, 23])  # A, FIGS, 1
    destination.write_bytes(original)
    source = tmp_path / "more.ita2"
    source.write_bytes(bytes([25, 27, 19]))  # B, FIGS, 2

    result = studio.export_corpus((source,), destination, Event(), pdf_cache=tmp_path / "cache",
                                  progress=lambda _: None, tokenizer_name="ita2", append=True)

    added = bytes([2, 31, 25, 27, 19])  # LF, LTRS, B, FIGS, 2
    assert result.total_bytes == len(added)
    assert destination.read_bytes() == original + added
    assert ITA2Tokenizer().decode([code + 4 for code in destination.read_bytes()]) == "A1\nB2"


def test_ita2_approximate_lru_cache_and_decoder_final_flag():
    _approximate_ita2.cache_clear()
    tok = ITA2Tokenizer()
    tokens, figures = tok.encode_chunk("ééé111éé")
    info_first = _approximate_ita2.cache_info()
    assert info_first.maxsize == 2048
    assert info_first.hits >= 5
    assert info_first.misses == 2

    # Second call reuses cached character approximations without adding misses.
    tokens2, figures2 = tok.encode_chunk("ééé111éé")
    assert (tokens2, figures2) == (tokens, figures)
    assert _approximate_ita2.cache_info().misses == 2

    dec = tok.decoder()
    assert dec(tokens[:2], final=False) + dec(tokens[2:], final=True) == "EEE111EE"
