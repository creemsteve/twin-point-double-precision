from pathlib import Path

from fp64_moe import FP64MoETransformer, ITA2Tokenizer
from fp64_moe.server import create_app
from fp64_moe.studio import TrainingSettings, TrainingStudio


def test_ita2_code_values_and_shifted_continuation():
    tokenizer = ITA2Tokenizer()
    # Standard code values, with four reserved model IDs before the ITA2 codes.
    assert tokenizer.encode("a1b", add_bos=False) == [7, 31, 27, 35, 29]
    assert tokenizer.decode(tokenizer.encode("a1b – café!")) == "A1B - CAF��"

    decode = tokenizer.decoder(tokenizer.encode("A1"))
    assert decode([27]) == "1"
    assert decode([35]) == ""
    assert decode([29]) == "B"
    assert tokenizer.decoder()([29]) == "B"


def test_studio_trains_and_serves_an_ita2_checkpoint(tmp_path, monkeypatch):
    # Force UTF-8 and shift state to cross read boundaries in the Studio spool.
    monkeypatch.setattr("fp64_moe.studio.DATA_CHUNK_BYTES", 5)
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Pass 1234, café.\n" * 10, encoding="utf-8")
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
