from __future__ import annotations

import json

import pytest

from fp64_moe import FP64MoETransformer, ModelConfig
from fp64_moe import qa_benchmark
from fp64_moe.cli import main
from fp64_moe.qa_benchmark import Prediction, Question, load_predictions, load_questions, score_predictions
from fp64_moe.speculative import SpeculativeChunk, SpeculativeStats, autoregressive_generate
from fp64_moe.tokenizer import ByteTokenizer, ITA2Tokenizer


def test_quac_official_predictions_and_human_agreement(tmp_path):
    data = tmp_path / "quac.json"
    predictions = tmp_path / "answers.jsonl"

    def turn(index, answers):
        return {
            "id": f"d_q#{index}", "question": "What happened?",
            "answers": [{"text": answer} for answer in answers],
            "yesno": "x", "followup": "m",
        }

    data.write_text(json.dumps({"data": [{"paragraphs": [
        {"id": "d", "context": "Blue sky. Clear sky.", "qas": [
            turn(0, ["blue sky", "clear sky"]),
            turn(1, ["CANNOTANSWER", "blue sky"]),
            turn(2, ["Mercury", "Mars"]),
        ]},
        {"id": "other", "context": "Another passage.", "qas": [turn(3, ["passage"])]},
    ]}]}), encoding="utf-8")
    predictions.write_text(
        json.dumps({"qid": ["d_q#0", "d_q#1", "d_q#2"],
                    "best_span_str": ["blue sky", "CANNOTANSWER", "Mars"],
                    "yesno": ["x", "y", "x", "x"], "followup": ["m", "m", "n"]}) + "\n"
        + json.dumps({"qid": ["d_q#3"], "best_span_str": ["passage"]}) + "\n",
        encoding="utf-8",
    )

    questions = load_questions(data, "quac", limit=1)
    answers = load_predictions(predictions, "quac")
    scores = score_predictions("quac", questions, answers)
    assert scores["questions"] == 3
    assert scores["scored_questions"] == 2
    assert scores["dialogues"] == 1
    assert scores["f1"] == 87.5
    assert scores["unfiltered_f1"] == 75.0
    assert scores["heqq"] == scores["heqd"] == scores["unanswerable_accuracy"] == 100.0
    assert scores["yesno_accuracy"] == 50.0
    assert scores["followup_accuracy"] == 100.0

    del answers["d_q#0"]
    missing = score_predictions("quac", questions, answers)
    assert missing["missing_predictions"] == 1
    assert missing["heqq"] == 50.0
    assert missing["heqd"] == 0.0


def test_triviaqa_verified_web_uses_aliases_and_document_ids(tmp_path):
    data = tmp_path / "trivia.json"
    data.write_text(json.dumps({
        "Domain": "Web", "VerifiedEval": True, "Data": [
            {"QuestionId": "tc_1", "Question": "What is it?", "QuestionPartOfVerifiedEval": True,
             "Answer": {"NormalizedAliases": ["new york"], "HumanAnswers": ["The Big Apple"]},
             "EntityPages": [{"Filename": "ny.txt", "DocPartOfVerifiedEval": True}],
             "SearchResults": [{"Filename": "1/1.txt", "DocPartOfVerifiedEval": True},
                               {"Filename": "1/2.txt", "DocPartOfVerifiedEval": False}]},
            {"QuestionId": "tc_2", "QuestionPartOfVerifiedEval": False},
        ],
    }), encoding="utf-8")
    questions = load_questions(data, "triviaqa")
    assert [q.id for q in questions] == ["tc_1--ny.txt", "tc_1--1/1.txt"]
    scores = score_predictions("triviaqa", questions, {"tc_1--1/1.txt": Prediction("The BIG_Apple!")})
    assert scores["missing_predictions"] == 1
    assert scores["exact_match"] == scores["f1"] == 50.0


def test_quac_prompt_uses_generated_history_and_bounds_utf8(monkeypatch):
    tokenizer = ByteTokenizer()
    calls = []
    model = FP64MoETransformer(ModelConfig(
        hidden_dim=8, num_heads=2, num_kv_heads=1, max_seq_len=220, num_layers=1,
        moe=None, dense_intermediate_dim=16,
    ))

    def complete(model, tokens, *, max_new_tokens, eos_token_id):
        assert len(tokens) + max_new_tokens <= model.config.max_seq_len
        calls.append(tokenizer.decode(tokens))
        yield SpeculativeChunk(
            token_ids=tokenizer.encode("Predicted\nAnother turn", add_bos=False),
            is_finished=True,
            stats=SpeculativeStats(),
        )

    monkeypatch.setattr(qa_benchmark, "autoregressive_stream", complete)
    questions = [
        Question("one", "First?", ("secret reference",), dialogue="d", context="é" * 500),
        Question("two", "Then?", ("secret reference",), dialogue="d", context="é" * 500),
        Question("three", "Again?", ("secret reference",), dialogue="e", context="New passage"),
    ]
    answers, truncated = qa_benchmark.generate_predictions(questions, model, max_new_tokens=32)
    assert truncated == 2
    assert all(pred.text == "Predicted" for pred in answers.values())
    assert "Question: First?\nAnswer: Predicted" in calls[1]
    assert "First?" not in calls[2]
    assert all("secret reference" not in prompt and "\ufffd" not in prompt for prompt in calls)


def test_triviaqa_checkpoint_cli_and_prediction_roundtrip(tmp_path, monkeypatch, capsys):
    data = tmp_path / "trivia.json"
    data.write_text(json.dumps({
        "Domain": "Wikipedia", "Data": [
            {"QuestionId": "q", "Question": "Which letter?",
             "Answer": {"NormalizedAliases": ["y"]},
             "EntityPages": [{"Filename": "letter.txt"}]},
        ],
    }), encoding="utf-8")
    evidence = tmp_path / "evidence" / "wikipedia"
    evidence.mkdir(parents=True)
    (evidence / "letter.txt").write_text("The letter is Y. " * 50, encoding="utf-8")
    model = FP64MoETransformer(ModelConfig(
        vocab_size=260, hidden_dim=8, num_heads=2, num_kv_heads=1,
        max_seq_len=128, num_layers=1, moe=None, dense_intermediate_dim=16,
    ))
    for weights in model.named_parameters().values():
        weights.fill(0)
    model.norm_f_w.fill(1)
    # With zero residual layers, a tied embedding selects Y from the answer cue.
    model.embed_tokens[:, 0] = 1
    model.embed_tokens[ord("Y") + 4, 0] = 2
    checkpoint = model.save_checkpoint(tmp_path / "ckpt")
    output = tmp_path / "answers.json"

    args = ["fp64-moe", "benchmark-qa", "triviaqa", "--data", str(data),
            "--results-dir", str(tmp_path / "reports")]
    monkeypatch.setattr("sys.argv", args + [
        "--target-ckpt", str(checkpoint), "--max-answer-tokens", "1",
        "--evidence-dir", str(evidence.parent), "--save-predictions", str(output),
    ])
    main()
    captured = capsys.readouterr()
    run = json.loads(captured.out)
    assert "Saved benchmark results to" in captured.err
    assert "Saved generated answers to" in captured.err
    assert run["exact_match"] == run["f1"] == 100.0
    assert run["truncated_prompts"] == 1
    assert json.loads(output.read_text(encoding="utf-8")) == {"q": "Y"}

    monkeypatch.setattr("sys.argv", args + ["--predictions", str(output)])
    main()
    captured = capsys.readouterr()
    saved = json.loads(captured.out)
    assert "Saved benchmark results to" in captured.err
    assert "Saved generated answers to" not in captured.err
    assert saved["predicted_questions"] == 1
    assert saved["f1"] == run["f1"]

    monkeypatch.setattr("sys.argv", args + ["--predictions", str(output), "--max-answer-tokens", "1"])
    with pytest.raises(SystemExit, match="2"):
        main()


def test_token_f1_empty_strings():
    assert qa_benchmark._token_f1("", "") == 1.0
    assert qa_benchmark._token_f1("   ", "\t") == 1.0
    assert qa_benchmark._token_f1("", "answer") == 0.0
    assert qa_benchmark._token_f1("answer", "") == 0.0


def test_triviaqa_symlinked_evidence_dir_and_invalid_utf8(tmp_path):
    real_wiki = tmp_path / "real_wiki"
    real_wiki.mkdir()
    (real_wiki / "page.txt").write_bytes(b"Evidence text " + b"\xff\xfe" + b" continues.")
    (tmp_path / "outside.txt").write_text("should not be read", encoding="utf-8")

    evidence_root = tmp_path / "evidence"
    evidence_root.mkdir()
    (evidence_root / "wikipedia").symlink_to(real_wiki, target_is_directory=True)

    question = Question("q1", "What?", ("ans",), evidence=(("wikipedia", "page.txt"),))
    context, truncated = qa_benchmark._evidence_prefix(question, evidence_root, 1024)
    assert not truncated
    assert "Evidence text \ufffd\ufffd continues." == context

    traversal = Question("q2", "What?", ("ans",), evidence=(("wikipedia", "../outside.txt"),))
    with pytest.raises(ValueError, match="outside"):
        qa_benchmark._evidence_prefix(traversal, evidence_root, 1024)


def test_triviaqa_rejects_duplicate_question_ids(tmp_path):
    wiki_dup = tmp_path / "wiki_dup.json"
    wiki_dup.write_text(json.dumps({
        "Domain": "Wikipedia",
        "Data": [
            {"QuestionId": "q1", "Question": "First?", "Answer": {"NormalizedAliases": ["a"]}},
            {"QuestionId": "q1", "Question": "Second?", "Answer": {"NormalizedAliases": ["b"]}},
        ],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate question IDs"):
        load_questions(wiki_dup, "triviaqa")

    web_dup = tmp_path / "web_dup.json"
    web_dup.write_text(json.dumps({
        "Domain": "Web",
        "Data": [
            {
                "QuestionId": "q1",
                "Question": "First?",
                "Answer": {"NormalizedAliases": ["a"]},
                "EntityPages": [{"Filename": "doc.txt"}],
                "SearchResults": [{"Filename": "doc.txt"}],
            },
        ],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate question IDs"):
        load_questions(web_dup, "triviaqa")


def test_qa_generate_predictions_early_stop_and_utf8_flush(monkeypatch):
    tokenizer = ByteTokenizer()
    model = FP64MoETransformer(ModelConfig(
        hidden_dim=8, num_heads=2, num_kv_heads=1, max_seq_len=256, num_layers=1,
        moe=None, dense_intermediate_dim=16,
    ))
    pulled_tokens = 0
    closed = False

    def fake_stream(model, tokens, *, max_new_tokens, eos_token_id):
        nonlocal pulled_tokens, closed
        del model, tokens, max_new_tokens, eos_token_id
        # Leading whitespace/newlines must not stop early before answer content arrives.
        seq = tokenizer.encode(" \n  Blue sky\nShouldNotBePulled", add_bos=False)
        try:
            for idx, tid in enumerate(seq):
                pulled_tokens += 1
                yield SpeculativeChunk(
                    token_ids=[tid],
                    is_finished=(idx + 1 == len(seq)),
                    stats=SpeculativeStats(),
                )
        finally:
            closed = True

    monkeypatch.setattr(qa_benchmark, "autoregressive_stream", fake_stream)
    questions = [Question("q1", "Sky?", ("blue sky",), dialogue="d", context="Blue sky.")]
    preds, _ = qa_benchmark.generate_predictions(questions, model, max_new_tokens=64)
    assert preds["q1"].text == "Blue sky"
    assert closed is True
    # Stopped right after " \n  Blue sky\n" (13 bytes) without pulling "ShouldNotBePulled".
    assert pulled_tokens == len(b" \n  Blue sky\n")

    # Incomplete trailing UTF-8 sequence at max_new_tokens flushes U+FFFD via final=True.
    def truncated_utf8_stream(model, tokens, *, max_new_tokens, eos_token_id):
        del model, tokens, max_new_tokens, eos_token_id
        yield SpeculativeChunk(token_ids=[4 + ord("a")], is_finished=False, stats=SpeculativeStats())
        yield SpeculativeChunk(token_ids=[4 + 0xE2], is_finished=True, stats=SpeculativeStats())

    monkeypatch.setattr(qa_benchmark, "autoregressive_stream", truncated_utf8_stream)
    preds_utf8, _ = qa_benchmark.generate_predictions(questions, model, max_new_tokens=2)
    assert preds_utf8["q1"].text == "a\ufffd"


def test_qa_generate_predictions_matches_full_autoregressive_generation():
    model = FP64MoETransformer(ModelConfig(
        vocab_size=260, hidden_dim=16, num_heads=2, num_kv_heads=1,
        max_seq_len=128, num_layers=1, moe=None, dense_intermediate_dim=32,
        seed=7,
    ))
    tok = ByteTokenizer(vocab_size=260)
    questions = [
        Question("q1", "What color?", ("blue",), dialogue="d", context="The sky is blue."),
        Question("q2", "And grass?", ("green",), dialogue="d", context="The sky is blue."),
    ]
    preds, _ = qa_benchmark.generate_predictions(questions, model, max_new_tokens=16)

    # Compare against un-short-circuited autoregressive_generate + partition logic.
    history: list[str] = []
    for q in questions:
        prompt, _ = qa_benchmark._build_prompt(q, history, 128 - 16 - 1, None)
        prompt_ids = tok.encode(prompt)
        full_tokens, _ = autoregressive_generate(
            model, prompt_ids, max_new_tokens=16, eos_token_id=tok.eos_token_id,
        )
        expected = tok.decoder(prompt_ids)(full_tokens, final=True).strip().partition("\n")[0].strip()
        assert preds[q.id].text == expected
        history.append(f"\n\nQuestion: {q.text}\nAnswer: {expected}")


def test_ita2_qa_prompt_budget_handles_multisymbol_nfkd_without_overflow(monkeypatch):
    tokenizer = ITA2Tokenizer()
    model = FP64MoETransformer(ModelConfig(
        tokenizer="ita2", vocab_size=36, hidden_dim=8, num_heads=2, num_kv_heads=1,
        max_seq_len=1600, num_layers=1, moe=None, dense_intermediate_dim=16,
    ))
    seen_prompts: list[list[int]] = []

    def fake_stream(model, tokens, *, max_new_tokens, eos_token_id):
        seen_prompts.append(list(tokens))
        assert len(tokens) + max_new_tokens <= model.config.max_seq_len
        yield SpeculativeChunk(
            token_ids=tokenizer.encode("OK", add_bos=False),
            is_finished=True,
            stats=SpeculativeStats(),
        )

    monkeypatch.setattr(qa_benchmark, "autoregressive_stream", fake_stream)
    questions = [
        # "㏘" is 3 UTF-8 bytes but expands via NFKD to "P.M." (7 ITA2 tokens with shifts),
        # overflowing max_seq_len despite the conservative byte budget.
        Question("q_ctx", "When?", ("P.M.",), dialogue="d", context="㏘" * 300),
    ]
    preds, truncated = qa_benchmark.generate_predictions(questions, model, max_new_tokens=32)
    assert truncated == 1
    assert set(preds) == {"q_ctx"}
    assert len(seen_prompts) == 1
    assert len(seen_prompts[0]) + 32 <= 1600
    # q_ctx preserved the Question/Answer suffix while trimming context.
    assert "QUESTION: WHEN?\nANSWER:" in tokenizer.decode(seen_prompts[0])

    # An oversized question whose header+tail alone exceeds max_prompt_tokens must raise ValueError
    # rather than silently slicing off Question:/Answer:.
    too_long_q = [Question("q_text", "㏘" * 230, ("P.M.",), dialogue="e", context="")]
    with pytest.raises(ValueError, match="does not fit"):
        qa_benchmark.generate_predictions(too_long_q, model, max_new_tokens=32)


def test_ita2_prompt_budget_accepts_fitting_prompt_and_empty_predictions(tmp_path, monkeypatch):
    tokenizer = ITA2Tokenizer()
    # max_prompt_tokens = 160 - 32 = 128. Old `budget //= 2` rejected > 63 UTF-8 bytes even when
    # header+tail fit comfortably in 128 ITA2 tokens.
    model = FP64MoETransformer(ModelConfig(
        tokenizer="ita2", vocab_size=36, hidden_dim=8, num_heads=2, num_kv_heads=1,
        max_seq_len=160, num_layers=1, moe=None, dense_intermediate_dim=16,
    ))
    seen_prompts: list[list[int]] = []

    def fake_stream(model, tokens, *, max_new_tokens, eos_token_id):
        seen_prompts.append(list(tokens))
        assert len(tokens) + max_new_tokens <= model.config.max_seq_len
        yield SpeculativeChunk(
            token_ids=tokenizer.encode("OK", add_bos=False),
            is_finished=True,
            stats=SpeculativeStats(),
        )

    monkeypatch.setattr(qa_benchmark, "autoregressive_stream", fake_stream)
    q = Question("q_fit", "WHAT TIME IS IT IN LONDON?", ("NOON",), dialogue="d", context="PASSAGE")
    preds, _ = qa_benchmark.generate_predictions([q], model, max_new_tokens=32)
    assert set(preds) == {"q_fit"}
    assert "QUESTION: WHAT TIME IS IT IN LONDON?\nANSWER:" in tokenizer.decode(seen_prompts[0])

    # Empty and whitespace-only prediction files fail consistently across benchmarks.
    empty_file = tmp_path / "empty.json"
    empty_file.write_text("   \n", encoding="utf-8")
    for bench in ("triviaqa", "quac"):
        with pytest.raises(ValueError, match="empty"):
            load_predictions(empty_file, bench)


def test_evidence_prefix_multifile_byte_budget_and_utf8_cut(tmp_path):
    wiki = tmp_path / "wikipedia"
    wiki.mkdir()
    # Multi-byte UTF-8 "é" (2 bytes) placed right at the byte boundary.
    (wiki / "a.txt").write_bytes("abcdé".encode("utf-8"))
    (wiki / "b.txt").write_bytes("fghij".encode("utf-8"))

    q_cut = Question("q1", "Q?", ("a",), evidence=(("wikipedia", "a.txt"), ("wikipedia", "b.txt")))
    ctx_cut, trunc_cut = qa_benchmark._evidence_prefix(q_cut, tmp_path, 5)
    assert trunc_cut is True
    assert ctx_cut == "abcd"
    assert "\ufffd" not in ctx_cut

    # Two files fitting cleanly with "\n\n" separator tracked via used_bytes.
    ctx_both, trunc_both = qa_benchmark._evidence_prefix(q_cut, tmp_path, 13)
    assert trunc_both is False
    assert ctx_both == "abcdé\n\nfghij"

    # Truncated mid-second file.
    ctx_partial, trunc_partial = qa_benchmark._evidence_prefix(q_cut, tmp_path, 10)
    assert trunc_partial is True
    assert ctx_partial == "abcdé\n\nfg"
