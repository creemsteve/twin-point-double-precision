from __future__ import annotations

import json

import pytest

from fp64_moe import FP64MoETransformer, ModelConfig
from fp64_moe import qa_benchmark
from fp64_moe.cli import main
from fp64_moe.qa_benchmark import Prediction, Question, load_predictions, load_questions, score_predictions
from fp64_moe.tokenizer import ByteTokenizer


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
        return tokenizer.encode("Predicted\nAnother turn", add_bos=False), None

    monkeypatch.setattr(qa_benchmark, "autoregressive_generate", complete)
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

    args = ["fp64-moe", "benchmark-qa", "triviaqa", "--data", str(data)]
    monkeypatch.setattr("sys.argv", args + [
        "--target-ckpt", str(checkpoint), "--max-answer-tokens", "1",
        "--evidence-dir", str(evidence.parent), "--save-predictions", str(output),
    ])
    main()
    run = json.loads(capsys.readouterr().out)
    assert run["exact_match"] == run["f1"] == 100.0
    assert run["truncated_prompts"] == 1
    assert json.loads(output.read_text(encoding="utf-8")) == {"q": "Y"}

    monkeypatch.setattr("sys.argv", args + ["--predictions", str(output)])
    main()
    saved = json.loads(capsys.readouterr().out)
    assert saved["predicted_questions"] == 1
    assert saved["f1"] == run["f1"]

    monkeypatch.setattr("sys.argv", args + ["--predictions", str(output), "--max-answer-tokens", "1"])
    with pytest.raises(SystemExit, match="2"):
        main()
