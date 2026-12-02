"""Local QuAC and TriviaQA evaluation for FP64 checkpoints and saved predictions."""

from __future__ import annotations

import codecs
import json
import re
import string
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .model import FP64MoETransformer
from .speculative import autoregressive_stream
from .tokenizer import create_tokenizer

Benchmark = Literal["quac", "triviaqa"]
_CANNOT_ANSWER = "CANNOTANSWER"
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_QUAC_PUNCTUATION = str.maketrans("", "", string.punctuation)
_TRIVIA_PUNCTUATION = str.maketrans(dict.fromkeys(string.punctuation + "‘’´", " "))


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    references: tuple[str, ...]
    dialogue: str | None = None
    context: str = ""
    evidence: tuple[tuple[str, str], ...] = ()
    yesno: str | None = None
    followup: str | None = None


@dataclass(frozen=True)
class Prediction:
    text: str
    yesno: str | None = None
    followup: str | None = None


def _quac_questions(data: dict) -> list[Question]:
    questions = []
    for article in data["data"]:
        for dialogue in article["paragraphs"]:
            for turn in dialogue["qas"]:
                references = tuple(answer["text"] for answer in turn["answers"])
                # QuAC resolves ties in favor of unanswerable and discards
                # minority no-answer annotations for answerable questions.
                no_answer = references.count(_CANNOT_ANSWER)
                if references and 2 * no_answer >= len(references):
                    references = (_CANNOT_ANSWER,)
                else:
                    references = tuple(ref for ref in references if ref != _CANNOT_ANSWER)
                questions.append(Question(
                    turn["id"], turn["question"], references,
                    dialogue=dialogue["id"], context=dialogue["context"],
                    yesno=turn.get("yesno"), followup=turn.get("followup"),
                ))
    return questions


def _trivia_questions(data: dict) -> list[Question]:
    questions = []
    web = data.get("Domain") == "Web"
    verified = data.get("VerifiedEval", False)
    for item in data["Data"]:
        if verified and not item.get("QuestionPartOfVerifiedEval", False):
            continue
        question_id = item["QuestionId"]
        answer = item["Answer"]
        references = tuple(answer["NormalizedAliases"] + answer.get("HumanAnswers", []))
        documents = tuple(
            (directory, page["Filename"])
            for field, directory in (("EntityPages", "wikipedia"), ("SearchResults", "web"))
            for page in item.get(field, [])
            if not (web and verified) or page.get("DocPartOfVerifiedEval", False)
        )
        # The official Web scorer operates on question/document pairs.
        # Keep duplicates in the list so load_questions rejects duplicate IDs explicitly.
        if web:
            for directory, filename in documents:
                key = f"{question_id}--{filename}"
                questions.append(Question(key, item["Question"], references, evidence=((directory, filename),)))
        else:
            questions.append(Question(question_id, item["Question"], references, evidence=documents))
    return questions


def load_questions(path: Path, benchmark: Benchmark, limit: int | None = None) -> list[Question]:
    """Read a labeled release JSON. A QuAC limit selects whole dialogues."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        questions = _quac_questions(data) if benchmark == "quac" else _trivia_questions(data)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{path} is not a labeled {benchmark} dataset: {exc}") from exc
    ids = {question.id for question in questions}
    if len(ids) != len(questions):
        raise ValueError(f"{path} contains duplicate question IDs")
    if not questions or any(not question.references for question in questions):
        raise ValueError(f"{path} must contain questions with reference answers")
    if limit is None:
        return questions
    if benchmark == "triviaqa":
        return questions[:limit]
    selected_dialogues = set(list(dict.fromkeys(question.dialogue for question in questions))[:limit])
    return [question for question in questions if question.dialogue in selected_dialogues]


def load_predictions(path: Path, benchmark: Benchmark) -> dict[str, Prediction]:
    """Read a JSON answer map or official QuAC dialogue JSONL."""
    content = path.read_text(encoding="utf-8")
    if not content.strip():
        raise ValueError(f"{path} is empty")
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        if benchmark != "quac":
            raise
        data = [json.loads(line) for line in content.splitlines() if line.strip()]
    if isinstance(data, dict):
        if benchmark == "quac" and isinstance(data.get("qid"), list):
            data = [data]
        elif all(isinstance(answer, str) for answer in data.values()):
            return {key: Prediction(answer) for key, answer in data.items()}
    if benchmark != "quac" or not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON object mapping IDs to answer strings")

    predictions = {}
    for record in data:
        if not isinstance(record, dict):
            raise ValueError(f"{path} contains an invalid QuAC prediction record")
        ids = record.get("qid")
        spans = record.get("best_span_str")
        if not isinstance(ids, list) or not isinstance(spans, list) or len(ids) != len(spans):
            raise ValueError(f"{path} must have one best_span_str per qid")
        yesno = record.get("yesno", [])
        followup = record.get("followup", [])
        if not isinstance(yesno, list) or not isinstance(followup, list):
            raise ValueError(f"{path} must use arrays for yesno and followup labels")
        # The upstream sample can include extra label entries after the last ID.
        for index, (key, span) in enumerate(zip(ids, spans)):
            if not isinstance(key, str) or not isinstance(span, str) or key in predictions:
                raise ValueError(f"{path} contains an invalid or duplicate QuAC prediction")
            predictions[key] = Prediction(
                span,
                yesno[index] if index < len(yesno) else None,
                followup[index] if index < len(followup) else None,
            )
    return predictions


def _normalize(answer: str, punctuation: dict[int, str | None]) -> str:
    return " ".join(_ARTICLES.sub(" ", answer.lower().translate(punctuation)).split())


def _token_f1(predicted: str, reference: str) -> float:
    left, right = predicted.split(), reference.split()
    # Agree on 1.0 when both normalized strings normalize to zero tokens (e.g. articles/punctuation only).
    if not left and not right:
        return 1.0
    shared = sum((Counter(left) & Counter(right)).values())
    if not shared:
        return 0.0
    precision = shared / len(left)
    recall = shared / len(right)
    return 2.0 * precision * recall / (precision + recall)


def _percentage(total: float, count: int) -> float | None:
    return 100.0 * total / count if count else None


def _score_triviaqa(questions: list[Question], predictions: dict[str, Prediction]) -> dict:
    exact = 0
    f1 = 0.0
    for question in questions:
        prediction = predictions.get(question.id)
        if prediction is None:
            continue
        answer = _normalize(prediction.text, _TRIVIA_PUNCTUATION)
        refs = [_normalize(ref, _TRIVIA_PUNCTUATION) for ref in question.references]
        is_exact = answer in refs
        exact += is_exact
        # Skip token F1 when an exact normalized match already guarantees F1 == 1.0.
        f1 += 1.0 if is_exact else max(_token_f1(answer, ref) for ref in refs)
    return {"exact_match": _percentage(exact, len(questions)), "f1": _percentage(f1, len(questions))}


def _quac_scores(question: Question, prediction: Prediction | None) -> tuple[float, float]:
    """Return model F1 and leave-one-reference-out human agreement."""
    if question.references == (_CANNOT_ANSWER,):
        return float(prediction is not None and prediction.text == _CANNOT_ANSWER), 1.0
    refs = [_normalize(ref, _QUAC_PUNCTUATION) for ref in question.references]
    model_scores = [0.0] * len(refs)
    if prediction is not None:
        answer = _normalize(prediction.text, _QUAC_PUNCTUATION)
        model_scores = [1.0 if answer == ref else _token_f1(answer, ref) for ref in refs]
    if len(refs) == 1:
        return model_scores[0], 1.0
    # Score the model against the best remaining reference in each fold.
    model = sum(max(model_scores[:i] + model_scores[i + 1:]) for i in range(len(refs)))
    # Exploit _token_f1 symmetry so each reference pair is scored once.
    best_other = [0.0] * len(refs)
    for i in range(len(refs)):
        for j in range(i + 1, len(refs)):
            score = 1.0 if refs[i] == refs[j] else _token_f1(refs[i], refs[j])
            if score > best_other[i]:
                best_other[i] = score
            if score > best_other[j]:
                best_other[j] = score
    return model / len(refs), sum(best_other) / len(refs)


def _score_quac(questions: list[Question], predictions: dict[str, Prediction]) -> dict:
    dialogues = dict.fromkeys((question.dialogue for question in questions), True)
    f1 = unfiltered = 0.0
    count = heqq = unanswerable = correct_no_answer = 0
    label_count: Counter[str] = Counter()
    label_correct: Counter[str] = Counter()
    labels_supplied = set()
    for question in questions:
        prediction = predictions.get(question.id)
        for label in ("yesno", "followup"):
            if getattr(prediction, label, None) is not None:
                labels_supplied.add(label)
        model, human = _quac_scores(question, prediction)
        unfiltered += model
        # Match QuAC's validation filter. Missing predictions contribute zero
        # even on excluded turns, as in the released scorer.
        if human < 0.4 and prediction is not None:
            continue
        count += 1
        f1 += model
        passed = prediction is not None and model >= human
        heqq += passed
        dialogues[question.dialogue] &= passed
        if question.references == (_CANNOT_ANSWER,):
            unanswerable += 1
            correct_no_answer += int(model)
        for label in ("yesno", "followup"):
            reference = getattr(question, label)
            if reference is None:
                continue
            label_count[label] += 1
            label_correct[label] += getattr(prediction, label, None) == reference

    return {
        "f1": _percentage(f1, count),
        "unfiltered_f1": _percentage(unfiltered, len(questions)),
        "heqq": _percentage(heqq, count),
        "heqd": _percentage(sum(dialogues.values()), len(dialogues)),
        "unanswerable_accuracy": _percentage(correct_no_answer, unanswerable),
        "yesno_accuracy": _percentage(label_correct["yesno"], label_count["yesno"])
        if "yesno" in labels_supplied else None,
        "followup_accuracy": _percentage(label_correct["followup"], label_count["followup"])
        if "followup" in labels_supplied else None,
        "scored_questions": count,
        "dialogues": len(dialogues),
    }


def score_predictions(
    benchmark: Benchmark, questions: list[Question], predictions: dict[str, Prediction],
) -> dict:
    """Score the selected split and report prediction coverage."""
    ids = {question.id for question in questions}
    scorer = _score_quac if benchmark == "quac" else _score_triviaqa
    return {
        "benchmark": benchmark,
        "questions": len(questions),
        "predicted_questions": len(ids & predictions.keys()),
        "missing_predictions": len(ids - predictions.keys()),
        **scorer(questions, predictions),
    }


def _evidence_prefix(question: Question, root: Path, byte_budget: int) -> tuple[str, bool]:
    parts: list[str] = []
    used_bytes = 0
    for directory, filename in question.evidence:
        separator = "\n\n" if parts else ""
        sep_bytes = len(separator)
        remaining = byte_budget - used_bytes - sep_bytes
        if remaining <= 0:
            return "".join(parts), True
        # Resolve the directory too so symlinked evidence subdirectories pass containment checks.
        folder = (root / directory).resolve()
        path = (folder / filename).resolve()
        # Filenames come from the dataset and must stay inside the evidence tree.
        if not path.is_relative_to(folder):
            raise ValueError(f"TriviaQA evidence path is outside {folder}: {filename}")
        with path.open("rb") as handle:
            raw = handle.read(remaining + 1)
        truncated = len(raw) > remaining
        chunk = raw[:remaining]
        # Use final=not truncated so a multi-byte UTF-8 sequence split at remaining is
        # omitted cleanly instead of emitting a spurious U+FFFD replacement character.
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        piece = dec.decode(chunk, final=not truncated)
        piece_bytes = piece.encode("utf-8")
        if len(piece_bytes) > remaining:
            # Invalid bytes expanded to 3-byte U+FFFD can exceed the remaining byte budget.
            piece = piece_bytes[:remaining].decode("utf-8", errors="ignore")
            piece_bytes = piece.encode("utf-8")
            truncated = True
        if separator:
            parts.append(separator)
            used_bytes += sep_bytes
        parts.append(piece)
        used_bytes += len(piece_bytes)
        if truncated:
            return "".join(parts), True
    return "".join(parts), False


def _prompt_parts(question: Question, evidence_dir: Path | None) -> tuple[str, str]:
    if question.dialogue is not None:
        header = "Copy an answer from the passage, or reply CANNOTANSWER.\nPassage: "
    elif evidence_dir is not None:
        header = "Answer the trivia question using the evidence.\nEvidence: "
    else:
        header = "Answer the trivia question with a short answer."
    tail = f"\n\nQuestion: {question.text}\nAnswer:"
    return header, tail


def _build_prompt(
    question: Question,
    history: list[str],
    byte_budget: int,
    evidence_dir: Path | None,
) -> tuple[str, bool]:
    header, tail = _prompt_parts(question, evidence_dir)
    remaining = byte_budget - len((header + tail).encode("utf-8"))
    if remaining < 0:
        raise ValueError(f"Question {question.id} does not fit with the requested answer budget")

    # Keep recent complete turns while reserving passage space. History always
    # contains model outputs, so reference answers never enter the prompt.
    history_budget = remaining // 2
    recent = []
    for turn in reversed(history):
        turn_bytes = len(turn.encode("utf-8"))
        if turn_bytes > history_budget:
            break
        history_budget -= turn_bytes
        remaining -= turn_bytes
        recent.append(turn)

    if evidence_dir is not None:
        context, truncated = _evidence_prefix(question, evidence_dir, remaining)
    else:
        # QuAC appends the sentinel to the original passage. The instruction
        # already tells the model how to abstain.
        data = question.context.rstrip().removesuffix(_CANNOT_ANSWER).rstrip().encode("utf-8")
        context = data[:remaining].decode("utf-8", errors="ignore")
        truncated = len(data) > remaining
    return header + context + "".join(reversed(recent)) + tail, truncated or len(recent) < len(history)


def generate_predictions(
    questions: list[Question],
    model: FP64MoETransformer,
    max_new_tokens: int = 64,
    evidence_dir: Path | None = None,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, Prediction], int]:
    """Run greedy FP64 generation and count prompts with truncated input."""
    if model.config.tokenizer == "toki-pona":
        raise ValueError("QuAC and TriviaQA generation require a tokenizer that supports the benchmark prompts.")
    max_prompt_tokens = model.config.max_seq_len - max_new_tokens
    is_ita2 = model.config.tokenizer == "ita2"
    budget = max_prompt_tokens - 1
    if max_new_tokens < 1 or budget < 1:
        raise ValueError("max-answer-tokens must be positive and leave room for the prompt")
    if evidence_dir is not None:
        evidence_dir = evidence_dir.resolve()
        if not evidence_dir.is_dir():
            raise ValueError(f"TriviaQA evidence directory does not exist: {evidence_dir}")
    tokenizer = create_tokenizer(model.config.tokenizer, model.config.vocab_size)
    predictions = {}
    truncated_prompts = 0
    previous_dialogue = None
    history: list[str] = []

    for index, question in enumerate(questions, start=1):
        if question.dialogue != previous_dialogue:
            history.clear()
            previous_dialogue = question.dialogue
        question_budget = budget
        header, tail = _prompt_parts(question, evidence_dir)
        if is_ita2:
            # Check actual ITA2 token count of header+tail so fitting prompts are not
            # falsely rejected by a 2x byte estimate, and overflowing questions fail
            # explicitly instead of slicing off Question:/Answer:.
            base_ids = tokenizer.encode(header + tail)
            if len(base_ids) > max_prompt_tokens:
                raise ValueError(f"Question {question.id} does not fit with the requested answer budget")
            question_budget = len((header + tail).encode("utf-8")) + (max_prompt_tokens - len(base_ids)) // 2
        prompt, truncated = _build_prompt(question, history, question_budget, evidence_dir)
        prompt_ids = tokenizer.encode(prompt)
        if len(prompt_ids) > max_prompt_tokens:
            # Multi-symbol NFKD expansions in ITA2 (e.g. "㏘" -> "P.M.") can exceed
            # the conservative byte estimate; binary-search middle while keeping header/tail intact.
            truncated = True
            middle = prompt[len(header):len(prompt) - len(tail)]
            if middle:
                lo, hi = 0, len(middle)
                best_ids = base_ids if is_ita2 else tokenizer.encode(header + tail)
                while lo <= hi:
                    mid = (lo + hi) // 2
                    cand_ids = tokenizer.encode(header + middle[:mid] + tail)
                    if len(cand_ids) <= max_prompt_tokens:
                        best_ids = cand_ids
                        lo = mid + 1
                    else:
                        hi = mid - 1
                prompt_ids = best_ids
            else:
                raise ValueError(f"Question {question.id} does not fit with the requested answer budget")
        truncated_prompts += truncated
        decode_chunk = tokenizer.decoder(prompt_ids)
        parts: list[str] = []
        has_content = False
        flushed = False
        # Stream tokens and stop early once non-whitespace text is followed by a newline.
        with closing(
            autoregressive_stream(
                model,
                prompt_ids,
                max_new_tokens=max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
            )
        ) as stream:
            for chunk in stream:
                flushed = chunk.is_finished
                piece = decode_chunk(chunk.token_ids, final=chunk.is_finished)
                if piece:
                    parts.append(piece)
                    if not has_content:
                        stripped = piece.lstrip()
                        if stripped:
                            has_content = True
                            if "\n" in stripped:
                                break
                    elif "\n" in piece:
                        break
        if not flushed:
            tail = decode_chunk([], final=True)
            if tail:
                parts.append(tail)
        # Both protocols expect one short answer. Stop at the first nonempty
        # line of the completion to exclude any subsequent generated turns.
        answer = "".join(parts).strip().partition("\n")[0].strip()
        predictions[question.id] = Prediction(answer)
        if question.dialogue is not None:
            history.append(f"\n\nQuestion: {question.text}\nAnswer: {answer}")
        if progress is not None:
            progress(index, len(questions))

    return predictions, truncated_prompts


def evaluate_benchmark(
    benchmark: Benchmark,
    data: Path,
    *,
    prediction_file: Path | None = None,
    checkpoint: Path | None = None,
    limit: int | None = None,
    max_answer_tokens: int = 64,
    evidence_dir: Path | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[dict, dict[str, str] | None]:
    """Return the shared CLI and Studio report, plus any generated answers."""
    if (prediction_file is None) == (checkpoint is None):
        raise ValueError("Choose either a prediction file or a checkpoint.")
    if evidence_dir is not None and (benchmark != "triviaqa" or checkpoint is None):
        raise ValueError("Evidence files apply to TriviaQA checkpoint runs.")
    questions = load_questions(data, benchmark, limit)
    if progress is not None:
        progress(0, len(questions))
    answers = None
    if prediction_file is not None:
        predictions = load_predictions(prediction_file, benchmark)
        run = {"mode": "predictions", "predictions": str(prediction_file)}
    else:
        assert checkpoint is not None
        model = FP64MoETransformer.load_checkpoint(checkpoint)
        if progress is not None:
            progress(0, len(questions))
        predictions, truncated = generate_predictions(
            questions, model, max_answer_tokens, evidence_dir, progress=progress,
        )
        run = {
            "mode": "checkpoint",
            "checkpoint": str(checkpoint),
            "max_answer_tokens": max_answer_tokens,
            "truncated_prompts": truncated,
            "evidence_dir": str(evidence_dir) if evidence_dir else None,
        }
        answers = {key: pred.text for key, pred in predictions.items()}
    scores = score_predictions(benchmark, questions, predictions)
    return {**scores, "data": str(data), "limit": limit, **run}, answers
