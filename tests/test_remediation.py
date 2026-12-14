"""Regression checks for evidence gating and independent judge requests."""

from io import BytesIO
import json
from types import SimpleNamespace

import pytest

from rag_lab.evaluation import Question
from rag_lab.generation import (
    AnswerResult, GenerationError, OllamaChat, TruncatedCompletion, answer_with_evidence,
)
from rag_lab.ingest import Chunk
from rag_lab.remediation import RUBRICS, judge_dimension
from rag_lab.retrieval import SearchResult

HIT = SearchResult(Chunk("doc", "test.pdf", "https://example.org/test", 2, "chunk",
                         "A green lamp indicates readiness. A red lamp indicates an error."), 0.4)
QUESTION = Question("x", "factual", "Which lamp indicates readiness?", "The green lamp.", ())


def fake(response):
    return SimpleNamespace(structured=lambda *args, **kwargs: json.dumps(response))


@pytest.mark.parametrize(("question", "decision", "expected"), [
    ("Which lamp indicates readiness?", "supported", None),
    ("How many lamps are in storage?", "insufficient", "insufficient_evidence"),
    ("Which lamp?", "ambiguous", "ambiguous_question"),
    ("What is the current temperature of the room?", "insufficient", "insufficient_evidence"),
])
def test_evidence_decision(question, decision, expected):
    excerpts = [{"source_id": "S1", "quote": "A green lamp indicates readiness."}]
    if decision != "supported":
        excerpts = []
    result = answer_with_evidence(
        question, SimpleNamespace(search=lambda *a, **kw: [HIT]),
        fake({"decision": decision, "excerpts": excerpts}),
    )
    assert result.abstention_reason == expected
    if expected is None:
        assert result.answer == "A green lamp indicates readiness. [S1]"
        assert result.citations[0].page_number == 2
        assert result.citations[0].chunk_id == "chunk"
    else:
        assert result.citations == ()


@pytest.mark.parametrize(("source", "quote"), [
    ("S1", "There are ten spare lamps."),
    ("S6", "A green lamp indicates readiness."),
    ("S1", ""),
])
def test_invented_evidence_and_missing_ids_fail_validation(source, quote):
    reply = fake({"decision": "supported", "excerpts": [{"source_id": source, "quote": quote}]})
    result = answer_with_evidence(
        "Which lamp indicates readiness?", SimpleNamespace(search=lambda *a, **kw: [HIT]), reply,
    )
    assert result.abstention_reason == "invalid_model_output"
    assert result.citations == ()


def test_length_limit_never_displays_partial_json(monkeypatch):
    def respond(request, timeout):
        assert json.loads(request.data)["options"]["num_predict"] == 42
        return BytesIO(b'{"done":true,"done_reason":"length","message":{"content":"partial"}}')

    monkeypatch.setattr("rag_lab.generation.urlopen", respond)
    with pytest.raises(TruncatedCompletion):
        OllamaChat().structured("system", "question", {}, max_tokens=42)
    result = answer_with_evidence("Which lamp?", SimpleNamespace(search=lambda *a, **kw: [HIT]),
                                  OllamaChat(), max_tokens=42)
    assert result.abstention_reason == "truncated_output"


@pytest.mark.parametrize(("answer", "labels"), [
    ("A green lamp indicates readiness. [S1]", (True, True, True)),
    ("A red lamp indicates an error. [S1]", (True, False, True)),
    ("A green lamp indicates readiness and the lamp costs ten dollars. [S1]", (False, True, False)),
    ("A blue lamp indicates readiness. [S1]", (False, False, False)),
    ("A green lamp indicates readiness. [S2]", (True, True, False)),
])
def test_dimensions_are_independent(answer, labels):
    requests = []

    def complete(prompt, user, schema, **kwargs):
        requests.append((prompt, json.loads(user)))
        assert set(schema["required"]) == {"passed", "reason"}
        return json.dumps({"passed": labels[len(requests) - 1], "reason": "Fixture judgment"})

    result = AnswerResult(answer, (HIT,), status="answered")
    model = SimpleNamespace(structured=complete)
    assert tuple(judge_dimension(model, key, QUESTION, result)["passed"]
                 for key in RUBRICS) == labels
    assert len({prompt for prompt, _ in requests}) == 3
    assert "reference" not in requests[0][1]
    assert "passages" not in requests[1][1]
    if answer.endswith("[S2]"):
        assert requests[2][1]["passages"] == {}


@pytest.mark.parametrize("payload", [None, {}, {"passed": "true", "reason": "Invalid type"},
                                     {"passed": True, "reason": " "}])
def test_missing_or_malformed_judgments_report_an_error(payload):
    with pytest.raises(ValueError):
        judge_dimension(fake(payload), "faithfulness", QUESTION,
                        AnswerResult("An answer.", (HIT,), status="answered"))


def test_service_error_is_not_a_successful_judgment():
    def empty(*args, **kwargs):
        raise GenerationError("Missing response")

    with pytest.raises(GenerationError, match="Missing response"):
        judge_dimension(SimpleNamespace(structured=empty), "relevance", QUESTION,
                        AnswerResult("An answer.", (HIT,), status="answered"))


def test_summary_keeps_missing_judgments_and_abstention_denominators_explicit():
    from experiments.run_experiments import EXPERIMENTS
    from experiments.run_remediation import rates

    row = {"retrieval": None, "generation_error": None, "judgment": None,
           "answerable": True, "category": "factual"}
    rows = [
        dict(row, status="answered", abstention_reason=None, judgment={
            "faithfulness": {"passed": True}, "relevance": {"passed": False},
            "citations_correct": {"error": "Missing response"},
        }),
        dict(row, status="abstained", abstention_reason="truncated_output"),
        dict(row, status="abstained", abstention_reason="insufficient_evidence",
             category="unanswerable", answerable=False),
        dict(row, status="abstained", abstention_reason="invalid_model_output",
             category="ambiguous", answerable=False),
    ]
    summary = rates(EXPERIMENTS[0], rows)
    assert summary["judged_answers"] == 0
    assert summary["answers_with_failed_judgments"] == 1
    assert summary["faithfulness"] == 1
    assert summary["answer_relevance"] == 0
    assert summary["citation_correctness"] is None
    assert summary["citation_correctness_failed"] == 1
    assert summary["unanswerable_abstention_rate"] == 1
    assert summary["ambiguous_abstention_rate"] == 0
    assert summary["answerable_coverage"] == summary["false_abstention_rate"] == 0.5
