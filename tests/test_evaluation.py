"""Exercise evaluation calculations without an Ollama service."""

import json
from io import BytesIO
from pathlib import Path

import pytest

from rag_lab.evaluation import (
    Evidence, GroundTruth, Judgment, OllamaJudge, Question, load_questions,
    resolve_ground_truth, score_retrieval,
)
from rag_lab.generation import AnswerResult, GenerationError
from rag_lab.ingest import Chunk
from rag_lab.retrieval import SearchResult

ROOT = Path(__file__).resolve().parents[1]


def hit(document: str, chunk: str, text: str = "A passage.") -> SearchResult:
    return SearchResult(Chunk(
        document, "rfc6749.html", "https://www.rfc-editor.org/rfc/rfc6749.html",
        None, chunk, text,
    ), 0.5)


def test_retrieval_uses_chunk_positions_and_unique_relevant_documents():
    result = AnswerResult("Answer", (hit("other", "x"), hit("a", "a1"),
                                     hit("a", "a2"), hit("b", "b1")))
    truth = GroundTruth(("a", "b"), (("a1", "a2"), ("b1",)))
    metric = score_retrieval(result, truth, 3)
    assert metric.hit == 1
    assert metric.recall == 0.5
    assert metric.reciprocal_rank == 0.5
    assert metric.evidence_hit == 1
    assert metric.evidence_recall == 0.5
    assert score_retrieval(result, truth, 4).recall == 1


def test_correct_document_can_miss_evidence():
    result = AnswerResult("Answer", (hit("a", "wrong-chunk"),))
    metric = score_retrieval(result, GroundTruth(("a",), (("a1",),)), 5)
    assert metric.hit == 1
    assert metric.evidence_hit == 0


def test_unanswerable_has_no_retrieval_score():
    result = AnswerResult("Abstain", (hit("other", "x"),))
    assert score_retrieval(result, GroundTruth((), ()), 5) is None


def test_ground_truth_resolves_only_matching_chunks():
    question = Question("q1", "terminology", "What?", "The reference.",
                        (Evidence(6749, "expected phrase"),))
    chunks = [hit("a", "c1", "An EXPECTED\n  phrase.").chunk, hit("a", "c2").chunk]
    truth = resolve_ground_truth([question], chunks)["q1"]
    assert truth == GroundTruth(("a",), (("c1",),))
    with pytest.raises(ValueError, match="no chunk contains"):
        resolve_ground_truth([question], chunks[1:])


def test_question_bank_is_balanced_and_labelled():
    questions = load_questions(ROOT / "data/evaluation_questions.jsonl")
    assert len(questions) == 40
    assert sum(q.answerable for q in questions) == 32
    assert {q.category for q in questions} == {
        "factual", "terminology", "multi_document", "unanswerable", "ambiguous",
    }


def test_malformed_question_labels(tmp_path: Path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id":"q1","category":"factual","question":"What?",'
                    '"expected":"Answer","evidence":[]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1:"):
        load_questions(path)


def test_judge_receives_reference_and_context(monkeypatch: pytest.MonkeyPatch):
    def respond(request, timeout):
        assert request.full_url == "http://localhost:11434/api/chat"
        assert timeout == 20
        body = json.loads(request.data)
        assert body["model"] == "judge-model"
        assert body["format"]["required"] == ["faithful", "relevant", "citations_correct"]
        assert json.loads(body["messages"][1]["content"]) == {
            "question": "What?", "reference": "Abstain.", "answer": "An answer [S1]",
            "passages": {"S1": "A passage."},
        }
        labels = {"faithful": True, "relevant": True, "citations_correct": False}
        message = {"done": True, "message": {"content": json.dumps(labels)}}
        return BytesIO(json.dumps(message).encode())

    monkeypatch.setattr("rag_lab.evaluation.urlopen", respond)
    result = AnswerResult("An answer [S1]", (hit("a", "c"),), status="answered")
    question = Question("q1", "unanswerable", "What?", "Abstain.", ())
    assert OllamaJudge("judge-model", "http://localhost:11434", 20).score(
        question, result,
    ) == Judgment(True, False, False)


def test_invalid_judge_response_reports_error(monkeypatch: pytest.MonkeyPatch):
    def respond(request, timeout):
        return BytesIO(b'{"done":true,"message":{"content":"bad labels"}}')

    monkeypatch.setattr("rag_lab.evaluation.urlopen", respond)
    question = Question("q3", "ambiguous", "Which?", "Abstain.", ())
    with pytest.raises(GenerationError, match="failed for q3"):
        OllamaJudge("judge-model", "http://localhost:11434", 20).score(
            question, AnswerResult("One.", (), status="answered"),
        )


def test_aggregation_reports_distinct_denominators():
    from experiments.run_experiments import EXPERIMENTS, summarize

    rows = [
        {"retrieval": {"hit": 1, "recall": 1, "reciprocal_rank": 0.5,
                       "evidence_hit": 1, "evidence_recall": 1},
         "judgment": {"faithful": True, "relevant": False, "citations_correct": True},
         "status": "answered", "answerable": True, "abstention_reason": None},
        {"retrieval": None, "judgment": None, "status": "abstained",
         "answerable": False, "abstention_reason": "invalid_model_output"},
        {"retrieval": None, "judgment": None, "status": "abstained",
         "answerable": False, "abstention_reason": "insufficient_evidence"},
    ]
    report = summarize(EXPERIMENTS[0], rows, 5)
    assert report["retrieval_questions"] == report["judged_answers"] == 1
    assert report["faithfulness"] == 1
    assert report["answer_relevance"] == 0
    assert report["correct_abstention_rate"] == 0.5
    assert report["invalid_outputs"] == 1
