"""Test generation without requiring Ollama or an embedding model."""

import json
from io import BytesIO
from urllib.error import HTTPError, URLError

import pytest

from rag_lab.generation import ABSTENTION, GenerationError, OllamaChat, answer_question
from rag_lab.ingest import Chunk
from rag_lab.retrieval import SearchResult, Strategy

OAUTH = SearchResult(
    Chunk("oauth", "oauth.pdf", "https://example.org/oauth", 7, "grant",
          "The authorization grant can be an authorization code."),
    0.9,
)
PKCE = SearchResult(
    Chunk("pkce", "pkce.html", None, None, "verifier",
          "PKCE binds the authorization code to a code verifier."),
    0.8,
)


class StubRetriever:
    def __init__(self, *hits: SearchResult):
        self.hits = list(hits)
        self.calls = []

    def search(self, query: str, *, strategy: Strategy, top_k: int) -> list[SearchResult]:
        self.calls.append((query, strategy, top_k))
        return self.hits[:top_k]


class StubModel:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, json.loads(user_prompt)))
        return self.reply


def test_factual_answer_preserves_source_metadata():
    retriever = StubRetriever(OAUTH, PKCE)
    model = StubModel('{"claims":[{"text":"It can be an authorization code.",'
                      '"source_ids":["S1"]}]}')
    result = answer_question(" What can be an authorization grant? ", retriever, model,
                             strategy="dense", top_k=2)
    assert retriever.calls == [("What can be an authorization grant?", "dense", 2)]
    assert model.calls[0][1] == {
        "question": "What can be an authorization grant?",
        "passages": [{"source_id": "S1", "text": OAUTH.chunk.text},
                     {"source_id": "S2", "text": PKCE.chunk.text}],
    }
    assert "Do not invent facts" in model.calls[0][0]
    assert result.status == "answered"
    assert result.abstention_reason is None
    assert result.answer == "It can be an authorization code. [S1]"
    assert result.retrieved == (OAUTH, PKCE)
    (citation,) = result.citations
    assert citation.source_id == "S1"
    assert citation.document_id == "oauth"
    assert citation.document_name == "oauth.pdf"
    assert citation.chunk_id == "grant"
    assert citation.page_number == 7
    assert citation.source_url == "https://example.org/oauth"


def test_multi_document_answer_deduplicates_citations():
    model = StubModel(json.dumps({"claims": [
        {"text": "An authorization grant can be a code.", "source_ids": ["S1"]},
        {"text": "PKCE binds that code to a verifier.", "source_ids": ["S1", "S2", "S2"]},
    ]}))
    result = answer_question("How does PKCE relate to the authorization grant?",
                             StubRetriever(OAUTH, PKCE), model)
    assert result.answer == ("An authorization grant can be a code. [S1]\n\n"
                             "PKCE binds that code to a verifier. [S1][S2]")
    assert [citation.chunk_id for citation in result.citations] == ["grant", "verifier"]
    assert result.citations[1].page_number is None


def test_no_context_skips_ollama():
    model = StubModel("unused")
    result = answer_question("What is the current temperature on Mars?", StubRetriever(), model)
    assert result.status == "abstained"
    assert result.answer == ABSTENTION
    assert result.abstention_reason == "no_context"
    assert result.retrieved == result.citations == ()
    assert model.calls == []


def test_irrelevant_context_keeps_hits_but_has_no_citations():
    model = StubModel('{"claims":[]}')
    result = answer_question("What is the current temperature on Mars?", StubRetriever(PKCE), model)
    assert result.status == "abstained"
    assert result.abstention_reason == "insufficient_evidence"
    assert result.retrieved == (PKCE,)
    assert result.citations == ()
    assert len(model.calls) == 1


@pytest.mark.parametrize("completion", [
    "plain text",
    '{"claims":null}',
    '{"claims":[{"text":"A claim.","source_ids":[]}]}',
    '{"claims":[{"text":"A claim.","source_ids":["S99"]}]}',
    '{"claims":[{"text":"A claim. [S99]","source_ids":["S1"]}]}',
    '{"claims":[{"text":"  ","source_ids":["S1"]}]}',
    '{"claims":[{"text":"Valid.","source_ids":["S1"]},{"text":"Unknown.","source_ids":["S2"]}]}',
])
def test_invalid_output_is_never_rendered(completion: str):
    result = answer_question("Can you answer?", StubRetriever(OAUTH), StubModel(completion))
    assert result.status == "abstained"
    assert result.answer == ABSTENTION
    assert result.abstention_reason == "invalid_model_output"
    assert result.citations == ()


def test_blank_question_is_rejected_before_retrieval():
    retriever = StubRetriever(OAUTH)
    with pytest.raises(ValueError, match="Question"):
        answer_question(" \n ", retriever, StubModel("unused"))
    assert retriever.calls == []


def test_ollama_adapter_sends_schema_and_reads_content(monkeypatch: pytest.MonkeyPatch):
    def open_request(request, timeout):
        payload = json.loads(request.data)
        assert request.full_url == "http://localhost:9876/api/chat"
        assert request.get_method() == "POST"
        assert timeout == 30
        assert payload["model"] == "test-model"
        assert payload["stream"] is False
        assert payload["format"]["required"] == ["claims"]
        assert payload["options"]["temperature"] == 0
        assert payload["messages"] == [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "context"},
        ]
        return BytesIO(b'{"done":true,"message":{"content":"{\\"claims\\":[]}"}}')

    monkeypatch.setattr("rag_lab.generation.urlopen", open_request)
    client = OllamaChat("test-model", "http://localhost:9876/", 30)
    assert client.complete("instructions", "context") == '{"claims":[]}'


@pytest.mark.parametrize(("error", "message"), [
    (URLError("connection refused"), "request"),
    (HTTPError("http://localhost", 404, "not found", {}, None), "ollama list"),
])
def test_ollama_service_errors_are_distinct_from_abstention(
    monkeypatch: pytest.MonkeyPatch, error: OSError, message: str,
):
    def fail_request(request, timeout):
        raise error

    monkeypatch.setattr("rag_lab.generation.urlopen", fail_request)
    with pytest.raises(GenerationError, match=message):
        answer_question("Can you answer?", StubRetriever(OAUTH), OllamaChat())
