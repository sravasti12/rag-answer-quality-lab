"""Deterministic tests using real Chroma and BM25 with fixed vectors."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from rag_lab.ingest import Chunk
from rag_lab.retrieval import RetrievalEngine, load_chunks


class FixedEmbedder:
    """A cache-free substitute for the downloadable model."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [
            [1.0, 0.0] if "credentials" in text else
            [0.8, 0.6] if text.startswith("invalid_grant means") else
            [0.0, 1.0]
            for text in texts
        ]


QUERY = "credentials invalid_grant"
SOURCE = "https://example.org/oauth"


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    chunks = [
        Chunk("authorization", "oauth.pdf", SOURCE, 3, "a", "Expired credentials"),
        Chunk("errors", "errors.md", None, None, "b", "invalid_grant means grant rejected"),
        Chunk("cache", "cache.md", None, None, "c", "Cache directives control freshness"),
    ]
    path = tmp_path / "chunks.jsonl"
    path.write_text("".join(json.dumps(asdict(chunk)) + "\n" for chunk in chunks),
                    encoding="utf-8")
    return path


def test_dense_storage_metadata_and_reopen(corpus: Path, tmp_path: Path):
    index = tmp_path / "chroma"
    embedder = FixedEmbedder()
    engine = RetrievalEngine(corpus, index, embedder=embedder, embedding_id="fixed")
    assert engine.build_index() == 3
    assert engine.build_index() == 3
    assert len(embedder.calls) == 1

    reopened = RetrievalEngine(corpus, index, embedder=embedder, embedding_id="fixed")
    hits = reopened.search(QUERY, strategy="dense", top_k=10)
    assert [hit.chunk.chunk_id for hit in hits] == ["a", "b", "c"]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[1].score == pytest.approx(0.8)
    assert hits[0].chunk.page_number == 3
    assert hits[0].chunk.source_url == SOURCE
    collection = reopened._client.get_collection(reopened.collection_name,
                                                 embedding_function=None)
    stored = collection.get(ids=["a", "b"], include=["documents", "metadatas"])
    by_id = dict(zip(stored["ids"], stored["metadatas"], strict=True))
    assert by_id["a"] == {
        "chunk_id": "a", "document_id": "authorization", "document_name": "oauth.pdf",
        "page_number": 3, "source_url": SOURCE,
    }
    assert "source_url" not in by_id["b"]
    assert "Expired credentials" in stored["documents"]


def test_bm25_exact_match_without_index(corpus: Path, tmp_path: Path):
    index = tmp_path / "chroma"
    engine = RetrievalEngine(corpus, index)
    hits = engine.search("INVALID_GRANT", strategy="bm25", top_k=1)
    assert [hit.chunk.chunk_id for hit in hits] == ["b"]
    assert engine.search("unknown-term", strategy="bm25") == []
    assert engine.search("!!!", strategy="bm25") == []
    assert not index.exists()


def test_hybrid_combines_rankings_without_duplicates(corpus: Path, tmp_path: Path):
    engine = RetrievalEngine(corpus, tmp_path / "chroma",
                             embedder=FixedEmbedder(), embedding_id="fixed")
    engine.build_index()
    hits = engine.search(QUERY, strategy="hybrid", top_k=3)
    assert [hit.chunk.chunk_id for hit in hits] == ["a", "b", "c"]
    assert hits[0].score == pytest.approx(2 / 61)
    assert hits[1].score == pytest.approx(2 / 62)
    assert hits[2].score == pytest.approx(1 / 63)
    assert engine.search(QUERY, top_k=1) == hits[:1]


def test_hybrid_promotes_exact_identifier(corpus: Path, tmp_path: Path):
    engine = RetrievalEngine(corpus, tmp_path / "chroma",
                             embedder=FixedEmbedder(), embedding_id="fixed")
    engine.build_index()
    query = "invalid_grant"
    assert engine.search(query, strategy="dense", top_k=1)[0].chunk.chunk_id == "c"
    assert engine.search(query, strategy="hybrid", top_k=1)[0].chunk.chunk_id == "b"


def test_changed_chunks_require_a_matching_index(corpus: Path, tmp_path: Path):
    index = tmp_path / "chroma"
    embedder = FixedEmbedder()
    RetrievalEngine(corpus, index, embedder=embedder, embedding_id="fixed").build_index()
    corpus.write_text(corpus.read_text(encoding="utf-8").replace("Expired", "Revoked"),
                      encoding="utf-8")
    changed = RetrievalEngine(corpus, index, embedder=embedder, embedding_id="fixed")
    with pytest.raises(ValueError, match="build"):
        changed.search(QUERY, strategy="dense")
    assert changed.build_index() == 3
    assert changed.search(QUERY, strategy="dense")[0].chunk.text == "Revoked credentials"


def test_interrupted_build_can_resume(corpus: Path, tmp_path: Path):
    template = json.loads(corpus.read_text(encoding="utf-8").splitlines()[0])
    records = [dict(template, chunk_id=f"chunk-{index}") for index in range(65)]
    corpus.write_text("".join(json.dumps(record) + "\n" for record in records),
                      encoding="utf-8")

    class InterruptedEmbedder(FixedEmbedder):
        def encode(self, texts: list[str]) -> list[list[float]]:
            if self.calls:
                raise RuntimeError("simulated interruption")
            return super().encode(texts)

    index = tmp_path / "chroma"
    interrupted = RetrievalEngine(corpus, index, embedder=InterruptedEmbedder(),
                                  embedding_id="fixed")
    with pytest.raises(RuntimeError, match="simulated interruption"):
        interrupted.build_index()
    with pytest.raises(ValueError, match="incomplete"):
        interrupted.search(QUERY, strategy="dense")

    embedder = FixedEmbedder()
    resumed = RetrievalEngine(corpus, index, embedder=embedder, embedding_id="fixed")
    assert resumed.build_index() == 65
    assert embedder.calls == [[template["text"]]]


def test_invalid_search_arguments(corpus: Path, tmp_path: Path):
    engine = RetrievalEngine(corpus, tmp_path / "chroma")
    with pytest.raises(ValueError, match="positive"):
        engine.search(QUERY, top_k=0)
    with pytest.raises(ValueError, match="contain text"):
        engine.search("  ")


def test_duplicate_chunk_ids(corpus: Path):
    first = corpus.read_text(encoding="utf-8").splitlines()[0]
    with corpus.open("a", encoding="utf-8") as stream:
        stream.write(first + "\n")
    with pytest.raises(ValueError, match="line 4: duplicate chunk ID"):
        load_chunks(corpus)
