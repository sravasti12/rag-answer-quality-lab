"""Dense, keyword, and hybrid retrieval over Phase 1 JSONL chunks."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

import chromadb
from chromadb.config import Settings
from chromadb.errors import ChromaError, NotFoundError
from rank_bm25 import BM25Okapi

from .ingest import Chunk

if TYPE_CHECKING:
    from chromadb.api import ClientAPI
    from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
Strategy = Literal["dense", "bm25", "hybrid"]
STRATEGIES = ("dense", "bm25", "hybrid")
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:[._-][^\W_]+)*")


class Embedder(Protocol):
    """Embeds a batch of text into vectors in a single vector space."""

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class MiniLMEmbedder:
    """Load the pinned local CPU embedding model on its first use."""

    @cached_property
    def model(self) -> "SentenceTransformer":
        from sentence_transformers import SentenceTransformer

        try:
            return SentenceTransformer(
                MODEL_NAME, revision=MODEL_REVISION, device="cpu",
                model_kwargs={"use_safetensors": True},
            )
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError(f"Could not load {MODEL_NAME}: {error}") from error

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Return normalized sentence vectors as plain Python lists."""
        return self.model.encode(texts, normalize_embeddings=True).tolist()


@dataclass(frozen=True)
class SearchResult:
    """A ranked chunk with its original source metadata and retrieval score."""

    chunk: Chunk
    score: float


def load_chunks(path: Path) -> list[Chunk]:
    """Load Phase 1 records and reject empty corpora or duplicate IDs."""
    chunks: list[Chunk] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            try:
                chunk = Chunk(**json.loads(line))
                if not all(isinstance(value, str) and value.strip() for value in
                           (chunk.chunk_id, chunk.document_id, chunk.document_name, chunk.text)):
                    raise ValueError("expected nonempty IDs, document name, and text")
                if chunk.source_url is not None and not isinstance(chunk.source_url, str):
                    raise ValueError("expected a source URL string or null")
                if chunk.page_number is not None and (
                    type(chunk.page_number) is not int or chunk.page_number < 1
                ):
                    raise ValueError("expected a positive page number or null")
                if chunk.chunk_id in seen:
                    raise ValueError(f"duplicate chunk ID {chunk.chunk_id}")
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}, line {number}: {error}") from error
            seen.add(chunk.chunk_id)
            chunks.append(chunk)
    if not chunks:
        raise ValueError(f"No chunks in {path}; run ingestion first")
    return chunks


def _tokens(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.casefold())


class RetrievalEngine:
    """Search a JSONL corpus and its matching persistent Chroma collection."""

    def __init__(self, chunks_path: Path, index_dir: Path, *,
                 embedder: Embedder | None = None, embedding_id: str | None = None):
        if (embedder is None) != (embedding_id is None) or embedding_id == "":
            raise ValueError("Provide a custom embedder and its stable embedding_id together")
        self.chunks = load_chunks(chunks_path)
        self.by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        self.index_dir = index_dir
        self.embedder = embedder if embedder is not None else MiniLMEmbedder()
        digest = hashlib.sha256()
        digest.update(f"cosine-v1:{embedding_id or MODEL_REVISION}\n".encode("utf-8"))
        for chunk in self.chunks:
            digest.update((json.dumps(asdict(chunk), sort_keys=True) + "\n").encode("utf-8"))
        self.collection_name = f"rag-{digest.hexdigest()[:56]}"

    @cached_property
    def _client(self) -> "ClientAPI":
        return chromadb.PersistentClient(
            path=str(self.index_dir), settings=Settings(anonymized_telemetry=False),
        )

    @cached_property
    def _bm25(self) -> BM25Okapi | None:
        corpus = [_tokens(chunk.text) for chunk in self.chunks]
        return BM25Okapi(corpus) if any(corpus) else None

    def build_index(self) -> int:
        """Persist missing vectors, allowing an interrupted build to resume."""
        collection = self._client.get_or_create_collection(
            self.collection_name, embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
        present = set(collection.get(include=[])["ids"])
        missing = [chunk for chunk in self.chunks if chunk.chunk_id not in present]
        for offset in range(0, len(missing), 64):
            batch = missing[offset:offset + 64]
            texts = [chunk.text for chunk in batch]
            collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                embeddings=self.embedder.encode(texts),
                documents=texts,
                metadatas=[
                    {key: value for key, value in asdict(chunk).items()
                     if key != "text" and value is not None}
                    for chunk in batch
                ],
            )
        return collection.count()

    def _dense(self, query: str, limit: int) -> list[SearchResult]:
        try:
            collection = self._client.get_collection(
                self.collection_name, embedding_function=None,
            )
        except NotFoundError as error:
            raise ValueError("No index for these chunks; run the build command first") from error
        if collection.count() != len(self.chunks):
            raise ValueError("The index is incomplete; run the build command again")
        result = collection.query(
            query_embeddings=self.embedder.encode([query]), n_results=limit,
            include=["distances"],
        )
        distances = result["distances"]
        assert distances is not None
        return [
            SearchResult(self.by_id[chunk_id], 1.0 - distance)
            for chunk_id, distance in zip(result["ids"][0], distances[0], strict=True)
        ]

    def _keyword(self, query: str, limit: int) -> list[SearchResult]:
        tokens = _tokens(query)
        if not tokens or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokens)
        terms = set(tokens)
        matches = [
            SearchResult(chunk, float(score))
            for chunk, score, frequencies in zip(
                self.chunks, scores, self._bm25.doc_freqs, strict=True,
            )
            if not terms.isdisjoint(frequencies)
        ]
        return sorted(matches, key=lambda hit: (-hit.score, hit.chunk.chunk_id))[:limit]

    def _hybrid(self, query: str, limit: int) -> list[SearchResult]:
        depth = min(len(self.chunks), max(20, limit))
        scores: dict[str, float] = defaultdict(float)
        for ranking in (self._dense(query, depth), self._keyword(query, depth)):
            for rank, hit in enumerate(ranking, start=1):
                scores[hit.chunk.chunk_id] += 1.0 / (60 + rank)
        ranked_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
        return [SearchResult(self.by_id[chunk_id], scores[chunk_id])
                for chunk_id in ranked_ids[:limit]]

    def search(self, query: str, *, strategy: Strategy = "hybrid",
               top_k: int = 5) -> list[SearchResult]:
        """Return up to top_k ranked chunks with scores specific to the strategy."""
        if not query.strip():
            raise ValueError("Query must contain text")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        limit = min(top_k, len(self.chunks))
        if strategy == "dense":
            return self._dense(query, limit)
        if strategy == "bm25":
            return self._keyword(query, limit)
        if strategy == "hybrid":
            return self._hybrid(query, limit)
        raise ValueError(f"Unknown retrieval strategy: {strategy}")


def main() -> None:
    """Build an index or search from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--index", type=Path, default=Path("data/processed/chroma"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="Persist embeddings for the selected chunks")
    search = commands.add_parser("search", help="Print ranked chunks as JSON")
    search.add_argument("query")
    search.add_argument("--strategy", choices=STRATEGIES, default="hybrid")
    search.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    try:
        engine = RetrievalEngine(args.chunks, args.index)
        if args.command == "build":
            print(f"Indexed {engine.build_index()} chunks in {engine.collection_name}")
        else:
            hits = engine.search(args.query, strategy=args.strategy, top_k=args.top_k)
            print(json.dumps([asdict(hit) for hit in hits], indent=2))
    except (ChromaError, OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
