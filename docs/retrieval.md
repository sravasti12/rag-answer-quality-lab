# Phase 2 · Retrieval

Use the Python 3.12 environment from the [Phase 1 README](../README.md). Run these commands in PowerShell from the project root.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-retrieval.txt
.\.venv\Scripts\python.exe -m rag_lab.sources
.\.venv\Scripts\python.exe -m rag_lab.ingest --manifest data/sources.json
$env:HF_HOME = Join-Path (Get-Location) 'data/processed/huggingface'
.\.venv\Scripts\python.exe -m rag_lab.retrieval build
.\.venv\Scripts\python.exe -m rag_lab.retrieval search "What does invalid_grant mean?" --strategy hybrid --top-k 5
.\.venv\Scripts\python.exe -m pytest -q
```

The first dense build downloads a pinned revision of [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/c9745ed1d9f207416be6d2e6f8de32d1f16199bf). The `HF_HOME` setting keeps the model cache under the Git-ignored `data/processed` directory. Set it again when starting a new PowerShell session to reuse that cache. Embedding and search run locally. Chroma stores the vectors, text, and source metadata under `data/processed/chroma` by default. A collection name is derived from the chunk records and embedding revision. Rebuilding the same collection skips cached embeddings, and switching chunk configurations selects a different collection.

## Retrieval strategies

- **Dense** converts passages and the query to embeddings. These lists of numbers represent features the model learned from text. Cosine similarity measures how closely two embedding vectors point in the same direction. Chroma searches by cosine distance, and the CLI reports `1 - distance` as similarity. This helps find paraphrases, while exact strings such as OAuth error codes can be missed because the embedding compresses the entire passage into one vector.
- **BM25** ranks chunks by shared terms, giving more weight to informative terms and accounting for passage length. The tokenizer preserves identifiers such as `invalid_grant` and `HTTP/1.1`'s version token `1.1`. Chunks with no shared terms are omitted. This strategy reads the chunk JSONL directly and works without a built dense index.
- **Hybrid** combines dense and BM25 with reciprocal rank fusion. Each ranked list contributes `1 / (60 + rank)` per chunk, starting at rank 1. It considers at least 20 candidates per strategy when available, or K when K exceeds 20. Contributions from the same chunk ID are added before returning the top K, so each chunk appears once. Scores are specific to each strategy.

Results contain the chunk ID, document ID and name, source URL and page when available, and the supporting text. A result's score expresses its rank signal and does not establish that it answers the question.

## Change the chunk configuration

Set chunk size and overlap during ingestion. Pass the alternate JSONL to both retrieval commands. Global options such as `--chunks` and `--index` go before the subcommand.

```powershell
.\.venv\Scripts\python.exe -m rag_lab.ingest --manifest data/sources.json --chunk-size 300 --overlap 50 --output data/processed/chunks-300.jsonl
.\.venv\Scripts\python.exe -m rag_lab.retrieval --chunks data/processed/chunks-300.jsonl build
.\.venv\Scripts\python.exe -m rag_lab.retrieval --chunks data/processed/chunks-300.jsonl search "How does PKCE work?" --strategy dense --top-k 3
```
