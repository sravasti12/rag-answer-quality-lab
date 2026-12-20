# Phase 3 · Question answering

Use the Python 3.12 environment and corpus from [Phase 2](retrieval.md). The generation module adds no Python dependencies. Have [Ollama for Windows](https://docs.ollama.com/windows) running locally with a chat model available. List installed models with `ollama list`; the example uses `llama3:latest`. If needed, download it with `ollama pull llama3:latest`.

From the repository root in PowerShell:

```powershell
$env:HF_HOME = Join-Path (Get-Location) 'data/processed/huggingface'
.\.venv\Scripts\python.exe -m rag_lab.generation "What does invalid_grant mean in OAuth 2.0?" --model llama3:latest
.\.venv\Scripts\python.exe -m pytest -q
```

The default strategy is hybrid with five retrieved passages. Use `--strategy dense`, `--strategy bm25`, or `--strategy hybrid` and `--top-k` to change retrieval. Use `--chunks` and `--index` to select the matching Phase 2 corpus and index. The Ollama URL defaults to `http://127.0.0.1:11434` with a 180-second timeout. Change these with `--ollama-url` and `--timeout`.

## From question to answer

1. The retriever returns ranked chunks and scores. If there are no hits, the pipeline abstains without querying Ollama.
2. The pipeline sends the question and passages to Ollama with request-local source IDs. The model returns a structured evidence decision. When the passages are sufficient, it selects one to three verbatim excerpts and gives a source ID for each.
3. The pipeline checks each excerpt against its cited passage and resolves citation metadata from retrieval. Insufficient evidence, ambiguity, invalid output, and the token limit have distinct abstention reasons. Service errors exit with a diagnostic.

The JSON response has separate `answer`, `retrieved`, and `citations` fields plus `status` and `abstention_reason`. Every citation identifies the document and chunk and carries the original URL and PDF page when available. The application entry point is `answer_with_evidence(question, retriever, model)`. The default generation limit is 256 tokens and can be changed with `--max-tokens`.

An exact excerpt confirms where the wording came from. Its usefulness for the question still depends on the model's evidence decision. Retrieval scores rank passages and have different scales by strategy. Tests exercise the validation and abstention paths using deterministic mock responses.
