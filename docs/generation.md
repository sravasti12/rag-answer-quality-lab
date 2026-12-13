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
2. The pipeline sends the question and passage texts to Ollama with request-local source IDs. The instructions restrict the model to the evidence in those passages. Ollama's chat endpoint returns structured JSON with one or more source IDs for every claim. An empty claims list means the passages supplied insufficient evidence.
3. The pipeline checks that each claim has text and references valid passages. It formats citation markers and resolves their metadata from retrieval. An invalid model response produces an abstention with no citations. Service errors exit with a diagnostic, allowing callers to distinguish an unavailable service from insufficient evidence.

The JSON response has separate `answer`, `retrieved`, and `citations` fields plus `status` and `abstention_reason`. Every citation identifies the document and chunk and carries the original URL and PDF page when available. The Python entry point is `answer_question(question, retriever, model)`.

A valid citation ID confirms that the passage was supplied to the model. Whether it actually supports the claim still depends on the model's judgment. Retrieval scores rank passages and do not provide a calibrated answer-confidence threshold. The tests exercise grounding behavior using deterministic mock responses and require no Ollama process or model download.
