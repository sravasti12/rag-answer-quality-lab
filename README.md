# RAG Answer Quality Lab — Developer Documentation Intelligence

A local question-answering app and evaluation harness for 22 technical RFCs covering HTTP, OAuth, JSON APIs, URIs, and WebSockets. A document match can look successful even when the retrieved passage cannot answer the question. This lab compares document and passage retrieval and checks the support for the answers the system returns.

## Architecture

```mermaid
flowchart LR
    RFC["RFCs or local documents"] --> Ingest["Load, clean, and chunk"]
    Ingest --> Corpus["JSONL passages and source metadata"]
    Corpus --> MiniLM["MiniLM embeddings"]
    MiniLM --> Chroma["Chroma cosine index"]
    Corpus --> BM25["BM25 keyword index"]
    Chroma --> Retrieve["Dense, BM25, or hybrid retrieval"]
    BM25 --> Retrieve
    Question["Question"] --> Retrieve
    Retrieve --> Ollama["Llama 3 via Ollama"]
    Ollama --> Gate["Verify cited excerpts"]
    Gate --> App["Streamlit and CLI"]
    Gate --> Eval["Offline evaluation"]
    Corpus --> Eval
```

The stack uses Python 3.12, Sentence Transformers `all-MiniLM-L6-v2`, ChromaDB, BM25, Ollama, Streamlit, and pytest. Hybrid retrieval combines dense and BM25 ranks with reciprocal rank fusion. Llama 3 selects evidence or abstains. The application verifies each returned excerpt against its cited passage before displaying it.

## Setup on Windows 11

Install Python 3.12 and [Ollama for Windows](https://docs.ollama.com/windows). With Ollama running, execute these commands from the repository root in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
ollama pull llama3:latest
$env:HF_HOME = Join-Path (Get-Location) 'data/processed/huggingface'
.\.venv\Scripts\python.exe -m rag_lab.sources
.\.venv\Scripts\python.exe -m rag_lab.ingest --manifest data/sources.json
.\.venv\Scripts\python.exe -m rag_lab.retrieval build
```

The [source manifest](data/sources.json) records RFC Editor URLs. The downloader skips existing nonempty files and reports failures. The default corpus produced 4,968 chunks at 500 characters with 100 characters of overlap. The first index build downloads a pinned MiniLM model. Set `HF_HOME` again in a new shell to reuse the same model cache in the CLI. Downloaded documents, chunks, and indexes live under Git-ignored paths.

For your own PDF, UTF-8 Markdown, or static HTML files, use a separate input directory and output path. Omit the manifest when source URLs are unavailable. PDF page numbers are preserved where text is extractable. Scanned PDFs require OCR before ingestion.

```powershell
.\.venv\Scripts\python.exe -m rag_lab.ingest --input path\to\documents --output data/processed/custom.jsonl --chunk-size 300 --overlap 50
.\.venv\Scripts\python.exe -m rag_lab.retrieval --chunks data/processed/custom.jsonl build
.\.venv\Scripts\python.exe -m rag_lab.generation "Your question" --chunks data/processed/custom.jsonl
```

## Ask a question

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

The dashboard uses the default RFC corpus. Choose dense, BM25, or hybrid retrieval and set Top K. Each answer shows its citations, ranked passages, and any abstention reason. The Evaluation tab shows the saved experiment results, the historical baseline, and representative failure cases. To use another local Ollama endpoint, set `RAG_OLLAMA_URL` before starting Streamlit. The default is `http://127.0.0.1:11434`.

The same application path is available from the terminal.

```powershell
.\.venv\Scripts\python.exe -m rag_lab.generation "What does invalid_grant mean in OAuth 2.0?" --strategy hybrid --top-k 5
```

## Run the evaluation

The [40-question bank](data/evaluation_questions.jsonl) covers factual, terminology, multi-document, ambiguous, and unanswerable questions. All three experiments use the same bank, Top K of five, and generation settings. The evaluation runs independently of Streamlit.

```powershell
ollama pull qwen2.5:1.5b
.\.venv\Scripts\python.exe experiments/run_remediation.py
.\.venv\Scripts\python.exe experiments/run_remediation.py --experiment A
.\.venv\Scripts\python.exe -m pytest -q
```

A fresh CPU run can take several hours. Checkpoints let identical invocations resume. The full run writes to `results/remediation/`. A single configuration writes to `data/processed/remediation/single-A` or its B or C counterpart. See the [remediation guide](docs/remediation.md) for model settings and judging policies.

- **Hit Rate @ 5** is the share of answerable questions with at least one relevant document in the five retrieved chunks. **Recall @ 5** averages the fraction of labeled documents retrieved. **MRR @ 5** averages the reciprocal rank of the first relevant hit, assigning zero for misses.
- **Evidence Hit @ 5** checks for a specific labeled supporting passage. Distinct overlapping chunks can satisfy the same evidence label.
- **Faithfulness** checks whether the retrieved passages support the answer's claims. **Relevance** checks whether the answer resolves the question. **Citation correctness** checks support in the chunks cited for each claim. Each dimension uses its own local judge request and reports missing judgments.
- **Coverage** is the share of answerable questions that received an answer. **Correct abstention** is reported separately for ambiguous and unanswerable questions. Output-validation and service failures are tracked separately from evidence-based abstentions.

## Recorded results

| Run | Retrieval | Size / overlap | Hit Rate @ 5 | Recall @ 5 | MRR @ 5 | Evidence Hit @ 5 | Faithfulness | Relevance | Citation correctness | Coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Dense | 300 / 50 | 100.0% | 93.8% | 0.927 | 40.6% | 80.0% | 76.0% | 76.0% | 71.9% |
| B | Dense | 500 / 100 | 100.0% | 89.1% | 0.948 | 53.1% | 96.0% | 84.0% | 88.0% | 75.0% |
| C | Hybrid | 500 / 100 | 96.9% | 89.1% | 0.906 | 56.2% | 84.0% | 80.0% | 75.0% | 75.0% |

These are the remediated results from 120 question-and-configuration records. Each run returned 25 answers. One citation judgment in C was unavailable, leaving 24 successful citation judgments. See the [CSV](results/remediation/results.csv), [historical comparison](results/remediation/results.md), and [failure analysis](reports/failure_analysis.md).

## Limitations

A verified citation establishes where wording came from. The passage can still be irrelevant or incomplete. The RFC-only corpus cannot answer questions about live data or private deployments. The judge can disagree with manual review, and the 40-question bank covers a limited domain. The original run used a different generator and judge protocol, so the answer-quality changes do not isolate the effect of a single fix. [Judge audit](results/remediation/judge_audit.md)
