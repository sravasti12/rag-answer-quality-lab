# Phase 4 remediation

Use the Python 3.12 environment from [retrieval setup](retrieval.md). From the repository root in PowerShell, with local Ollama running:

```powershell
ollama pull llama3:latest
ollama pull qwen2.5:1.5b
$env:HF_HOME = Join-Path (Get-Location) 'data/processed/huggingface'
.\.venv\Scripts\python.exe -m rag_lab.sources
.\.venv\Scripts\python.exe -m rag_lab.ingest --manifest data/sources.json
.\.venv\Scripts\python.exe -m rag_lab.retrieval build
.\.venv\Scripts\python.exe -m rag_lab.generation "What does invalid_grant mean in OAuth 2.0?"
.\.venv\Scripts\python.exe experiments/run_remediation.py
.\.venv\Scripts\python.exe experiments/run_remediation.py --experiment A
.\.venv\Scripts\python.exe -m pytest -q
```

The remediation uses the original 40 questions, retrieval algorithms, chunk settings, and top five. Results from the new run go to `results/remediation/`. A single configuration writes to `data/processed/remediation/single-A` (or B or C). Checkpoints include the model digests, pipeline source, configuration, corpus collection, and question file fingerprint. An identical command reuses completed records. Move the matching checkpoint folders aside to make fresh model requests. One full run can make up to 120 generation calls and 360 judgment calls on CPU.

## Evidence and output validation

The application asks Llama 3 to classify the passages as sufficient, insufficient, or ambiguous. A supported answer consists of short, verbatim excerpts. The application verifies each excerpt against its cited passage after whitespace normalization. This prevents invented wording and invented citations. An excerpt can still be off-topic or insufficient to answer the entire question. Abstention still relies on the model's semantic assessment. Retrieval scores are retained as rankings.

The output budget is 256 tokens by default. Both the application and runner accept `--max-tokens`. Ollama length stops suppress incomplete output, with the reason recorded separately. Generation transport failures receive their own status and count in the experiment. They do not earn credit for abstention.

## Evaluation

The three judge dimensions use separate requests, independent instructions, and validated boolean results with brief reasons. Faithfulness sees the retrieved context. Relevance sees the question and the reference. Citation correctness sees only cited passages and checks the claims associated with each marker. Each rate uses the successful judgments for that dimension. The CSV reports separate successful and failed judgment counts and the number of answers with complete judgments. Missing judgments are visible in the raw records.

Correct abstention is scored separately for the four ambiguous and four unanswerable questions. Only explicit evidence-based abstentions earn credit. Answerable coverage is returned answers divided by 32. False abstention counts all abstentions on those 32 questions, including validation and length failures. Transport failures are counted separately. Relevant answers per answerable question counts verified judge passes over those same 32 questions.

The baseline generated with a Qwen2.5 0.5B profile and jointly judged the three dimensions. This remediation generates with Llama 3 and retains the baseline's Qwen2.5 1.5B judge, with separated requests. Changes in answer metrics reflect the combined changes in model, answer format, and judge protocol. Document and passage metrics remain directly comparable. [Ollama chat API](https://docs.ollama.com/api/chat)
