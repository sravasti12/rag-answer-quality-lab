# Phase 4 · Evaluation

Use the Python 3.12 environment from [Phase 2](retrieval.md). Start local Ollama, then run these commands from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m rag_lab.sources
ollama pull qwen2.5:0.5b
ollama pull qwen2.5:1.5b
ollama create rag-lab-generator -f experiments/Generator.Modelfile
.\.venv\Scripts\python.exe experiments/run_experiments.py
.\.venv\Scripts\python.exe -m pytest -q
```

With the virtual environment activated, the experiment command is `python experiments/run_experiments.py`. To evaluate one configuration without a dashboard, add `--experiment A`, `--experiment B`, or `--experiment C`. Single-configuration runs write under `data/processed/evaluation` by default. Use `--model`, `--judge`, `--top-k`, and `--out-dir` to change a run. The defaults use two CPU-friendly Qwen2.5 models. The generator profile caps responses at 192 tokens. A response that is truncated into invalid JSON is recorded as an invalid model output. The first run builds any missing embeddings and can take several minutes. An interrupted run resumes from matching answer and judge checkpoints in the ignored `data/processed/evaluation` directory. Move those local checkpoints aside to rerun every model call.

| Run | Retrieval | Chunk characters | Overlap | K |
| --- | --- | ---: | ---: | ---: |
| A | Dense | 300 | 50 | 5 |
| B | Dense | 500 | 100 | 5 |
| C | Hybrid | 500 | 100 | 5 |

## Question bank

The [40 questions](../data/evaluation_questions.jsonl) include 16 factual, nine terminology, seven multi-document, four unanswerable, and four ambiguous questions. Reference answers and evidence wording were checked against the local copies from the [RFC source manifest](../data/sources.json). The ambiguous questions lack the information needed to choose a single answer. For this protocol they should trigger abstention, as should questions beyond the corpus.

Each answerable question has one or more RFC passage anchors. The runner resolves anchors to the actual document IDs and chunk IDs for each chunk configuration and fails if an anchor cannot be located. Overlapping chunks containing the same anchor are acceptable alternatives. Details retain the RFC numbers, anchors, resolved IDs, and retrieved IDs for review. Labels describe curated support passages and may omit other valid passages.

## Metrics

- **Hit Rate @ K** is the fraction of answerable questions with any relevant document in the first K retrieved chunks.
- **Recall @ K** averages the fraction of each question's relevant documents represented in the first K chunks. Repeated chunks from the same document count once for recall.
- **MRR @ K** averages `1 / rank` of the first relevant document's chunk, or zero if it falls outside K. Rank refers to the original chunk positions.
- **Evidence hit and recall @ K** use the same idea for anchored passages. An evidence group is retrieved if any of its acceptable chunk IDs appears in the top K. Evidence hit asks whether any group was retrieved. Evidence recall measures the fraction of groups retrieved.
- **Faithfulness** is the share of judged answers whose factual claims are all supported by the supplied context. **Answer relevance** is the share that adequately address the question and cover its essential reference points. An attempted answer to a question requiring abstention scores zero on relevance. **Citation correctness** is the share whose cited passages support each claim. These three rates are computed on generated answers, and the table reports how many were judged.
- **Answerable coverage** is the fraction of answerable questions that received an answer. **Correct abstention** is the fraction of unanswerable or ambiguous questions where the pipeline abstained because there was no evidence. Invalid model output counts separately and earns no credit for abstention. Both question categories are excluded from retrieval scoring.

The local judge runs at temperature zero. Its instruction is logged in `results/configuration.json`, along with model digests and corpus collection names. The judge sees the candidate answer, reference, and retrieved passages. Its faithfulness and citation labels are estimates. Inspect the review sample and retrieve its chunks by ID to check individual decisions.

## Outputs

- `results/results.csv` and `results/results.md` contain metrics.
- `results/details.jsonl` records the questions, answers, flags, ranks, source IDs, and citations.
- `results/review_sample.md` selects examples from the actual runs for inspection.
- `results/observations.md` records manually checked cases and experiment findings.
- `results/configuration.json` records the run settings and version identifiers.
