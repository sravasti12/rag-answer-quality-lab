"""Run the three fixed RAG experiments and write auditable results."""

import argparse
import csv
import hashlib
import io
import json
import os
import statistics
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.request import urlopen

# Keep the documented direct script invocation usable from a clean checkout.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chromadb.errors import ChromaError

from rag_lab.evaluation import (  # noqa: E402
    JUDGE_PROMPT, GroundTruth, OllamaJudge, Question, load_questions,
    resolve_ground_truth, score_retrieval,
)
from rag_lab.generation import (  # noqa: E402
    DEFAULT_TIMEOUT, DEFAULT_URL, AnswerResult, Citation, GenerationError, OllamaChat,
    answer_question,
)
from rag_lab.ingest import Chunk, ingest  # noqa: E402
from rag_lab.retrieval import MODEL_REVISION, RetrievalEngine, SearchResult, Strategy  # noqa: E402


@dataclass(frozen=True)
class Experiment:
    name: str
    strategy: Strategy
    chunk_size: int
    overlap: int


EXPERIMENTS = (
    Experiment("A", "dense", 300, 50),
    Experiment("B", "dense", 500, 100),
    Experiment("C", "hybrid", 500, 100),
)
DEFAULT_GENERATOR = "rag-lab-generator:latest"
DEFAULT_JUDGE = "qwen2.5:1.5b"
WORK_DIR = ROOT / "data/processed/evaluation"
DATASET = ROOT / "data/evaluation_questions.jsonl"


def _write_text(path: Path, content: str) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_json(path: Path, value: object) -> None:
    _write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_identity(base_url: str, timeout: float, name: str) -> str:
    if ":" not in name.rsplit("/", 1)[-1]:
        name += ":latest"
    try:
        with urlopen(base_url.rstrip("/") + "/api/tags", timeout=timeout) as stream:
            models = json.load(stream)["models"]
        return next(model["digest"] for model in models if model["name"] == name)
    except StopIteration as error:
        raise GenerationError(f"Model {name!r} is missing. Run ollama pull {name}.") from error
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise GenerationError(f"Could not read Ollama model list: {error}") from error


def _restore_answer(item: dict) -> AnswerResult:
    retrieved = tuple(SearchResult(Chunk(**hit["chunk"]), hit["score"])
                      for hit in item["retrieved"])
    citations = tuple(Citation(**citation) for citation in item["citations"])
    return AnswerResult(item["answer"], retrieved, citations, item["status"],
                        item["abstention_reason"])


def _row(experiment: Experiment, question: Question, truth: GroundTruth,
         result: AnswerResult, judgment: dict | None, top_k: int) -> dict:
    retrieval = score_retrieval(result, truth, top_k)
    return {
        "experiment": experiment.name,
        "question_id": question.id,
        "question": question.question,
        "category": question.category,
        "answerable": question.answerable,
        "expected": question.expected,
        "evidence": [asdict(entry) for entry in question.evidence],
        "ground_truth": asdict(truth),
        "answer": result.answer,
        "status": result.status,
        "abstention_reason": result.abstention_reason,
        "retrieval": asdict(retrieval) if retrieval else None,
        "judgment": judgment,
        "citations": [asdict(citation) for citation in result.citations],
        "retrieved": [
            {"rank": rank, "score": hit.score, "chunk_id": hit.chunk.chunk_id,
             "document_id": hit.chunk.document_id, "document_name": hit.chunk.document_name,
             "source_url": hit.chunk.source_url, "page_number": hit.chunk.page_number}
            for rank, hit in enumerate(result.retrieved, 1)
        ],
    }


def _mean(values) -> float | None:
    values = list(values)
    return statistics.mean(values) if values else None


def summarize(experiment: Experiment, rows: list[dict], top_k: int) -> dict:
    """Aggregate rates with explicit and separately reported denominators."""
    retrieval = [row["retrieval"] for row in rows if row["retrieval"] is not None]
    judged = [row["judgment"] for row in rows if row["judgment"] is not None]
    answerable = [row for row in rows if row["answerable"]]
    abstain_expected = [row for row in rows if not row["answerable"]]
    return {
        "experiment": experiment.name, "strategy": experiment.strategy,
        "chunk_size": experiment.chunk_size, "overlap": experiment.overlap, "top_k": top_k,
        "questions": len(rows), "retrieval_questions": len(retrieval),
        "answered": sum(row["status"] == "answered" for row in rows),
        "judged_answers": len(judged), "expected_abstentions": len(abstain_expected),
        "invalid_outputs": sum(row["abstention_reason"] == "invalid_model_output" for row in rows),
        "hit_rate_at_k": _mean(row["hit"] for row in retrieval),
        "recall_at_k": _mean(row["recall"] for row in retrieval),
        "mrr_at_k": _mean(row["reciprocal_rank"] for row in retrieval),
        "evidence_hit_rate_at_k": _mean(row["evidence_hit"] for row in retrieval),
        "evidence_recall_at_k": _mean(row["evidence_recall"] for row in retrieval),
        "faithfulness": _mean(row["faithful"] for row in judged),
        "answer_relevance": _mean(row["relevant"] for row in judged),
        "citation_correctness": _mean(row["citations_correct"] for row in judged),
        "answerable_coverage": _mean(row["status"] == "answered" for row in answerable),
        "correct_abstention_rate": _mean(row["abstention_reason"] in
                                         {"no_context", "insufficient_evidence"}
                                         for row in abstain_expected),
    }


def _table(summaries: list[dict]) -> str:
    headers = (
        "Run", "Strategy", "Size / overlap", "Hit rate", "Recall", "MRR", "Evidence hit",
        "Faithfulness", "Relevance", "Citations", "Coverage", "Correct abstention", "Judged",
    )

    def rate(value: float | None) -> str:
        return f"{value:.1%}" if value is not None else "N/A"

    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in summaries:
        values = [
            row["experiment"], row["strategy"], f"{row['chunk_size']} / {row['overlap']}",
            *(rate(row[key]) for key in (
                "hit_rate_at_k", "recall_at_k", "mrr_at_k", "evidence_hit_rate_at_k",
                "faithfulness", "answer_relevance", "citation_correctness",
                "answerable_coverage", "correct_abstention_rate",
            )),
            str(row["judged_answers"]),
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _review_sample(rows: list[dict]) -> str:
    criteria = (
        ("Document retrieval miss", lambda r: r["retrieval"] and not r["retrieval"]["hit"]),
        ("Evidence passage miss", lambda r: r["retrieval"] and r["retrieval"]["hit"]
         and not r["retrieval"]["evidence_hit"]),
        ("Potential unsupported claim", lambda r: r["judgment"] and not r["judgment"]["faithful"]),
        ("Potential citation error", lambda r: r["judgment"] and not r["judgment"]["citations_correct"]),
        ("Answer to a question requiring abstention",
         lambda r: not r["answerable"] and r["status"] == "answered"),
        ("Invalid model output", lambda r: r["abstention_reason"] == "invalid_model_output"),
        ("Possible supported answer", lambda r: r["judgment"] and all(r["judgment"].values())),
    )
    blocks = [
        "# Review sample",
        "These are actual run records selected by the rules below. Judge flags are estimates. "
        "Use the ranked chunk IDs in details.jsonl to inspect the passages in the matching corpus.",
    ]
    for title, select in criteria:
        row = next((candidate for candidate in rows if select(candidate)), None)
        if row is None:
            blocks.append(f"## {title}\n\nNo example in the completed runs.")
            continue
        sources = ", ".join(f"{hit['rank']}. {hit['document_name']}" for hit in row["retrieved"])
        cited = ", ".join(f"{citation['source_id']} ({citation['document_name']})"
                          for citation in row["citations"]) or "None"
        labels = json.dumps(row["judgment"]) if row["judgment"] is not None else "Not judged."
        reason = row["abstention_reason"] or row["status"]
        blocks.append(
            f"## {title} · {row['experiment']} / {row['question_id']}\n\n"
            f"**Question** {row['question']}\n\n"
            f"**Reference** {row['expected']}\n\n"
            f"**Ranked documents** {sources}\n\n"
            f"**Answer** {row['answer']}\n\n"
            f"**Status** {reason}\n\n"
            f"**Citations** {cited}\n\n"
            f"**Judge** {labels}"
        )
    return "\n\n".join(blocks) + "\n"


def _persist_results(out_dir: Path, summaries: list[dict], rows: list[dict],
                     config: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with io.StringIO(newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
        _write_text(out_dir / "results.csv", stream.getvalue())
    table = _table(summaries)
    first = summaries[0]
    title = (f"# Experiment results\n\nTop K = {first['top_k']}. Retrieval scores average "
             f"{first['retrieval_questions']} answerable questions per run. Answer-quality "
             "scores use generated answers only.\n\n")
    _write_text(out_dir / "results.md", title + table + "\n")
    _write_text(out_dir / "details.jsonl",
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    _write_text(out_dir / "review_sample.md", _review_sample(rows))
    _write_json(out_dir / "configuration.json", config)
    print(table, flush=True)


def run(args: argparse.Namespace) -> None:
    """Ingest, index, generate, judge, and export completed experiments."""
    if args.top_k <= 0:
        raise ValueError("top-k must be positive")
    selected = [experiment for experiment in EXPERIMENTS
                if args.experiment is None or experiment.name == args.experiment]
    generator = OllamaChat(args.model, args.ollama_url, args.timeout)
    judge = OllamaJudge(args.judge, args.ollama_url, args.timeout)
    questions = load_questions(DATASET)
    pipeline_files = [
        Path(__file__), ROOT / "rag_lab/evaluation.py", ROOT / "rag_lab/generation.py",
        ROOT / "rag_lab/ingest.py", ROOT / "rag_lab/retrieval.py",
        ROOT / "requirements.txt", ROOT / "requirements-retrieval.txt",
        ROOT / "experiments/Generator.Modelfile",
    ]
    config = {
        "dataset_sha256": _digest_file(DATASET),
        "pipeline_sha256": {path.name: _digest_file(path) for path in pipeline_files},
        "embedding_revision": MODEL_REVISION,
        "top_k": args.top_k, "generator": args.model, "judge": args.judge,
        "generator_digest": _model_identity(args.ollama_url, args.timeout, args.model),
        "generation_temperature": 0, "judge_temperature": 0,
        "judge_prompt": JUDGE_PROMPT, "experiments": [],
    }
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    engines: dict[tuple[int, int], RetrievalEngine] = {}
    truth_by_shape: dict[tuple[int, int], dict[str, GroundTruth]] = {}
    completed = []
    for experiment in selected:
        shape = (experiment.chunk_size, experiment.overlap)
        if shape not in engines:
            path = WORK_DIR / f"chunks-{shape[0]}-{shape[1]}.jsonl"
            ingest(ROOT / "data/raw", path, ROOT / "data/sources.json", *shape)
            engine = RetrievalEngine(path, ROOT / "data/processed/chroma")
            truth_by_shape[shape] = resolve_ground_truth(questions, engine.chunks)
            engines[shape] = engine
            print(f"Index {shape[0]}/{shape[1]}: {engine.build_index()} chunks", flush=True)
        engine = engines[shape]
        details = {**asdict(experiment), "collection": engine.collection_name,
                   "chunks": len(engine.chunks)}
        cache_config = {key: config[key] for key in (
            "dataset_sha256", "pipeline_sha256", "embedding_revision", "top_k",
            "generator", "generator_digest", "generation_temperature",
        )}
        cache_key = hashlib.sha256(json.dumps(
            {"run": cache_config, "experiment": details}, sort_keys=True,
        ).encode("utf-8")).hexdigest()[:20]
        config["experiments"].append(details)
        checkpoint = WORK_DIR / cache_key
        checkpoint.mkdir(exist_ok=True)
        answers = []
        for index, question in enumerate(questions, 1):
            answer_path = checkpoint / f"{index:03}-answer.json"
            if answer_path.exists():
                result = _restore_answer(_read_json(answer_path))
            else:
                result = answer_question(
                    question.question, engine, generator,
                    strategy=experiment.strategy, top_k=args.top_k,
                )
                _write_json(answer_path, asdict(result))
            answers.append(result)
            print(f"{experiment.name} generated {index}/{len(questions)} {question.id} "
                  f"{result.status}", flush=True)
        completed.append((experiment, checkpoint, truth_by_shape[shape], answers))

    judge_digest = _model_identity(args.ollama_url, args.timeout, args.judge)
    config["judge_digest"] = judge_digest
    rows = []
    summaries = []
    for experiment, checkpoint, truths, answers in completed:
        experiment_rows = []
        for index, (question, result) in enumerate(zip(questions, answers, strict=True), 1):
            judgment = None
            if result.status == "answered":
                judgment_path = checkpoint / f"{index:03}-judgment-{judge_digest[:16]}.json"
                if judgment_path.exists():
                    judgment = _read_json(judgment_path)
                else:
                    judgment = asdict(judge.score(question, result))
                    _write_json(judgment_path, judgment)
                print(f"{experiment.name} judged {index}/{len(questions)} {question.id}",
                      flush=True)
            experiment_rows.append(_row(
                experiment, question, truths[question.id], result, judgment, args.top_k,
            ))
        rows.extend(experiment_rows)
        summaries.append(summarize(experiment, experiment_rows, args.top_k))
    _persist_results(args.out_dir, summaries, rows, config)


def main() -> None:
    """Evaluate all configurations or rerun a single one independently."""
    os.environ.setdefault("HF_HOME", str(ROOT / "data/processed/huggingface"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=[experiment.name for experiment in EXPERIMENTS])
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--model", default=DEFAULT_GENERATOR)
    parser.add_argument("--judge", default=DEFAULT_JUDGE)
    parser.add_argument("--ollama-url", default=DEFAULT_URL)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = WORK_DIR / f"single-{args.experiment}" if args.experiment else ROOT / "results"
    try:
        run(args)
    except (ChromaError, GenerationError, OSError, ValueError) as error:
        parser.exit(1, f"Evaluation stopped: {error}\n")


if __name__ == "__main__":
    main()
