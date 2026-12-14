"""Run one remediation benchmark while preserving the historical outputs."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_experiments import (
    ROOT, DATASET, EXPERIMENTS, DEFAULT_JUDGE, _digest_file, _model_identity,
    _read_json, _restore_answer, _row, _write_json, _write_text, summarize,
)
from rag_lab.evaluation import load_questions, resolve_ground_truth
from rag_lab.generation import (
    ABSTENTION, DEFAULT_MODEL, DEFAULT_URL, EVIDENCE_PROMPT, EVIDENCE_SCHEMA,
    AnswerResult, GenerationError, OllamaChat, answer_with_evidence,
)
from rag_lab.ingest import ingest
from rag_lab.remediation import JUDGE_LIMIT, RUBRICS, judge_dimension
from rag_lab.retrieval import MODEL_REVISION, RetrievalEngine

WORK = ROOT / "data/processed/remediation"
OUT = ROOT / "results/remediation"
METRICS = {"faithfulness": "faithfulness", "answer_relevance": "relevance",
           "citation_correctness": "citations_correct"}
VALID_ABSTENTIONS = {"no_context", "insufficient_evidence", "ambiguous_question"}


def rates(experiment, rows):
    """Report separate valid judge denominators and operational failures."""
    summary = summarize(experiment, [dict(row, judgment=None) for row in rows], 5)
    answers = [row for row in rows if row["status"] == "answered"]
    summary["judged_answers"] = sum(all("passed" in row["judgment"][key]
                                        for key in RUBRICS) for row in answers)
    summary["answers_with_failed_judgments"] = len(answers) - summary["judged_answers"]
    summary["generation_errors"] = sum(bool(row["generation_error"]) for row in rows)
    summary["truncated_outputs"] = sum(row["abstention_reason"] == "truncated_output"
                                       for row in rows)
    for metric, key in METRICS.items():
        good = [row["judgment"][key]["passed"] for row in answers
                if "passed" in row["judgment"][key]]
        summary[metric] = mean(good) if good else None
        summary[f"{metric}_judged"] = len(good)
        summary[f"{metric}_failed"] = len(answers) - len(good)
    for category in ("ambiguous", "unanswerable"):
        group = [row for row in rows if row["category"] == category]
        summary[f"{category}_abstention_rate"] = mean(
            row["abstention_reason"] in VALID_ABSTENTIONS for row in group)
    summary["correct_abstention_rate"] = mean(
        row["abstention_reason"] in VALID_ABSTENTIONS for row in rows if not row["answerable"])
    answerable = [row for row in rows if row["answerable"]]
    summary["false_abstention_rate"] = mean(row["status"] == "abstained" for row in answerable)
    summary["answerable_relevant_rate"] = sum(
        row["status"] == "answered" and row["judgment"]["relevance"].get("passed") is True
        for row in answerable
    ) / len(answerable)
    return summary


def export(destination, rows, summaries, config):
    destination.mkdir(parents=True, exist_ok=True)
    with io.StringIO() as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
        _write_text(destination / "results.csv", stream.getvalue())
    baseline = {row["experiment"]: row for row in
                csv.DictReader((ROOT / "results/results.csv").read_text().splitlines())}
    columns = (
        ("Hit", "hit_rate_at_k"), ("Recall", "recall_at_k"), ("MRR", "mrr_at_k"),
        ("Evidence hit", "evidence_hit_rate_at_k"), ("Faithfulness", "faithfulness"),
        ("Relevance", "answer_relevance"), ("Citation", "citation_correctness"),
        ("Coverage", "answerable_coverage"), ("Unanswerable abstain", "unanswerable_abstention_rate"),
        ("Ambiguous abstain", "ambiguous_abstention_rate"), ("False abstain", "false_abstention_rate"),
        ("Relevant / answerable", "answerable_relevant_rate"),
        ("Fully judged", "judged_answers"), ("Judge failures", "answers_with_failed_judgments"),
    )
    lines = ["# Remediation results", "",
             "Top K = 5. The historical rows used a different generator and a joint judge.", "",
             "| Run | Version | " + " | ".join(title for title, _ in columns) + " |",
             "| " + " | ".join(["---"] * (len(columns) + 2)) + " |"]
    for summary in summaries:
        run = summary["experiment"]
        for version, row in (("Historical", baseline[run]), ("Remediation", summary)):
            values = []
            for _, key in columns:
                value = row.get(key)
                if value is None or value == "":
                    values.append("N/A")
                elif key in {"judged_answers", "answers_with_failed_judgments"}:
                    values.append(str(value))
                else:
                    values.append(f"{float(value):.1%}")
            lines.append(f"| {run} | {version} | " + " | ".join(values) + " |")
    _write_text(destination / "results.md", "\n".join(lines) + "\n")
    _write_text(destination / "details.jsonl",
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    _write_json(destination / "configuration.json", config)
    audit = ["# Judge audit", "", "Use the retrieved chunk IDs in details.jsonl to find "
             "the original passages in data/processed/remediation/chunks-*.jsonl."]
    for experiment in summaries:
        run = experiment["experiment"]
        candidates = [r for r in rows if r["experiment"] == run and r["judgment"]]
        mixed = [r for r in candidates if len({j.get("passed") for j in r["judgment"].values()}) > 1]
        selected = (mixed or candidates)[:2]
        for row in selected:
            audit.extend(["", f"## {run} / {row['question_id']}", "", row["question"], "",
                          f"Reference: {row['expected']}", "", row["answer"], "",
                          *[f"- {key}: {json.dumps(value, ensure_ascii=False)}"
                            for key, value in row["judgment"].items()]])
    _write_text(destination / "judge_audit.md", "\n".join(audit) + "\n")


class RankedHits:
    """Provide the fixed retrieval snapshot used in one generation request."""
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, *, strategy, top_k):
        return self.hits[:top_k]


def run(args):
    generator = OllamaChat(args.model, DEFAULT_URL, args.timeout)
    judge = OllamaChat(args.judge, DEFAULT_URL, args.timeout)
    questions = load_questions(DATASET)
    config = {
        "question_sha256": _digest_file(DATASET), "top_k": 5, "temperature": 0,
        "embedding_revision": MODEL_REVISION, "generator": generator.model,
        "generator_digest": _model_identity(DEFAULT_URL, args.timeout, generator.model),
        "judge": judge.model, "judge_digest": _model_identity(DEFAULT_URL, args.timeout, judge.model),
        "generator_max_tokens": args.max_tokens, "judge_max_tokens": JUDGE_LIMIT,
        "timeout": args.timeout, "generation_prompt": EVIDENCE_PROMPT,
        "generation_schema": EVIDENCE_SCHEMA, "judge_rubrics": RUBRICS,
        "historical_results_sha256": _digest_file(ROOT / "results/results.csv"),
        "pipeline_sha256": {p.name: _digest_file(p) for p in (
            Path(__file__), ROOT / "experiments/run_experiments.py",
            *(ROOT / "rag_lab" / f"{name}.py" for name in
              ("generation", "evaluation", "remediation", "ingest", "retrieval")),
        )},
    }
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
    config["experiments"] = []
    WORK.mkdir(parents=True, exist_ok=True)
    engines = {}
    batches = []
    for experiment in EXPERIMENTS:
        if args.experiment and args.experiment != experiment.name:
            continue
        shape = (experiment.chunk_size, experiment.overlap)
        if shape not in engines:
            path = WORK / f"chunks-{shape[0]}-{shape[1]}.jsonl"
            ingest(ROOT / "data/raw", path, ROOT / "data/sources.json", *shape)
            engine = RetrievalEngine(path, ROOT / "data/processed/chroma")
            engine.build_index()
            engines[shape] = engine, resolve_ground_truth(questions, engine.chunks)
        engine, truths = engines[shape]
        collection = engine.collection_name
        config["experiments"].append(dict(asdict(experiment), collection=collection))
        cache = WORK / f"{fingerprint}-{experiment.name}-{collection}"
        cache.mkdir(exist_ok=True)
        answers = []
        for question in questions:
            path = cache / f"{question.id}-answer.json"
            if path.exists():
                saved = _read_json(path)
                result, error = _restore_answer(saved["result"]), saved["error"]
            else:
                hits = engine.search(question.question, strategy=experiment.strategy, top_k=5)
                error = None
                try:
                    result = answer_with_evidence(question.question, RankedHits(hits), generator,
                                                  strategy=experiment.strategy, max_tokens=args.max_tokens)
                except GenerationError as failure:
                    error = str(failure)
                    result = AnswerResult(ABSTENTION, tuple(hits))
                _write_json(path, {"result": asdict(result), "error": error})
            print(f"{experiment.name} generation {question.id}: {result.abstention_reason or result.status}",
                  flush=True)
            answers.append((question, result, error))
        batches.append((experiment, cache, truths, answers))

    all_rows, summaries = [], []
    for experiment, cache, truths, answers in batches:
        rows = []
        for question, result, error in answers:
            judgment = None
            if result.status == "answered":
                judgment = {}
                for key in RUBRICS:
                    path = cache / f"{question.id}-{key}.json"
                    if path.exists():
                        decision = _read_json(path)
                    else:
                        try:
                            decision = judge_dimension(judge, key, question, result)
                        except (GenerationError, ValueError) as failure:
                            decision = {"error": str(failure)}
                        _write_json(path, decision)
                    judgment[key] = decision
                print(f"{experiment.name} judgment {question.id}", flush=True)
            row = _row(experiment, question, truths[question.id], result, judgment, 5)
            row["generation_error"] = error
            if error:
                row["status"] = "generation_error"
            rows.append(row)
        summaries.append(rates(experiment, rows))
        all_rows.extend(rows)
    destination = WORK / f"single-{args.experiment}" if args.experiment else OUT
    export(destination, all_rows, summaries, config)


def main():
    os.environ.setdefault("HF_HOME", str(ROOT / "data/processed/huggingface"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("A", "B", "C"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--judge", default=DEFAULT_JUDGE)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    try:
        run(args)
    except (GenerationError, ValueError, OSError) as error:
        parser.exit(1, f"Remediation stopped: {error}\n")


if __name__ == "__main__":
    main()
