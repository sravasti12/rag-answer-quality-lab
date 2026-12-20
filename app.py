"""Local Streamlit interface for RFC questions and recorded evaluations."""

import csv
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st
from chromadb.errors import ChromaError

from rag_lab.generation import (
    DEFAULT_MODEL, DEFAULT_URL, AnswerResult, GenerationError, OllamaChat, answer_with_evidence,
)
from rag_lab.retrieval import RetrievalEngine

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"
STRATEGIES = {"Hybrid": "hybrid", "Dense": "dense", "BM25": "bm25"}
FAILURE_CASES = {
    "A / q06 · Real excerpt, wrong operation": ("A", "q06"),
    "A / q34 · Private deployment question": ("A", "q34"),
    "B / q06 · Judge disagreement": ("B", "q06"),
    "C / q30 · Citation judgment missing": ("C", "q30"),
}


def _engine() -> RetrievalEngine:
    """Keep the initialized retriever in this browser session."""
    chunks = PROCESSED / "chunks.jsonl"
    signature = chunks.stat().st_mtime_ns
    cached = st.session_state.get("retriever")
    if cached is None or cached[0] != signature:
        cached = (signature, RetrievalEngine(chunks, PROCESSED / "chroma"))
        st.session_state["retriever"] = cached
    return cached[1]


def _source(document_name: str, source_url: str | None, page: int | None, label: str) -> None:
    st.text(f"{document_name} · Page {page}" if page is not None else document_name)
    if source_url and urlsplit(source_url).scheme in {"http", "https"}:
        st.link_button(label, source_url)


def _show_answer(result: AnswerResult, question: str, method: str, top_k: int, model: str) -> None:
    st.subheader("Answer")
    st.text(question)
    st.caption(f"{method} · Top {top_k} · {model}")
    if result.status == "abstained":
        reason = {
            "no_context": "Retrieval found no passages.",
            "insufficient_evidence": "The retrieved passages did not provide enough evidence.",
            "ambiguous_question": "The question needs more detail.",
            "invalid_model_output": "The model response failed evidence validation.",
            "truncated_output": "The model reached its response limit.",
        }.get(result.abstention_reason, "The answer was withheld.")
        st.warning(f"Abstained. {reason}")
    st.text(result.answer)

    if result.citations:
        st.subheader("Citations")
        for citation in result.citations:
            with st.container(border=True):
                st.text(f"[{citation.source_id}]")
                _source(citation.document_name, citation.source_url, citation.page_number,
                        f"Open cited source {citation.source_id}")

    st.subheader("Retrieved passages")
    if not result.retrieved:
        st.info("No passages were retrieved.")
    for rank, hit in enumerate(result.retrieved, 1):
        chunk = hit.chunk
        with st.expander(f"S{rank} · {chunk.document_name} · Score {hit.score:.4f}"):
            _source(chunk.document_name, chunk.source_url, chunk.page_number,
                    f"Open retrieved source S{rank}")
            st.text(chunk.text)


def _ask() -> None:
    with st.form("question_form"):
        question = st.text_area("Question", placeholder="What does invalid_grant mean in OAuth 2.0?")
        left, right = st.columns(2)
        method = left.selectbox("Retrieval method", list(STRATEGIES))
        top_k = right.number_input("Top K", min_value=1, max_value=10, value=5)
        with st.expander("Model settings"):
            model = st.text_input("Ollama model", value=DEFAULT_MODEL)
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted:
        st.session_state.pop("last_answer", None)
        if not question.strip():
            st.warning("Enter a question.")
        else:
            try:
                with st.spinner("Retrieving passages and querying local Ollama…"):
                    result = answer_with_evidence(
                        question, _engine(), OllamaChat(model.strip(),
                                                       os.getenv("RAG_OLLAMA_URL", DEFAULT_URL)),
                        strategy=STRATEGIES[method], top_k=top_k,
                    )
                st.session_state["last_answer"] = (result, question, method, top_k, model.strip())
            except FileNotFoundError:
                st.error("Corpus files are missing. Download and ingest the documents first.")
            except (GenerationError, ChromaError, ValueError, OSError) as error:
                st.error(str(error))
    if "last_answer" in st.session_state:
        _show_answer(*st.session_state["last_answer"])


def _metric(value: str | None, *, decimal: bool = False) -> str:
    if value is None or not value:
        return "—"
    number = float(value)
    return f"{number:.3f}" if decimal else f"{number:.1%}"


def _show_failure_cases() -> None:
    st.subheader("Representative failure cases")
    label = st.selectbox("Case", list(FAILURE_CASES))
    run, question_id = FAILURE_CASES[label]
    try:
        with (RESULTS / "remediation/details.jsonl").open(encoding="utf-8") as stream:
            rows = (json.loads(line) for line in stream)
            result = next((row for row in rows if row["experiment"] == run
                           and row["question_id"] == question_id), None)
    except (OSError, ValueError):
        st.info("The remediation case records are unavailable.")
        return
    if result is None:
        st.info("This case is absent from the saved run.")
        return
    st.text(result["question"])
    st.caption("Reference answer")
    st.text(result["expected"])
    st.caption("Recorded answer")
    st.text(result["answer"])
    st.caption("Ranked documents")
    st.text("\n".join(f"S{row['rank']} · {row['document_name']}" for row in result["retrieved"]))
    if result["judgment"]:
        with st.expander("Judge decisions", expanded=True):
            for key, decision in result["judgment"].items():
                if "error" in decision:
                    message = f"Unavailable · {decision['error']}"
                else:
                    status = "Pass" if decision["passed"] else "Fail"
                    message = f"{status} · {decision['reason']}"
                st.caption(key.replace("_", " ").capitalize())
                st.text(message)


def _evaluation() -> None:
    st.subheader("Experiment results")
    version = st.radio("Results version", ("Remediation", "Historical baseline"), horizontal=True)
    path = RESULTS / "results.csv" if version == "Historical baseline" else RESULTS / "remediation/results.csv"
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except OSError:
        st.info("Saved evaluation results are unavailable. Run an experiment to generate them.")
        return
    if not rows:
        st.info("The saved results contain no completed configurations.")
        return
    table = []
    for row in rows:
        table.append({
            "Run": row["experiment"],
            "Retrieval": row["strategy"].capitalize(),
            "Size / overlap": f"{row['chunk_size']} / {row['overlap']}",
            "Hit rate": _metric(row.get("hit_rate_at_k")),
            "Recall": _metric(row.get("recall_at_k")),
            "MRR": _metric(row.get("mrr_at_k"), decimal=True),
            "Evidence hit": _metric(row.get("evidence_hit_rate_at_k")),
            "Faithfulness": _metric(row.get("faithfulness")),
            "Relevance": _metric(row.get("answer_relevance")),
            "Citation correctness": _metric(row.get("citation_correctness")),
            "Coverage": _metric(row.get("answerable_coverage")),
            "Correct abstention": _metric(row.get("correct_abstention_rate")),
            "Fully judged": int(row["judged_answers"]),
        })
    st.caption(f"Top {rows[0]['top_k']} · {rows[0]['questions']} questions per configuration")
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Retrieval metrics use answerable questions. Answer quality scores are estimates "
               "from the local judge. The historical run used a different generator and judge protocol.")
    _show_failure_cases()


def main() -> None:
    st.set_page_config(page_title="RAG Answer Quality Lab", layout="wide")
    os.environ.setdefault("HF_HOME", str(PROCESSED / "huggingface"))
    st.title("RAG Answer Quality Lab")
    st.caption("Developer documentation intelligence · 22 RFCs on HTTP, OAuth, JSON, and related protocols")
    ask, evaluation = st.tabs(("Ask the corpus", "Evaluation"))
    with ask:
        _ask()
    with evaluation:
        _evaluation()


if __name__ == "__main__":
    main()
