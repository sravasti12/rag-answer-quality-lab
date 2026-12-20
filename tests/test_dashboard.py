"""Exercise the dashboard with saved metrics and mocked local generation."""

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag_lab.generation import ABSTENTION, AnswerResult, Citation, GenerationError
from rag_lab.ingest import Chunk
from rag_lab.retrieval import SearchResult

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_reads_recorded_metrics():
    def faithfulness(path):
        with path.open(encoding="utf-8", newline="") as stream:
            return [f"{float(row['faithfulness']):.1%}" if row["faithfulness"] else "—"
                    for row in csv.DictReader(stream)]

    dashboard = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not dashboard.exception
    assert dashboard.dataframe[0].value["Faithfulness"].tolist() == faithfulness(
        ROOT / "results/remediation/results.csv")
    dashboard.radio[0].set_value("Historical baseline").run()
    assert not dashboard.exception
    assert dashboard.dataframe[0].value["Faithfulness"].tolist() == faithfulness(
        ROOT / "results/results.csv")


@pytest.fixture
def local_app(tmp_path, monkeypatch):
    path = tmp_path / "app.py"
    path.write_bytes((ROOT / "app.py").read_bytes())
    chunks = tmp_path / "data/processed/chunks.jsonl"
    chunks.parent.mkdir(parents=True)
    chunks.touch()
    monkeypatch.setattr("rag_lab.retrieval.RetrievalEngine", lambda *args: SimpleNamespace())
    return path


def test_dashboard_preserves_answer_and_original_retrieval_method(local_app, monkeypatch):
    hit = SearchResult(Chunk("doc", "rfc.html", "https://example.org/rfc", None, "chunk",
                             "An RFC passage."), 0.5)
    citation = Citation("S1", "chunk", "doc", "rfc.html", "https://example.org/rfc", None)
    calls = []

    def answer(question, engine, model, *, strategy, top_k):
        calls.append((question, strategy, top_k))
        return AnswerResult("An RFC passage. [S1]", (hit, hit), (citation,), "answered")

    monkeypatch.setattr("rag_lab.generation.answer_with_evidence", answer)
    dashboard = AppTest.from_file(str(local_app), default_timeout=30).run()
    dashboard.text_area[0].set_value("Which RFC?")
    dashboard.selectbox[0].set_value("Dense")
    dashboard.button[0].click().run()
    assert not dashboard.exception
    assert calls == [("Which RFC?", "dense", 5)]
    assert "An RFC passage. [S1]" in [block.value for block in dashboard.text]
    dashboard.selectbox[0].set_value("BM25").run()
    assert len(calls) == 1
    assert any("Dense · Top 5" in caption.value for caption in dashboard.caption)


def test_dashboard_distinguishes_abstention_from_service_error(local_app, monkeypatch):
    def answer(question, *args, **kwargs):
        if question == "Unavailable":
            raise GenerationError("Ollama is unavailable")
        return AnswerResult(ABSTENTION, (), abstention_reason="no_context")

    monkeypatch.setattr("rag_lab.generation.answer_with_evidence", answer)
    dashboard = AppTest.from_file(str(local_app), default_timeout=30).run()
    dashboard.text_area[0].set_value("Unknown")
    dashboard.button[0].click().run()
    assert not dashboard.exception
    assert "Abstained" in dashboard.warning[0].value
    dashboard.text_area[0].set_value("Unavailable")
    dashboard.button[0].click().run()
    assert not dashboard.exception
    assert dashboard.error[0].value == "Ollama is unavailable"
    assert not dashboard.warning
