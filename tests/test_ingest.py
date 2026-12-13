import json
from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from rag_lab.ingest import ingest, load_sections, split_text


@pytest.mark.parametrize(("filename", "content", "expected"), [
    ("sample.md", "# Head\n\nA **strong** word.", "Head\n\nA strong word."),
    ("sample.html", "<nav>Menu</nav><p>Use <code>GET</code>.&nbsp; OK</p>", "Use GET. OK"),
    ("sample.md", "Cafe\u0301\n\nText", "Café\n\nText"),
])
def test_text_loaders(tmp_path: Path, filename: str, content: str, expected: str):
    path = tmp_path / filename
    path.write_text(content, encoding="utf-8")
    assert list(load_sections(path)) == [(None, expected)]


def test_pdf_metadata(tmp_path: Path):
    root = tmp_path / "raw"
    root.mkdir()
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    page = writer.add_blank_page(100, 100)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 10 20 Td (Second page) Tj ET")
    page[NameObject("/Contents")] = stream
    writer.write(root / "sample.pdf")
    output = tmp_path / "chunks.jsonl"
    assert ingest(root, output) == (1, 1)
    row = json.loads(output.read_text(encoding="utf-8"))
    assert row["page_number"] == 2
    assert row["document_name"] == "sample.pdf"
    assert row["source_url"] is None
    assert row["text"] == "Second page"


def test_deterministic_ids_and_source(tmp_path: Path):
    root = tmp_path / "raw"
    root.mkdir()
    (root / "rfc.html").write_text("<p>abcdefghijklmno</p>", encoding="utf-8")
    manifest = tmp_path / "sources.json"
    source = "https://example.org/rfc.html"
    manifest.write_text(json.dumps({"rfc.html": source}), encoding="utf-8")
    output = tmp_path / "chunks.jsonl"
    assert ingest(root, output, manifest, 10, 2) == (1, 2)
    original = output.read_bytes()
    ingest(root, output, manifest, 10, 2)
    assert output.read_bytes() == original
    first, second = [json.loads(line) for line in original.splitlines()]
    assert first["source_url"] == second["source_url"] == source
    assert first["document_id"] == second["document_id"]
    assert first["chunk_id"] != second["chunk_id"]
    assert first["page_number"] is None


@pytest.mark.parametrize(("text", "size", "overlap", "expected"), [
    ("", 5, 1, []),
    ("abcde", 5, 1, ["abcde"]),
    ("abcdefgh", 5, 2, ["abcde", "defgh"]),
    ("abcdef", 3, 2, ["abc", "bcd", "cde", "def"]),
    ("abcdefgh", 4, 0, ["abcd", "efgh"]),
    ("abcdef\n\nghijkl mnop", 13, 0, ["abcdef", "ghijkl mnop"]),
])
def test_chunk_boundaries(text: str, size: int, overlap: int, expected: list[str]):
    assert list(split_text(text, size, overlap)) == expected


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (5, -1), (5, 5), (5, 6)])
def test_invalid_chunk_settings(size: int, overlap: int):
    with pytest.raises(ValueError, match="chunk_size"):
        list(split_text("abc", size, overlap))


@pytest.mark.parametrize(("name", "content", "message"), [
    ("empty.md", b"", "No extractable text"),
    ("broken.pdf", b"bad pdf", "broken.pdf"),
    ("broken.md", b"\xff", "broken.md"),
])
def test_failed_ingestion_keeps_existing_output(
    tmp_path: Path, name: str, content: bytes, message: str
):
    (tmp_path / name).write_bytes(content)
    output = tmp_path / "chunks.jsonl"
    output.write_bytes(b"previous data")
    with pytest.raises(ValueError, match=message):
        ingest(tmp_path, output)
    assert output.read_bytes() == b"previous data"


def test_unsupported_file(tmp_path: Path):
    with pytest.raises(ValueError, match="unsupported extension"):
        list(load_sections(tmp_path / "sample.txt"))


def test_missing_manifest_source(tmp_path: Path):
    manifest = tmp_path / "sources.json"
    manifest.write_text('{"missing.html": "https://example.org/missing.html"}',
                        encoding="utf-8")
    with pytest.raises(ValueError, match="missing.html"):
        ingest(tmp_path, tmp_path / "chunks.jsonl", manifest)
