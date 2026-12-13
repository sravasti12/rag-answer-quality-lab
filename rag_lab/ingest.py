"""Load documents and write citation-ready chunks as JSON Lines."""

import argparse
import hashlib
import json
import re
import tempfile
import unicodedata
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from .sources import read_manifest

EXTENSIONS = {".pdf", ".md", ".markdown", ".html", ".htm"}
SEPARATORS = ("\n\n", "\n", " ")


@dataclass(frozen=True)
class Chunk:
    """A text passage and its citation metadata."""

    document_id: str
    document_name: str
    source_url: str | None
    page_number: int | None
    chunk_id: str
    text: str


def clean_text(text: str) -> str:
    """Normalize Unicode and whitespace while retaining paragraph breaks."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def html_text(html: str) -> str:
    """Keep inline text together and add breaks between structural blocks."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select("head, script, style, nav, footer, noscript, .pilcrow"):
        tag.decompose()
    body = soup.find("main") or soup.find("article") or soup.body or soup
    for tag in body.find_all(["p", "div", "section", "li", "pre", "blockquote",
                              "dt", "dd", "tr", "h1", "h2", "h3", "h4", "h5", "h6"]):
        tag.append("\n\n")
    for tag in body.find_all("br"):
        tag.replace_with("\n")
    for tag in body.find_all(["th", "td"]):
        tag.append(" ")
    return body.get_text()


def load_sections(path: Path) -> Iterator[tuple[int | None, str]]:
    """Yield cleaned text with one-based page numbers for PDFs."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            with path.open("rb") as stream:
                reader = PdfReader(stream)
                if reader.is_encrypted:
                    raise ValueError("encrypted PDFs are unsupported")
                for number, page in enumerate(reader.pages, start=1):
                    yield number, clean_text(page.extract_text() or "")
        elif suffix in EXTENSIONS:
            content = path.read_text(encoding="utf-8-sig")
            if suffix in {".md", ".markdown"}:
                content = MarkdownIt("commonmark").render(content)
            yield None, clean_text(html_text(content))
        else:
            raise ValueError(f"unsupported extension {suffix!r}")
    except (OSError, PyPdfError, UnicodeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def _boundary(text: str, lower: int, upper: int, level: int = 0) -> int:
    """Recursively fall back from paragraph to line to word to character."""
    if level == len(SEPARATORS):
        return upper
    separator = SEPARATORS[level]
    position = text.rfind(separator, lower, upper)
    if position != -1:
        return position + len(separator)
    return _boundary(text, lower, upper, level + 1)


def _validate_window(size: int, overlap: int) -> None:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("require chunk_size > 0 and 0 <= overlap < chunk_size")


def split_text(text: str, chunk_size: int = 500, overlap: int = 100) -> Iterator[str]:
    """Split normalized text into bounded windows that overlap in source characters."""
    _validate_window(chunk_size, overlap)
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Leave room for new text after the overlap even at a nearby break.
            lower = start + max(overlap + 1, chunk_size // 2)
            end = _boundary(text, lower, end)
        passage = text[start:end].strip()
        if passage:
            yield passage
        if end == len(text):
            break
        start = end - overlap


def _id(*parts: object) -> str:
    payload = json.dumps(parts, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def ingest(root: Path, output: Path, manifest: Path | None = None,
           chunk_size: int = 500, overlap: int = 100) -> tuple[int, int]:
    """Write a complete corpus atomically and return document and chunk counts."""
    _validate_window(chunk_size, overlap)
    if not root.is_dir():
        raise ValueError(f"Document directory does not exist: {root}")
    sources = read_manifest(manifest) if manifest else {}
    paths = sorted(path for path in root.rglob("*")
                   if path.is_file() and path.suffix.lower() in EXTENSIONS)
    relative_paths = {path.relative_to(root).as_posix() for path in paths}
    missing = sources.keys() - relative_paths
    if missing:
        raise ValueError(f"Missing manifest documents: {', '.join(sorted(missing))}")
    if not paths:
        raise ValueError(f"No supported documents in {root}")
    if output.suffix.lower() != ".jsonl":
        raise ValueError("Output filename must end in .jsonl")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    documents = chunks = 0
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            for path in paths:
                relative = path.relative_to(root).as_posix()
                source = sources.get(relative)
                document_id = _id("url", source) if source else _id("path", relative)
                count_before = chunks
                for page, text in load_sections(path):
                    for index, passage in enumerate(split_text(text, chunk_size, overlap)):
                        chunk = Chunk(document_id, path.name, source, page,
                                      _id(document_id, page, index, chunk_size, overlap, passage),
                                      passage)
                        stream.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
                        chunks += 1
                documents += int(chunks > count_before)
        if not chunks:
            raise ValueError("No extractable text in the document collection")
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return documents, chunks


def main() -> None:
    """Run ingestion from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=100)
    args = parser.parse_args()
    try:
        documents, chunks = ingest(args.input, args.output, args.manifest,
                                   args.chunk_size, args.overlap)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Wrote {chunks} chunks from {documents} documents to {args.output}")


if __name__ == "__main__":
    main()
