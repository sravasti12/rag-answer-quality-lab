# RAG Answer Quality Lab — Developer Documentation Intelligence

This project will measure whether a retrieval-augmented Q&A system finds relevant sources and answers faithfully. Phase 1 builds the corpus and document ingestion.

## Setup on Windows 11

From the repository root in PowerShell, with Python 3.12 installed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Download and ingest the corpus

```powershell
.\.venv\Scripts\python.exe -m rag_lab.sources
.\.venv\Scripts\python.exe -m rag_lab.ingest --manifest data/sources.json
```

The [source manifest](data/sources.json) lists 22 published RFCs about HTTP, JSON APIs, URIs, WebSockets, and OAuth. RFC Editor hosts the original documents with their author credits and copyright notices. The downloader reports failed URLs and skips existing nonempty files on repeat runs. Downloaded originals and generated chunks are ignored by Git.

To ingest your own PDF, UTF-8 Markdown, or UTF-8 HTML documents, supply a directory. Its supported files are discovered recursively. Omit the manifest when source URLs are unavailable.

```powershell
.\.venv\Scripts\python.exe -m rag_lab.ingest --input path\to\documents --output data/processed/custom.jsonl --chunk-size 300 --overlap 50
```

## How ingestion works

1. Extract each PDF page independently, render Markdown to HTML, and strip HTML markup and common navigation elements.
2. Normalize Unicode and whitespace while retaining paragraph breaks.
3. Within each character window, look for a paragraph break, then a line break, then a space. If none fits, split at the character limit. The next window starts `overlap` source characters before the previous boundary. Trimming whitespace can reduce the overlap visible in the output.
4. Write one UTF-8 JSON object per line with `text`, `document_id`, `document_name`, `source_url`, `page_number`, and `chunk_id`. Missing URLs and page numbers are `null`. PDF page numbers start at 1.

Defaults are 500 characters and 100 characters of overlap. Document IDs are derived from the source URL or the input-relative path. Chunk IDs also incorporate the page, ordinal, configuration, and text. Identical inputs and settings produce identical output. Ingestion skips empty sections and reports an error if the entire collection yields no text. Scanned PDFs require OCR before ingestion. HTML extraction uses the file contents and does not execute JavaScript.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
