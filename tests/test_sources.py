import json
from email.message import Message
from io import BytesIO
from pathlib import Path

import pytest

from rag_lab.sources import download


def test_download_and_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = tmp_path / "sources.json"
    urls = {
        "first.html": "https://example.org/first.html",
        "second.html": "https://example.org/second.html",
    }
    manifest.write_text(json.dumps(urls), encoding="utf-8")
    calls = []

    def open_source(url: str, timeout: int):
        calls.append(url)
        if url == urls["second.html"] and calls.count(url) == 1:
            raise OSError("temporary network failure")
        response = BytesIO(b"<p>Document</p>")
        response.headers = Message()
        response.headers["Content-Type"] = "text/html"
        return response

    monkeypatch.setattr("rag_lab.sources.urlopen", open_source)
    destination = tmp_path / "raw"
    with pytest.raises(ValueError, match="second.html"):
        download(manifest, destination)
    assert (destination / "first.html").read_bytes() == b"<p>Document</p>"
    assert not (destination / "second.html").exists()
    assert download(manifest, destination) == 2
    assert calls == [urls["first.html"], urls["second.html"], urls["second.html"]]
