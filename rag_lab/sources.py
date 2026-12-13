"""Read the local corpus manifest and download published source documents."""

import argparse
import json
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen


def read_manifest(path: Path) -> dict[str, str]:
    """Map unique file names to HTTPS source URLs."""
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"{path}: expected a nonempty object mapping filenames to URLs")
    for filename, url in entries.items():
        if (Path(filename).name != filename or "/" in filename or "\\" in filename
                or Path(filename).suffix != ".html"):
            raise ValueError(f"{path}: invalid HTML filename {filename!r}")
        if not isinstance(url, str):
            raise ValueError(f"{path}: expected a URL for {filename}")
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname:
            raise ValueError(f"{path}: expected an HTTPS URL for {filename}")
    if len(set(entries.values())) != len(entries):
        raise ValueError(f"{path}: duplicate source URLs")
    return entries


def download(manifest: Path, destination: Path) -> int:
    """Download missing HTML files and report all failed sources."""
    sources = read_manifest(manifest)
    destination.mkdir(parents=True, exist_ok=True)
    failures = []
    for filename, url in sources.items():
        target = destination / filename
        if target.is_file() and target.stat().st_size:
            continue
        temporary = None
        try:
            with urlopen(url, timeout=30) as response:
                if response.headers.get_content_type() != "text/html":
                    raise ValueError("expected an HTML response")
                content = response.read()
            if not content.strip():
                raise ValueError("empty response")
            with tempfile.NamedTemporaryFile(dir=destination, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(content)
            temporary.replace(target)
        except (OSError, ValueError) as error:
            failures.append(f"{filename} ({url}): {error}")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    if failures:
        raise ValueError("Corpus download failed:\n" + "\n".join(failures))
    return len(sources)


def main() -> None:
    """Fetch the curated source files from their publishers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/sources.json"))
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    try:
        count = download(args.manifest, args.output)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"{count} source documents available in {args.output}")


if __name__ == "__main__":
    main()
