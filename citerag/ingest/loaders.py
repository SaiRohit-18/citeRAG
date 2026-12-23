"""Load PDF, Markdown and text files into Documents."""

from pathlib import Path

from citerag.models import Document

SUPPORTED = {".pdf", ".md", ".markdown", ".txt"}


def load_file(path: Path, root: Path | None = None) -> list[Document]:
    source = str(path.relative_to(root)) if root else path.name
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        docs = []
        for i, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(Document(text=text, source=source, page=i))
        return docs

    if suffix in SUPPORTED:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        return [Document(text=text, source=source)] if text else []

    return []


def load_directory(directory: str | Path) -> list[Document]:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Not a directory: {root}")
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            docs.extend(load_file(path, root))
    return docs
