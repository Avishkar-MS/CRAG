"""Load source documents from a directory into LangChain Document objects."""
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader

# Extensions handled by the plain text loader.
_TEXT_EXTS = {".txt", ".md", ".markdown"}


def load_documents(source_dir: Path) -> list[Document]:
    """Recursively load .pdf, .txt, and .md files under ``source_dir``."""
    source_dir = Path(source_dir)
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    docs: list[Document] = []
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())
        elif ext in _TEXT_EXTS:
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
        # silently skip unsupported file types

    return docs
