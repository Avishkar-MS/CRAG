"""End-to-end ingestion: load -> chunk -> embed -> persist into Chroma."""
from pathlib import Path

from llm.client import get_embeddings
from config import CHROMA_PERSIST_DIR, COLLECTION_NAME
from ingest.loader import load_documents
from ingest.chunker import chunk_documents


def ingest(source_dir: Path) -> int:
    """Index every supported document under ``source_dir`` into Chroma.

    Returns the number of chunks indexed.
    """
    # Imported here so this module stays importable even before deps install.
    from langchain_chroma import Chroma

    docs = load_documents(Path(source_dir))
    if not docs:
        print(f"No documents found in {source_dir}.")
        return 0

    chunks = chunk_documents(docs)

    CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_PERSIST_DIR),
    )
    print(f"Indexed {len(chunks)} chunks from {len(docs)} source documents.")
    return len(chunks)
