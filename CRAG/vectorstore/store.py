"""Chroma vector store wrapper (persistent, local)."""
from langchain_chroma import Chroma

from llm.client import get_embeddings
from config import CHROMA_PERSIST_DIR, COLLECTION_NAME, TOP_K_RETRIEVAL


def get_vectorstore() -> Chroma:
    """Load (or lazily create) the persistent Chroma collection."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_PERSIST_DIR),
    )


def get_retriever(k: int = TOP_K_RETRIEVAL):
    """Return a similarity retriever over the collection."""
    return get_vectorstore().as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
