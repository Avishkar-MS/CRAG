"""LLM and embedding client factories.

Chat completions are served by LMstudio's local OpenAI-compatible server.
Embeddings run locally via sentence-transformers (offline, no LMstudio slot needed).
"""
import logging

from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

# Quiet the benign "unauthenticated requests to the HF Hub" notice. The embedding
# model is public and cached after first download; a token only raises rate limits.
# Set HF_TOKEN in your environment if you want authenticated downloads instead.
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

from config import (
    LMSTUDIO_BASE_URL,
    LMSTUDIO_API_KEY,
    CHAT_MODEL_NAME,
    EMBED_MODEL_NAME,
)

# Cache the embedding model so the weights load only once per process.
_embeddings: HuggingFaceEmbeddings | None = None


def get_chat_llm(temperature: float = 0.0) -> ChatOpenAI:
    """Return a ChatOpenAI client pointed at the local LMstudio server."""
    return ChatOpenAI(
        base_url=LMSTUDIO_BASE_URL,
        api_key=LMSTUDIO_API_KEY,
        model=CHAT_MODEL_NAME,
        temperature=temperature,
    )


def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a cached local sentence-transformers embedding model."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)
    return _embeddings
