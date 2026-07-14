"""Central configuration for the CRAG system."""
from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()

# --- LMstudio (chat) ---------------------------------------------------------
LMSTUDIO_BASE_URL = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
LMSTUDIO_API_KEY = os.getenv("LMSTUDIO_API_KEY", "lm-studio")  # any non-empty string
CHAT_MODEL_NAME = os.getenv("CHAT_MODEL_NAME", "local-model")

# --- Embeddings (local sentence-transformers) --------------------------------
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")

# --- Vector store ------------------------------------------------------------
CHROMA_PERSIST_DIR = Path(__file__).parent / "vectorstore" / "chroma_db"
COLLECTION_NAME = "crag_docs"

# --- Retrieval / chunking ----------------------------------------------------
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K_RETRIEVAL = 4

# --- CRAG loop control -------------------------------------------------------
MAX_REWRITE_CYCLES = 2  # circuit breaker to prevent infinite retrieval loops

# --- Web-search fallback (A1) ------------------------------------------------
# Used only when retrieval stays poor after MAX_REWRITE_CYCLES rewrites.
SEARCH_PROVIDER = os.getenv("SEARCH_PROVIDER", "duckduckgo")  # "duckduckgo" | "tavily"
WEB_SEARCH_RESULTS = int(os.getenv("WEB_SEARCH_RESULTS", "3"))
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# --- API service (E1) --------------------------------------------------------
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
