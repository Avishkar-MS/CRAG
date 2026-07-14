"""Shared CRAG graph runner, reused by both the CLI and the API service.

Builds the compiled graph once (process-wide singleton) and exposes simple
sync / streaming entrypoints plus helpers to shape the result payload.
"""
from typing import Iterator

from langchain_core.documents import Document

from graph.builder import build_crag_graph

# LangGraph compiled graphs are stateless per invoke/stream call, so a single
# shared instance is safe across CLI runs and concurrent API requests.
_graph = None

# Final safety net on total node steps (covers retrieve -> rewrite x2 -> web_search -> generate).
_RUN_CONFIG = {"recursion_limit": 15}


def get_graph():
    """Build and memoize the compiled CRAG graph."""
    global _graph
    if _graph is None:
        _graph = build_crag_graph()
    return _graph


def build_initial_state(question: str) -> dict:
    """Construct the initial graph state for a question."""
    return {
        "query": question,
        "current_query": question,
        "documents": [],
        "grade": "",
        "answer": "",
        "rewrite_count": 0,
        "web_searched": False,
    }


def extract_sources(documents: list[Document]) -> list[str]:
    """Deduplicated list of source identifiers from the final documents."""
    seen: list[str] = []
    for doc in documents or []:
        src = doc.metadata.get("source", "unknown")
        if src not in seen:
            seen.append(src)
    return seen


def _result_from_state(final_state: dict) -> dict:
    """Shape a final graph state into the API/CLI result payload."""
    return {
        "answer": final_state.get("answer", ""),
        "web_searched": final_state.get("web_searched", False),
        "sources": extract_sources(final_state.get("documents", [])),
    }


def answer_question(question: str) -> dict:
    """Run a question through the graph and return {answer, web_searched, sources}."""
    final_state = get_graph().invoke(build_initial_state(question), config=_RUN_CONFIG)
    return _result_from_state(final_state)


def stream_question(question: str) -> Iterator[tuple[str, dict]]:
    """Yield (node_name, state_update) tuples as the graph executes."""
    for chunk in get_graph().stream(
        build_initial_state(question), config=_RUN_CONFIG, stream_mode="updates"
    ):
        for node, update in chunk.items():
            yield node, update
