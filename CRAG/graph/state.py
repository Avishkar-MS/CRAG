"""LangGraph state schema for the CRAG workflow."""
from typing import TypedDict

from langchain_core.documents import Document


class CRAGState(TypedDict):
    """State threaded through the CRAG graph.

    Attributes:
        query:          Original user question (never mutated after init).
        current_query:  Active query sent to the retriever; may be rewritten.
        documents:      Chunks retrieved in the current cycle (replaced, not accumulated).
        grade:          Grader verdict: "yes" or "no".
        answer:         Final generated answer.
        rewrite_count:  Number of rewrite cycles so far (circuit breaker).
        web_searched:   True once the web-search fallback supplied the context.
    """

    query: str
    current_query: str
    documents: list[Document]
    grade: str
    answer: str
    rewrite_count: int
    web_searched: bool
