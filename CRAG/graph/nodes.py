"""Node functions for the CRAG graph.

Each node takes the full ``CRAGState`` and returns a partial dict of updates.
"""
import json
import logging
import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm.client import get_chat_llm
from vectorstore.store import get_retriever
from graph.state import CRAGState
from prompts.grader import GRADER_SYSTEM, GRADER_HUMAN
from prompts.rewriter import REWRITER_SYSTEM, REWRITER_HUMAN
from prompts.generator import GENERATOR_SYSTEM, GENERATOR_HUMAN

logger = logging.getLogger("crag")


def _parse_json_grade(raw: str) -> str:
    """Extract 'yes'/'no' from a grader response, tolerant of extra text."""
    # Try strict JSON first.
    try:
        obj = json.loads(raw.strip())
        if isinstance(obj, dict) and "relevant" in obj:
            return "yes" if str(obj["relevant"]).strip().lower() == "yes" else "no"
    except (json.JSONDecodeError, ValueError):
        pass

    # Fallback: find a {"relevant": "..."} object anywhere in the text.
    match = re.search(r'"relevant"\s*:\s*"(yes|no)"', raw, re.IGNORECASE)
    if match:
        return match.group(1).lower()

    # Last resort: bare keyword scan.
    return "yes" if re.search(r"\byes\b", raw, re.IGNORECASE) else "no"


def retriever_node(state: CRAGState) -> dict:
    """Retrieve top-k chunks for the current (possibly rewritten) query."""
    retriever = get_retriever()
    docs = retriever.invoke(state["current_query"])
    logger.info("retriever: query=%r -> %d docs", state["current_query"], len(docs))
    return {"documents": docs}


def grader_node(state: CRAGState) -> dict:
    """Grade each retrieved chunk; verdict is 'yes' if any chunk is relevant."""
    llm = get_chat_llm(temperature=0.0)
    chain = (
        ChatPromptTemplate.from_messages(
            [("system", GRADER_SYSTEM), ("human", GRADER_HUMAN)]
        )
        | llm
        | StrOutputParser()
    )

    verdict = "no"
    for doc in state["documents"]:
        raw = chain.invoke(
            {"question": state["current_query"], "document": doc.page_content}
        )
        if _parse_json_grade(raw) == "yes":
            verdict = "yes"
            break  # one relevant chunk is enough to proceed

    logger.info("grader: verdict=%s", verdict)
    return {"grade": verdict}


def rewriter_node(state: CRAGState) -> dict:
    """Reformulate the ORIGINAL query to improve retrieval, and bump the counter."""
    llm = get_chat_llm(temperature=0.3)
    chain = (
        ChatPromptTemplate.from_messages(
            [("system", REWRITER_SYSTEM), ("human", REWRITER_HUMAN)]
        )
        | llm
        | StrOutputParser()
    )

    # Always rewrite from the original query to avoid semantic drift across cycles.
    new_query = chain.invoke({"query": state["query"]}).strip()
    logger.info("rewriter: %r -> %r", state["query"], new_query)
    return {
        "current_query": new_query,
        "rewrite_count": state["rewrite_count"] + 1,
    }


def web_search_node(state: CRAGState) -> dict:
    """Last-resort fallback: search the web when local retrieval stays poor.

    Replaces the weak local documents with web results (wrapped as Documents),
    using the most-refined query. The generator then answers from these.
    """
    from websearch.search import web_search

    docs = web_search(state["current_query"])
    logger.info(
        "web_search: query=%r -> %d web result(s)", state["current_query"], len(docs)
    )
    return {"documents": docs, "web_searched": True}


def generator_node(state: CRAGState) -> dict:
    """Generate the final answer from the (graded) retrieved context."""
    if state["documents"]:
        context = "\n\n---\n\n".join(
            f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
            for doc in state["documents"]
        )
    else:
        context = "(No relevant documents were found.)"

    llm = get_chat_llm(temperature=0.2)
    chain = (
        ChatPromptTemplate.from_messages(
            [("system", GENERATOR_SYSTEM), ("human", GENERATOR_HUMAN)]
        )
        | llm
        | StrOutputParser()
    )

    answer = chain.invoke({"context": context, "question": state["query"]})
    logger.info("generator: produced %d chars", len(answer))
    return {"answer": answer}
