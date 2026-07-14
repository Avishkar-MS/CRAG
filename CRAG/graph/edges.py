"""Conditional edge logic for the CRAG graph."""
import logging

from graph.state import CRAGState
from config import MAX_REWRITE_CYCLES

logger = logging.getLogger("crag")


def grade_router(state: CRAGState) -> str:
    """Decide where to go after grading.

    - "yes"                       -> generate
    - "no" but rewrite budget hit -> web search (last-resort fallback)
    - "no" with budget remaining  -> rewrite the query and retry
    """
    if state["grade"] == "yes":
        logger.info("grade_router: grade=YES -> route to GENERATOR")
        return "generator"

    if state["rewrite_count"] >= MAX_REWRITE_CYCLES:
        logger.info(
            "grade_router: grade=NO and rewrite budget exhausted "
            "(%d/%d) -> route to WEB_SEARCH fallback",
            state["rewrite_count"],
            MAX_REWRITE_CYCLES,
        )
        return "web_search"

    logger.info(
        "grade_router: grade=NO (rewrite %d/%d) -> route to REWRITER",
        state["rewrite_count"],
        MAX_REWRITE_CYCLES,
    )
    return "rewriter"
