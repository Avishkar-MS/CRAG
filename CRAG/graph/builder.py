"""Assemble and compile the CRAG LangGraph workflow.

Topology:
    retriever -> grader -> [grade_router] -> generator -> END
                              |  |     ^
              (budget spent)  |  v     |
                 web_search <-+  rewriter --> retriever   (cycle)
                     |
                     +--> generator
"""
from langgraph.graph import StateGraph, END

from graph.state import CRAGState
from graph.nodes import (
    retriever_node,
    grader_node,
    rewriter_node,
    web_search_node,
    generator_node,
)
from graph.edges import grade_router


def build_crag_graph():
    """Build and compile the CRAG state graph."""
    builder = StateGraph(CRAGState)

    builder.add_node("retriever", retriever_node)
    builder.add_node("grader", grader_node)
    builder.add_node("rewriter", rewriter_node)
    builder.add_node("web_search", web_search_node)
    builder.add_node("generator", generator_node)

    builder.set_entry_point("retriever")
    builder.add_edge("retriever", "grader")
    builder.add_edge("rewriter", "retriever")  # loop back after a rewrite
    builder.add_edge("web_search", "generator")  # fallback feeds the generator

    builder.add_conditional_edges(
        "grader",
        grade_router,
        {
            "generator": "generator",
            "rewriter": "rewriter",
            "web_search": "web_search",
        },
    )

    builder.add_edge("generator", END)

    return builder.compile()
