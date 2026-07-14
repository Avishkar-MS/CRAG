"""Pluggable web-search provider for the CRAG fallback.

Exposes a single ``web_search(query) -> list[Document]`` function. Results are wrapped
as LangChain ``Document`` objects so they flow through the existing generator (which
renders ``metadata['source']`` as a citation) with no changes.

Provider is chosen via ``config.SEARCH_PROVIDER``:
    - "duckduckgo": keyless, uses the ``ddgs`` package (default)
    - "tavily":     higher quality, requires ``TAVILY_API_KEY``
"""
from langchain_core.documents import Document

from config import SEARCH_PROVIDER, WEB_SEARCH_RESULTS, TAVILY_API_KEY


def _duckduckgo(query: str, k: int) -> list[Document]:
    from ddgs import DDGS

    docs: list[Document] = []
    with DDGS() as ddgs:
        for hit in ddgs.text(query, max_results=k):
            body = hit.get("body", "") or hit.get("title", "")
            docs.append(
                Document(
                    page_content=body,
                    metadata={
                        "source": hit.get("href", "web"),
                        "title": hit.get("title", ""),
                    },
                )
            )
    return docs


def _tavily(query: str, k: int) -> list[Document]:
    if not TAVILY_API_KEY:
        raise RuntimeError(
            "SEARCH_PROVIDER=tavily but TAVILY_API_KEY is not set. "
            "Add it to your .env or switch SEARCH_PROVIDER to 'duckduckgo'."
        )
    from langchain_tavily import TavilySearch

    tool = TavilySearch(max_results=k, tavily_api_key=TAVILY_API_KEY)
    raw = tool.invoke({"query": query})
    results = raw.get("results", []) if isinstance(raw, dict) else raw
    return [
        Document(
            page_content=r.get("content", ""),
            metadata={"source": r.get("url", "web"), "title": r.get("title", "")},
        )
        for r in results
    ]


_PROVIDERS = {
    "duckduckgo": _duckduckgo,
    "tavily": _tavily,
}


def web_search(query: str, k: int = WEB_SEARCH_RESULTS) -> list[Document]:
    """Search the web with the configured provider and return Documents."""
    provider = _PROVIDERS.get(SEARCH_PROVIDER)
    if provider is None:
        raise ValueError(
            f"Unknown SEARCH_PROVIDER={SEARCH_PROVIDER!r}. "
            f"Valid options: {', '.join(_PROVIDERS)}."
        )
    return provider(query, k)
