"""FastAPI service exposing the CRAG system.

Endpoints:
    GET  /health        - liveness check
    POST /query         - synchronous answer (JSON)
    POST /query/stream  - Server-Sent Events: live node trace + final answer

Run:  uvicorn api.app:app --host 0.0.0.0 --port 8000
"""
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from sse_starlette.sse import EventSourceResponse
from starlette.concurrency import iterate_in_threadpool

from api.models import QueryRequest, QueryResponse
from core.engine import answer_question, get_graph, stream_question, extract_sources
from config import API_HOST, API_PORT

logger = logging.getLogger("crag.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm the graph (loads embedding model + compiles) once at startup.
    get_graph()
    yield


app = FastAPI(title="CRAG Service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    result = answer_question(req.question)
    return QueryResponse(**result)


@app.post("/query/stream")
async def query_stream(req: QueryRequest) -> EventSourceResponse:
    async def event_generator():
        # Stream the sync graph generator from a threadpool.
        latest: dict = {}
        async for node, update in iterate_in_threadpool(stream_question(req.question)):
            payload = {"node": node}
            if node in ("retriever", "web_search"):
                payload["documents"] = len(update.get("documents", []))
            elif node == "grader":
                payload["grade"] = update.get("grade")
            elif node == "rewriter":
                payload["current_query"] = update.get("current_query")
                payload["rewrite_count"] = update.get("rewrite_count")
            elif node == "generator":
                payload["answer_chars"] = len(update.get("answer", ""))
            yield {"event": "node", "data": json.dumps(payload)}

            # Track state needed to build the final answer payload.
            if "answer" in update:
                latest["answer"] = update["answer"]
            if "web_searched" in update:
                latest["web_searched"] = update["web_searched"]
            if "documents" in update:
                latest["sources"] = extract_sources(update["documents"])

        result = {
            "answer": latest.get("answer", ""),
            "web_searched": latest.get("web_searched", False),
            "sources": latest.get("sources", []),
        }
        yield {"event": "answer", "data": json.dumps(result)}

    return EventSourceResponse(event_generator())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.app:app", host=API_HOST, port=API_PORT)
