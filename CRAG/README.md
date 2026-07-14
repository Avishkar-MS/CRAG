<div align="center">

# 🔁 Corrective RAG (CRAG) With Websearch Fallback

### A self-reflective Retrieval-Augmented Generation system that grades its own retrieved documents, rewrites weak queries, and falls back to web search — so poor retrieval never silently ruins the answer.

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-cyclic%20workflows-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.138-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LM Studio](https://img.shields.io/badge/LM%20Studio-local%20LLM-FF6B6B)](https://lmstudio.ai/)
[![Chroma](https://img.shields.io/badge/Chroma-vector%20store-FFB000)](https://www.trychroma.com/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](#-license)

</div>

---

## 📖 Overview

Standard RAG pipelines have a critical blind spot: **they trust whatever the retriever returns.** If the vector search surfaces irrelevant chunks, the LLM happily generates a confident — and wrong — answer.

**Corrective RAG (CRAG)** closes that gap. Inspired by the [CRAG paper (Yan et al., 2024)](https://arxiv.org/abs/2401.15884), this system inserts a self-correction loop *before* generation:

1. **Retrieve** candidate chunks from a vector store.
2. **Grade** each chunk for relevance with an LLM (binary yes/no).
3. If relevant → **generate**. If not → **rewrite the query** and retry.
4. If rewrites are exhausted and retrieval still fails → **fall back to web search** instead of answering on weak context.

The entire control flow is modeled as a **cyclic state graph in LangGraph**, runs fully **locally via LM Studio** (no cloud LLM keys required), and is exposed both as a **CLI** and a **FastAPI service** with live Server-Sent Events streaming.

---

## ✨ Features

- 🧠 **Self-grading retrieval** — an LLM grader scores each retrieved chunk; one irrelevant chunk can't poison the context.
- ♻️ **Adaptive query rewriting** — failed retrievals trigger automatic query reformulation, anchored to the *original* question to prevent semantic drift.
- 🌐 **Web-search fallback** — when local knowledge runs dry, the system searches the web (pluggable: **DuckDuckGo** keyless or **Tavily**) rather than hallucinating.
- 🔒 **Circuit breaker** — a bounded rewrite loop (`MAX_REWRITE_CYCLES`) guarantees termination; no infinite cycles.
- 🪢 **Cyclic LangGraph workflow** — conditional edges route the flow dynamically based on grader verdicts.
- 🏠 **Fully local & offline-friendly** — LM Studio for chat, `sentence-transformers` for embeddings, Chroma for storage. No OpenAI/Anthropic keys needed.
- 🚀 **Dual interface** — ergonomic CLI *and* a production-style FastAPI service.
- 📡 **Live trace streaming** — watch the graph think node-by-node over SSE.
- 🔍 **Full observability** — `--verbose` mode prints every routing decision and grader verdict.

---

## 🏗️ Architecture

```
                                ┌─────────────────────────────────────┐
                                │                                     │
   user query ──▶  ┌─────────┐  │  ┌────────┐   grade?    ┌───────────┐
                   │RETRIEVER│──┴─▶│ GRADER │───[yes]────▶│ GENERATOR │──▶ answer
                   └─────────┘     └────────┘             └───────────┘
                        ▲              │ [no]                   ▲
                        │              ▼                        │
                        │       ┌────────────┐                 │
              (re-search)│      │  rewrites   │                 │
                        │       │  remaining? │                 │
                        │        ╱          ╲                   │
                   ┌──────────┐ ╱ yes     no ╲  ┌────────────┐  │
                   │ REWRITER │◀             ─▶│ WEB SEARCH  │──┘
                   └──────────┘  (budget spent) └────────────┘
```

| Node | Responsibility |
|------|----------------|
| **Retriever** | Top-`k` similarity search over the Chroma vector store |
| **Grader** | LLM grades each chunk yes/no; verdict is "yes" if *any* chunk is relevant (short-circuits on first hit) |
| **Rewriter** | Reformulates the original query when retrieval is poor (expands acronyms, adds synonyms, sharpens intent) |
| **Web Search** | Last-resort fallback when rewrites are exhausted; pulls fresh context from the web |
| **Generator** | Produces the final grounded answer using only the vetted context, with source citations |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| **Orchestration** | [LangGraph](https://langchain-ai.github.io/langgraph/) — stateful, cyclic agent workflows |
| **LLM runtime** | [LM Studio](https://lmstudio.ai/) — local OpenAI-compatible server |
| **LLM integration** | LangChain (`langchain`, `langchain-openai`, `langchain-community`) |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) — local, offline |
| **Vector store** | [Chroma](https://www.trychroma.com/) — persistent local DB |
| **Web search** | DuckDuckGo (`ddgs`) / Tavily (`langchain-tavily`) — pluggable |
| **API** | [FastAPI](https://fastapi.tiangolo.com/) + Uvicorn + `sse-starlette` (streaming) |
| **Language** | Python 3.13 |

---

## 📁 Project Structure

```
CRAG/
├── config.py              # Central config (models, paths, thresholds, API)
├── main.py                # CLI entrypoint: ingest / query (+ --verbose trace)
│
├── core/
│   └── engine.py          # Shared graph runner (reused by CLI + API)
│
├── graph/                 # The CRAG state machine
│   ├── state.py           #   CRAGState schema
│   ├── nodes.py           #   retriever · grader · rewriter · web_search · generator
│   ├── edges.py           #   grade_router (conditional routing logic)
│   └── builder.py         #   StateGraph assembly + compilation
│
├── prompts/               # Prompt templates (grader / rewriter / generator)
├── ingest/                # Ingestion pipeline: loader → chunker → embedder
├── vectorstore/           # Chroma wrapper + retriever
├── llm/                   # LM Studio chat + local embedding factories
├── websearch/             # Pluggable web-search fallback (DuckDuckGo / Tavily)
│
├── api/                   # FastAPI service
│   ├── app.py             #   /health · /query · /query/stream (SSE)
│   └── models.py          #   Pydantic request/response schemas
│
├── data/raw/              # Source documents to ingest
├── requirements.txt
└── .env.example           # Configuration template
```

---

## ⚙️ Prerequisites

- **Python 3.10+** (developed on 3.13)
- **[LM Studio](https://lmstudio.ai/)** with a chat model loaded and the local server running (default `http://localhost:1234`)
- ~500 MB disk for the embedding model (downloaded once, then cached)

---

## 🚀 Quick Start

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/CRAG.git
cd CRAG

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
```
Edit `.env` and set `CHAT_MODEL_NAME` to match the model name shown in LM Studio's **Models** panel. (Embeddings run locally — no extra model needed.)

### 3. Start LM Studio

Load a chat model in LM Studio and start the local server. Quick check:
```bash
curl http://localhost:1234/v1/models
```
> If you've enabled API authentication in LM Studio, paste the generated token into `LMSTUDIO_API_KEY` in `.env`.

### 4. Ingest documents

A synthetic sample doc is provided in `data/raw/`:
```bash
python main.py ingest --source data/raw
```

### 5. Ask a question

```bash
python main.py query "What is the refund policy?"

# Watch the corrective loop think, node-by-node:
python main.py query "Who won the most recent FIFA World Cup?" --verbose
```

---

## 💻 Usage

### CLI

```bash
# Ingest a folder of documents (.txt, .md, .pdf)
python main.py ingest --source data/raw

# Ask a question
python main.py query "How do warranty claims work?"

# Verbose mode — full node-by-node trace
python main.py query "..." --verbose
```

### 🌐 API Service

Run the same pipeline as an HTTP service:

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Then open the auto-generated **interactive docs at `http://localhost:8000/docs`**.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/health` | Liveness check |
| `POST` | `/query` | Synchronous JSON answer |
| `POST` | `/query/stream` | Server-Sent Events: live node trace + final answer |

**Synchronous query:**
```bash
curl -s localhost:8000/query \
  -H 'content-type: application/json' \
  -d '{"question":"What is the refund policy?"}' | jq
```

**Streaming query (live trace):**
```bash
curl -N localhost:8000/query/stream \
  -H 'content-type: application/json' \
  -d '{"question":"Who won the most recent FIFA World Cup?"}'
```

---

## 📤 Output

### Example 1 — Answer from local knowledge base

The grader finds the retrieved chunk relevant and routes straight to generation:

```text
$ python main.py query "What is the refund policy?" --verbose

--- CRAG trace ---------------------------------------------
[retriever]  retrieved 2 chunk(s)
             1. (data/raw/sample_refund_policy.md) # Acme Corp Customer Policies...
[grader]     verdict = YES  (relevant -> GENERATE)
[generator]  produced final answer
--- end trace ----------------------------------------------

============================================================
**Refund Policy**
- Customers may request a full refund within 30 days of purchase, provided
  the product is unused and in its original packaging.
- Refunds are processed to the original payment method within 5–7 business days.
- Digital products are non-refundable once the download link has been accessed.
============================================================
```

### Example 2 — Web-search fallback (knowledge not in corpus)

The grader rejects retrieval, the query is rewritten twice, then the system falls back to the web:

```text
$ python main.py query "Who won the most recent FIFA World Cup?" --verbose

--- CRAG trace ---------------------------------------------
[retriever]  retrieved 2 chunk(s)
[grader]     verdict = NO  (not relevant -> REWRITE)
[rewriter]   reformulated query -> 'Which country won the most recent FIFA World Cup tournament?'
             rewrite cycle #1
[retriever]  retrieved 2 chunk(s)
[grader]     verdict = NO  (not relevant -> REWRITE)
[rewriter]   reformulated query -> 'Which country won the latest FIFA World Cup tournament?'
             rewrite cycle #2
[retriever]  retrieved 2 chunk(s)
[grader]     verdict = NO  (not relevant -> REWRITE)
[web_search] FALLBACK: fetched 3 web result(s)
             1. https://en.wikipedia.org/wiki/FIFA_World_Cup
             2. https://en.wikipedia.org/wiki/List_of_FIFA_World_Cup_finals
[generator]  produced final answer
--- end trace ----------------------------------------------

============================================================
The most recent FIFA World Cup was won by Argentina in 2022.
============================================================
```

### Example 3 — API response (JSON)

```json
{
  "answer": "The most recent FIFA World Cup was won by **Argentina** in 2022.",
  "web_searched": true,
  "sources": [
    "https://en.wikipedia.org/wiki/List_of_FIFA_World_Cup_finals",
    "https://www.fifa.com/en/tournaments/mens/worldcup"
  ]
}
```

### Example 4 — SSE stream

```text
event: node
data: {"node": "retriever", "documents": 2}

event: node
data: {"node": "grader", "grade": "no"}

event: node
data: {"node": "rewriter", "current_query": "...", "rewrite_count": 1}

event: node
data: {"node": "web_search", "documents": 3}

event: answer
data: {"answer": "...", "web_searched": true, "sources": [...]}
```

---

## 🔧 Configuration

All settings live in `.env` (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `LMSTUDIO_BASE_URL` | `http://localhost:1234/v1` | LM Studio server endpoint |
| `LMSTUDIO_API_KEY` | `lm-studio` | API token (only if LM Studio auth is enabled) |
| `CHAT_MODEL_NAME` | `local-model` | Chat model name (match LM Studio) |
| `EMBED_MODEL_NAME` | `all-MiniLM-L6-v2` | Local embedding model |
| `SEARCH_PROVIDER` | `duckduckgo` | `duckduckgo` (keyless) or `tavily` |
| `TAVILY_API_KEY` | — | Required only if `SEARCH_PROVIDER=tavily` |
| `WEB_SEARCH_RESULTS` | `3` | Number of web results to fetch |
| `API_HOST` / `API_PORT` | `0.0.0.0` / `8000` | API bind address |

Tunable in `config.py`: `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K_RETRIEVAL`, `MAX_REWRITE_CYCLES`.

---

## 🗺️ Roadmap

Potential extensions (architecture already supports them):

- **Three-way grading** — Correct / Incorrect / Ambiguous routing (full CRAG paper fidelity)
- **Knowledge refinement** — decompose chunks into strips, keep only relevant sentences
- **Groundedness check** — verify the generated answer is supported by context (Self-RAG style)
- **Reranking** — cross-encoder reorder before grading
- **Hybrid retrieval** — dense + BM25 ensemble
- **Evaluation harness** — RAGAS metrics to tune chunking & retrieval
- **Chat UI** — Streamlit/Gradio front-end over the streaming API

---

## ⚠️ Notes

- Sample data in `data/raw/` is **synthetic**. Do not ingest sensitive/PII/PHI data.
- The web-search fallback sends the query to an external provider — avoid triggering it with sensitive data.

---

## 📜 License

Released under the MIT License. See [LICENSE](LICENSE) for details.

---

<div align="center">

**Built with LangGraph · LM Studio · FastAPI · Chroma**

⭐ If you find this project useful, consider giving it a star!

</div>
