"""CLI entrypoint for the CRAG system.

Usage:
    python main.py ingest --source data/raw
    python main.py query "What is the refund policy?"
    python main.py query "..." --verbose        # show node-by-node trace
    python main.py --verbose query "..."         # (either position works)
"""
import argparse
import logging
from pathlib import Path

from core.engine import answer_question, stream_question
from ingest.embedder import ingest


def _print_step(node: str, update: dict) -> None:
    """Pretty-print one node's contribution to the state as the graph streams."""
    if node == "retriever":
        docs = update.get("documents", [])
        print(f"\n[retriever]  retrieved {len(docs)} chunk(s)")
        for i, d in enumerate(docs, 1):
            src = d.metadata.get("source", "unknown")
            preview = d.page_content.replace("\n", " ")[:90]
            print(f"             {i}. ({src}) {preview}...")
    elif node == "grader":
        verdict = update.get("grade", "?").upper()
        decision = "relevant -> GENERATE" if verdict == "YES" else "not relevant -> REWRITE"
        print(f"\n[grader]     verdict = {verdict}  ({decision})")
    elif node == "rewriter":
        print(f"\n[rewriter]   reformulated query -> {update.get('current_query')!r}")
        print(f"             rewrite cycle #{update.get('rewrite_count')}")
    elif node == "web_search":
        docs = update.get("documents", [])
        print(f"\n[web_search] FALLBACK: fetched {len(docs)} web result(s)")
        for i, d in enumerate(docs, 1):
            print(f"             {i}. {d.metadata.get('source', 'web')}")
    elif node == "generator":
        print("\n[generator]  produced final answer")


def run_query(question: str, verbose: bool = False) -> str:
    """Run a question through the CRAG graph, optionally tracing each node."""
    if not verbose:
        return answer_question(question)["answer"]

    # Streaming trace: print each node's update as the graph executes.
    answer = ""
    print("\n--- CRAG trace " + "-" * 45)
    for node, update in stream_question(question):
        _print_step(node, update)
        if node == "generator":
            answer = update.get("answer", "")
    print("\n--- end trace " + "-" * 46)
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Corrective RAG (CRAG) system")

    # Shared parent so --verbose is accepted before OR after the subcommand.
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "--verbose", action="store_true", help="Show node-by-node graph trace"
    )
    parser.add_argument("--verbose", action="store_true", help=argparse.SUPPRESS)

    sub = parser.add_subparsers(dest="command", required=True)

    ingest_cmd = sub.add_parser(
        "ingest", parents=[parent], help="Ingest documents into the vector store"
    )
    ingest_cmd.add_argument(
        "--source", default="data/raw", help="Source directory (default: data/raw)"
    )

    query_cmd = sub.add_parser(
        "query", parents=[parent], help="Ask the CRAG system a question"
    )
    query_cmd.add_argument("question", help="The question to answer")

    args = parser.parse_args()

    if args.verbose:
        # INFO logs from our nodes/edges (incl. grade_router routing decisions),
        # but keep noisy HTTP / hub libraries quiet so the trace stays readable.
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        for noisy in ("httpx", "httpcore"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
        # HF libs warn about anonymous Hub downloads (harmless); pin to ERROR.
        for hf in ("huggingface_hub", "sentence_transformers", "transformers"):
            logging.getLogger(hf).setLevel(logging.ERROR)

    if args.command == "ingest":
        ingest(Path(args.source))
    elif args.command == "query":
        answer = run_query(args.question, verbose=args.verbose)
        print("\n" + "=" * 60)
        print(answer)
        print("=" * 60)


if __name__ == "__main__":
    main()
