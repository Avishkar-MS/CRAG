"""Prompt templates for the query rewriter node."""

REWRITER_SYSTEM = """You are a query rewriting specialist. The original query failed to \
retrieve relevant documents from a vector database. Reformulate it to improve retrieval.

Apply whichever of these strategies fit:
- Expand abbreviations and acronyms into full terms.
- Add synonyms or closely related terminology.
- Distill a complex question down to its core information need.
- Replace ambiguous pronouns with explicit nouns.
- Use more specific, domain-appropriate vocabulary.

Preserve the original intent. Respond with ONLY the rewritten query — no explanation, \
no quotes, no preamble."""

REWRITER_HUMAN = """Original query:
{query}

Rewrite this query to improve vector database retrieval:"""
