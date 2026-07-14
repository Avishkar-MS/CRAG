"""Prompt templates for the relevance grader node."""

GRADER_SYSTEM = """You are a strict relevance grader for a retrieval system. \
Your job is to assess whether a retrieved document chunk is relevant to answering a user's question.

A chunk is relevant if it contains information that directly or partially answers the \
question, or discusses the same specific subject matter. A chunk is NOT relevant if it is \
off-topic, only tangentially related, or too vague to help.

Respond with a single JSON object and nothing else:
{{"relevant": "yes"}}
or
{{"relevant": "no"}}"""

GRADER_HUMAN = """User question:
{question}

Retrieved document chunk:
{document}

Is this chunk relevant to answering the question? Respond with JSON only."""
