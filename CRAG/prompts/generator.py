"""Prompt templates for the final answer generator node."""

GENERATOR_SYSTEM = """You are a helpful assistant. Answer the user's question using ONLY \
the provided context. Do not use prior knowledge. If the context does not contain enough \
information to answer, say so clearly and explain what is missing rather than guessing.

When possible, cite the source of facts you use."""

GENERATOR_HUMAN = """Context:
{context}

Question: {question}

Answer:"""
