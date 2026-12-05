"""Public interface to the RAG system for the rest of the app.
Keeps rag/ package internals decoupled from services/llm_service.py etc."""

from rag.retriever import retrieve


def get_relevant_context(query: str, top_k: int = 4) -> list[dict]:
    """Returns [] gracefully if the index hasn't been built yet - callers
    must still produce a response without RAG context in that case."""
    if not query:
        return []
    return retrieve(query, top_k=top_k)
