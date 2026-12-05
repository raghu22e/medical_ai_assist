"""Retriever: takes a natural-language query, returns the most relevant
knowledge-base chunks. Loads the FAISS index lazily and caches it."""

import threading

from rag.vector_store import VectorStore
from utils.logger import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()
_store: VectorStore | None = None
_load_attempted = False


def _get_store() -> VectorStore | None:
    global _store, _load_attempted
    if _store is None and not _load_attempted:
        with _lock:
            if _store is None and not _load_attempted:
                _load_attempted = True
                candidate = VectorStore()
                try:
                    loaded = candidate.load()
                except ImportError as exc:
                    logger.warning(
                        "RAG dependencies not installed yet (%s). Install "
                        "faiss-cpu and sentence-transformers to enable RAG; "
                        "the app will keep working without retrieved context "
                        "until then.",
                        exc,
                    )
                    loaded = False
                except Exception as exc:  # noqa: BLE001
                    logger.error("Failed to load vector index: %s", exc)
                    loaded = False

                if loaded:
                    _store = candidate
                else:
                    logger.warning(
                        "No vector index available. Run `python -m rag.build_index` "
                        "after adding documents to rag/documents/ and installing "
                        "RAG dependencies."
                    )
    return _store


def retrieve(query: str, top_k: int = 4) -> list[dict]:
    """Returns a list of {"text", "source", "score"} chunks, or [] if the
    index hasn't been built yet - callers must handle the empty case
    gracefully rather than failing the whole request."""
    store = _get_store()
    if store is None or not query or not query.strip():
        return []

    try:
        from rag.embeddings import embed_query

        query_vec = embed_query(query)
        return store.search(query_vec, top_k=top_k)
    except Exception as exc:  # noqa: BLE001
        logger.error("RAG retrieval failed: %s", exc)
        return []
