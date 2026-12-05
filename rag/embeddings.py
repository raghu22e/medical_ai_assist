"""Embedding model wrapper. Swappable: change EMBEDDING_MODEL_NAME in .env
to use a different Sentence-Transformers model without touching any other
RAG code."""

import os
import threading

# Sentence-Transformers runs on PyTorch, but `transformers` still probes for
# a TensorFlow backend on import - and that probe hard-fails in this project
# because TF 2.16 ships Keras 3, which Transformers refuses to load without
# the extra `tf-keras` shim. Disabling the unused backends here (before
# transformers is ever imported) avoids that crash and speeds up startup.
# Must stay above the sentence_transformers import inside get_embedder().
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

from config.config import config
from utils.logger import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()
_model = None


def get_embedder():
    """Lazily load the embedding model once per process."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading embedding model '%s'...", config.EMBEDDING_MODEL_NAME)
                _model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(texts: list[str]):
    model = get_embedder()
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True)


def embed_query(text: str):
    return embed_texts([text])[0]
