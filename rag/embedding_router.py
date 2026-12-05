"""
OPTIONAL embedding-based input router.

This is intentionally NOT wired into services/router_service.py by default -
the primary router uses content/OCR heuristics (see router_service.py) per
the project's requirement that the vector database must not be the primary
routing mechanism.

This module exists as a documented extension point if you later want a
smarter router: given a small labeled set of "report example" and "medical
image example" embeddings, classify a new upload by nearest-neighbor
category, then hand off to the SAME report_model/disease_model through
services/model_service.py - exactly like the heuristic router does today.

IMPORTANT DISTINCTION (see also README):
  - This embedding index stores ROUTING examples (what does a report vs.
    a scan "look like" in embedding space) so it can pick a MODEL.
  - rag/vector_store.py stores MEDICAL KNOWLEDGE passages so retrieval can
    ground the LLM's explanation.
  - Neither one stores the Keras models' learned weights. The models keep
    their own parameters; these vector stores only ever hold embeddings.

To activate this router, build a small labeled example set, embed it with
rag/embeddings.py, index it with rag/vector_store.py (using a SEPARATE path
from the main knowledge base, e.g. `vector_db/router_index/`), and call
`classify_input_embedding()` from services/router_service.py as an extra
signal alongside the existing heuristics - do not replace them outright
without validating accuracy on real examples first.
"""

from rag.embeddings import embed_query
from rag.vector_store import VectorStore
from utils.logger import get_logger

logger = get_logger(__name__)

ROUTER_INDEX_PATH = "vector_db/router_index/"


def classify_input_embedding(sample_text: str, top_k: int = 3) -> str | None:
    """Returns the majority category label among the nearest routing
    examples (e.g. 'report_example' or 'medical_image_example'), or None
    if the router index hasn't been built yet."""
    store = VectorStore(ROUTER_INDEX_PATH)
    try:
        if not store.load():
            logger.info("No embedding-router index found at %s - this optional router is inactive.", ROUTER_INDEX_PATH)
            return None
    except ImportError:
        logger.info("Embedding-router dependencies not installed - this optional router is inactive.")
        return None

    query_vec = embed_query(sample_text)
    results = store.search(query_vec, top_k=top_k)
    if not results:
        return None

    labels = [r.get("category") for r in results if r.get("category")]
    if not labels:
        return None
    return max(set(labels), key=labels.count)
