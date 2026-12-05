"""
Rebuild the RAG vector index from the knowledge documents.

Usage:
    python -m rag.build_index

Add or edit .txt / .md files under rag/documents/<category>/ then re-run
this script. Nothing here is hardcoded medical knowledge - it's all read
from those document files.
"""

import argparse
import glob
import os
import sys

# Allow running this file directly (python rag/build_index.py) as well as
# as a module (python -m rag.build_index).
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.config import config  # noqa: E402
from utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)

CHUNK_SIZE = 800  # characters
CHUNK_OVERLAP = 120


def load_documents(documents_dir: str) -> list[dict]:
    """Returns a list of {"text", "source"} for every paragraph-level chunk
    found in .txt/.md files under documents_dir (recursive)."""
    docs = []
    patterns = ["**/*.txt", "**/*.md"]
    for pattern in patterns:
        for filepath in glob.glob(os.path.join(documents_dir, pattern), recursive=True):
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
            if content.strip():
                docs.append({"text": content, "source": os.path.relpath(filepath, documents_dir)})
    return docs


def chunk_text(text: str, source: str) -> list[dict]:
    chunks = []
    start = 0
    text = " ".join(text.split())
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        if chunk.strip():
            chunks.append({"text": chunk, "source": source})
        start = end - CHUNK_OVERLAP
        if start <= 0:
            break
    return chunks


def build(documents_dir: str = "rag/documents") -> int:
    from rag.embeddings import embed_texts
    from rag.vector_store import VectorStore

    documents = load_documents(documents_dir)
    if not documents:
        logger.warning(
            "No documents found under %s. Add .txt/.md files to rag/documents/<category>/ "
            "and re-run this script.",
            documents_dir,
        )
        return 0

    all_chunks = []
    for doc in documents:
        all_chunks.extend(chunk_text(doc["text"], doc["source"]))

    logger.info("Embedding %d chunks from %d documents...", len(all_chunks), len(documents))
    texts = [c["text"] for c in all_chunks]
    embeddings = embed_texts(texts)

    store = VectorStore(config.VECTOR_DB_PATH)
    store.build(embeddings, all_chunks)
    store.save()
    return len(all_chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the RAG FAISS index.")
    parser.add_argument("--documents-dir", default="rag/documents")
    args = parser.parse_args()
    count = build(args.documents_dir)
    print(f"Indexed {count} chunks.")
