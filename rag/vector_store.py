"""Thin wrapper around a FAISS index plus a parallel metadata list.
Two files live in VECTOR_DB_PATH: index.faiss and metadata.json."""

import json
import os

import numpy as np

from config.config import config
from utils.logger import get_logger

logger = get_logger(__name__)

INDEX_FILENAME = "index.faiss"
METADATA_FILENAME = "metadata.json"


class VectorStore:
    def __init__(self, path: str = None):
        self.path = path or config.VECTOR_DB_PATH
        self.index = None
        self.metadata: list[dict] = []

    def _paths(self):
        return (
            os.path.join(self.path, INDEX_FILENAME),
            os.path.join(self.path, METADATA_FILENAME),
        )

    def exists(self) -> bool:
        index_path, meta_path = self._paths()
        return os.path.exists(index_path) and os.path.exists(meta_path)

    def build(self, embeddings: np.ndarray, metadata: list[dict]) -> None:
        import faiss

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)  # embeddings are normalized -> inner product = cosine sim
        index.add(embeddings.astype(np.float32))
        self.index = index
        self.metadata = metadata

    def save(self) -> None:
        import faiss

        os.makedirs(self.path, exist_ok=True)
        index_path, meta_path = self._paths()
        faiss.write_index(self.index, index_path)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
        logger.info("Saved vector index with %d chunks to %s", len(self.metadata), self.path)

    def load(self) -> bool:
        import faiss

        index_path, meta_path = self._paths()
        if not (os.path.exists(index_path) and os.path.exists(meta_path)):
            return False
        self.index = faiss.read_index(index_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        return True

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[dict]:
        if self.index is None:
            return []
        query = np.expand_dims(query_embedding.astype(np.float32), axis=0)
        scores, indices = self.index.search(query, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or idx >= len(self.metadata):
                continue
            item = dict(self.metadata[idx])
            item["score"] = float(score)
            results.append(item)
        return results
