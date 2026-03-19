"""
Shared embedding model (Sentence Transformers). Load once; dimension depends on model (e.g. 384 or 768).
"""

import os

import numpy as np
from sentence_transformers import SentenceTransformer

from src.utils.config import DEFAULT_EMBEDDING_MODEL


class EmbeddingModel:
    """Load Sentence Transformers model once; generate embeddings for text."""

    def __init__(self, model_name: str | None = None):
        model_name = model_name or os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        self._model = SentenceTransformer(model_name)
        self._dim = self._model.get_sentence_embedding_dimension()

    def get_embedding(self, text: str) -> np.ndarray:
        """Return an embedding vector (length depends on model, e.g. 384 or 768)."""
        vec = self._model.encode(text, convert_to_numpy=True)
        return np.asarray(vec, dtype=np.float32)

    @property
    def dimension(self) -> int:
        return self._dim
