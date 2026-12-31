"""Embedding providers for RAG.

Uses local ``sentence-transformers`` (``all-MiniLM-L6-v2``, 384 dimensions)
with a process-wide cached model instance so embeddings never require an
external API key or incur per-token costs.
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

from app.core.config import settings as app_settings
from app.services.rag.config import RAGSettings
from app.services.rag.models import Document

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


def _chunk_texts(document: Document) -> list[str]:
    return [
        doc.chunk_content if doc.chunk_content else "" for doc in (document.chunked_pages or [])
    ]


class BaseEmbeddingProvider(ABC):
    @abstractmethod
    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        pass

    @abstractmethod
    def embed_document(self, document: Document) -> list[list[float]]:
        pass

    @abstractmethod
    def warmup(self) -> None:
        """Ensures the model is loaded and ready for inference."""
        pass


class LocalSentenceTransformerProvider(BaseEmbeddingProvider):
    """Local sentence-transformers embedding provider (default: all-MiniLM-L6-v2, 384 dims)."""

    _models: dict[str, SentenceTransformer] = {}
    _lock = threading.Lock()

    def __init__(
        self,
        model: str = "all-MiniLM-L6-v2",
        cache_dir: Path | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model
        self.cache_dir = Path(cache_dir) if cache_dir is not None else app_settings.MODELS_CACHE_DIR
        self.batch_size = batch_size

    def _get_model(self) -> SentenceTransformer:
        cached = self._models.get(self.model_name)
        if cached is not None:
            return cached

        with self._lock:
            cached = self._models.get(self.model_name)
            if cached is not None:
                return cached

            from sentence_transformers import SentenceTransformer

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                "Loading local embedding model '%s' (cache_dir=%s)...",
                self.model_name,
                self.cache_dir,
            )
            model = SentenceTransformer(
                self.model_name,
                cache_folder=str(self.cache_dir),
            )
            self._models[self.model_name] = model
            dim = (
                model.get_embedding_dimension()
                if hasattr(model, "get_embedding_dimension")
                else model.get_sentence_embedding_dimension()
            )
            logger.info(
                "Local embedding model '%s' loaded (dim=%s).",
                self.model_name,
                dim,
            )
            return model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return [row.astype("float32").tolist() for row in vectors]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_document(self, document: Document) -> list[list[float]]:
        return self._encode(_chunk_texts(document))

    def warmup(self) -> None:
        self._get_model()


class EmbeddingService:
    def __init__(self, settings: RAGSettings, provider: BaseEmbeddingProvider | None = None):
        config = settings.embeddings_config
        self.model_name = config.model
        self.expected_dim = config.dim
        self.provider: BaseEmbeddingProvider = provider or LocalSentenceTransformerProvider(
            model=config.model,
            cache_dir=app_settings.MODELS_CACHE_DIR,
        )

    def embed_query(self, query: str) -> list[float]:
        result = self.provider.embed_queries([query])[0]
        if len(result) != self.expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.expected_dim}, "
                f"got {len(result)}. Check your embedding model configuration."
            )
        return result

    def embed_document(self, document: Document) -> list[list[float]]:
        results = self.provider.embed_document(document)
        if results and len(results[0]) != self.expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.expected_dim}, "
                f"got {len(results[0])}. Check your embedding model configuration."
            )
        return results

    def warmup(self) -> None:
        self.provider.warmup()
