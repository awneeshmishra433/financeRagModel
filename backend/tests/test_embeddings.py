"""Unit tests for Phase 2 local embedding configuration and provider."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from app.core.config import settings
from app.services.rag.config import EmbeddingsConfig, RAGSettings
from app.services.rag.embeddings import EmbeddingService, LocalSentenceTransformerProvider
from app.services.rag.models import Document, DocumentMetadata, DocumentPageChunk


def test_default_ai_and_embedding_models():
    cfg = EmbeddingsConfig()
    assert cfg.model == "all-MiniLM-L6-v2"
    assert cfg.dim == 384
    assert "gemini-3.5-flash" in settings.AI_AVAILABLE_MODELS


def test_embedding_service_uses_local_provider_by_default():
    service = EmbeddingService(settings=RAGSettings())
    assert isinstance(service.provider, LocalSentenceTransformerProvider)
    assert service.model_name == "all-MiniLM-L6-v2"
    assert service.expected_dim == 384


def test_embedding_service_validates_dimension_mismatch():
    bad_provider = MagicMock()
    bad_provider.embed_queries.return_value = [[0.1, 0.2, 0.3]]
    service = EmbeddingService(settings=RAGSettings(), provider=bad_provider)

    with pytest.raises(ValueError, match="expected 384"):
        service.embed_query("test query")


def test_local_provider_encodes_normalized_384_vectors():
    fake_model = MagicMock()
    vec = np.ones((1, 384), dtype=np.float32)
    fake_model.encode.return_value = vec

    provider = LocalSentenceTransformerProvider(model="unit-test-model-dim384")
    provider._models["unit-test-model-dim384"] = fake_model
    try:
        service = EmbeddingService(
            settings=RAGSettings(
                embeddings_config=EmbeddingsConfig(model="unit-test-model-dim384", dim=384)
            ),
            provider=provider,
        )
        out = service.embed_query("hello world")
        assert len(out) == 384

        from app.services.rag.models import DocumentPage

        doc = Document(
            id="doc-1",
            pages=[DocumentPage(page_num=1, content="Quarterly filing sample chunk.")],
            metadata=DocumentMetadata(filename="sample.txt", filesize=32, filetype=".txt"),
            chunked_pages=[
                DocumentPageChunk(
                    chunk_id="c-1",
                    parent_doc_id="doc-1",
                    page_num=1,
                    chunk_num=0,
                    content="Quarterly filing sample chunk.",
                    chunk_content="Quarterly filing sample chunk.",
                )
            ],
        )
        doc_vecs = service.embed_document(doc)
        assert len(doc_vecs) == 1
        assert len(doc_vecs[0]) == 384
    finally:
        provider._models.pop("unit-test-model-dim384", None)
