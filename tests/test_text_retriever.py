"""
Tests for the Text Retriever.

Tests indexing, retrieval, edge cases, and ChromaDB integration
using in-memory storage (no disk I/O).
"""

import pytest

from hetrag.config import HetRAGConfig, RetrievalResult
from hetrag.retrievers.text_retriever import TextRetriever


@pytest.fixture
def retriever():
    """Create a fresh in-memory TextRetriever for each test."""
    return TextRetriever(persist=False, collection_name="test_text")


@pytest.fixture
def indexed_retriever(retriever):
    """TextRetriever with sample documents already indexed."""
    docs = [
        "Machine learning is a subset of artificial intelligence.",
        "The stock market showed significant volatility in 2024.",
        "Python is a high-level programming language.",
        "Climate change is causing rising sea levels.",
        "Revenue for FY2024 was $45.2 billion.",
    ]
    retriever.index(docs)
    return retriever


class TestTextRetrieverIndex:
    """Tests for TextRetriever.index()."""

    def test_index_documents(self, retriever):
        """Index a list of documents successfully."""
        docs = ["Document one.", "Document two."]
        retriever.index(docs)

        assert retriever.is_indexed is True
        assert retriever.count() == 2

    def test_index_with_metadata(self, retriever):
        """Index with custom metadata."""
        docs = ["Test document"]
        metas = [{"source": "test", "page": 1}]
        retriever.index(docs, metadatas=metas)

        assert retriever.count() == 1

    def test_index_empty_raises(self, retriever):
        """Indexing empty list raises ValueError."""
        with pytest.raises(ValueError, match="empty"):
            retriever.index([])

    def test_index_multiple_batches(self, retriever):
        """Multiple index calls accumulate documents."""
        retriever.index(["Doc A"])
        retriever.index(["Doc B", "Doc C"])

        assert retriever.count() == 3


class TestTextRetrieverRetrieve:
    """Tests for TextRetriever.retrieve()."""

    def test_retrieve_returns_result(self, indexed_retriever):
        """Retrieve returns a RetrievalResult."""
        result = indexed_retriever.retrieve("machine learning", top_k=2)

        assert isinstance(result, RetrievalResult)
        assert result.modality == "text"
        assert len(result.chunks) <= 2
        assert len(result.scores) == len(result.chunks)

    def test_retrieve_relevance_ordering(self, indexed_retriever):
        """Most relevant document has highest score."""
        result = indexed_retriever.retrieve("artificial intelligence", top_k=3)

        assert len(result.scores) > 0
        # Scores should be descending
        for i in range(len(result.scores) - 1):
            assert result.scores[i] >= result.scores[i + 1]

    def test_retrieve_semantic_match(self, indexed_retriever):
        """Semantically similar query finds relevant document."""
        result = indexed_retriever.retrieve("What is AI?", top_k=1)

        assert len(result.chunks) == 1
        assert "machine learning" in result.chunks[0].lower() or \
               "artificial intelligence" in result.chunks[0].lower()

    def test_retrieve_empty_collection(self, retriever):
        """Retrieve from empty collection returns empty result."""
        result = retriever.retrieve("anything", top_k=3)

        assert result.chunks == []
        assert result.scores == []

    def test_retrieve_top_k_exceeds_collection(self, indexed_retriever):
        """top_k larger than collection returns all docs."""
        result = indexed_retriever.retrieve("test", top_k=100)

        assert len(result.chunks) == indexed_retriever.count()

    def test_retrieve_scores_in_range(self, indexed_retriever):
        """All scores should be between 0 and 1."""
        result = indexed_retriever.retrieve("programming", top_k=3)

        for score in result.scores:
            assert 0.0 <= score <= 1.0


class TestTextRetrieverReset:
    """Tests for TextRetriever.reset()."""

    def test_reset_clears_collection(self, indexed_retriever):
        """Reset empties the collection."""
        assert indexed_retriever.count() > 0

        indexed_retriever.reset()

        assert indexed_retriever.count() == 0
        assert indexed_retriever.is_indexed is False


class TestTextRetrieverRepr:
    """Tests for TextRetriever.__repr__()."""

    def test_repr(self, retriever):
        """TextRetriever has an informative repr."""
        repr_str = repr(retriever)
        assert "TextRetriever" in repr_str
        assert "bge" in repr_str.lower() or "model" in repr_str.lower()
