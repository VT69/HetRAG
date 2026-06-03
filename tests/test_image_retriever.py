"""
Tests for the Image Retriever (stub).

Verifies interface compliance and instantiation of the stub.
"""

import pytest

from hetrag.retrievers.image_retriever import ImageRetriever
from hetrag.retrievers.base import BaseRetriever


class TestImageRetrieverStub:
    """Tests for ImageRetriever stub."""

    def test_instantiation(self):
        """ImageRetriever can be instantiated."""
        retriever = ImageRetriever()
        assert retriever.modality == "image"
        assert retriever.is_indexed is False

    def test_inherits_base(self):
        """ImageRetriever inherits from BaseRetriever."""
        retriever = ImageRetriever()
        assert isinstance(retriever, BaseRetriever)

    def test_index_raises_not_implemented(self):
        """index() raises NotImplementedError."""
        retriever = ImageRetriever()
        with pytest.raises(NotImplementedError):
            retriever.index(["chart.png"])

    def test_retrieve_raises_not_implemented(self):
        """retrieve() raises NotImplementedError."""
        retriever = ImageRetriever()
        with pytest.raises(NotImplementedError):
            retriever.retrieve("What does the chart show?")

    def test_repr(self):
        """Has a useful repr."""
        retriever = ImageRetriever()
        r = repr(retriever)
        assert "ImageRetriever" in r
        assert "clip" in r.lower() or "image" in r.lower()
