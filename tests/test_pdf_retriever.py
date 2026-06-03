"""
Tests for the PDF Retriever (stub).

Verifies interface compliance and instantiation of the stub.
"""

import pytest

from hetrag.retrievers.pdf_retriever import PDFRetriever
from hetrag.retrievers.base import BaseRetriever


class TestPDFRetrieverStub:
    """Tests for PDFRetriever stub."""

    def test_instantiation(self):
        """PDFRetriever can be instantiated."""
        retriever = PDFRetriever()
        assert retriever.modality == "pdf"
        assert retriever.is_indexed is False

    def test_inherits_base(self):
        """PDFRetriever inherits from BaseRetriever."""
        retriever = PDFRetriever()
        assert isinstance(retriever, BaseRetriever)

    def test_index_raises_not_implemented(self):
        """index() raises NotImplementedError."""
        retriever = PDFRetriever()
        with pytest.raises(NotImplementedError):
            retriever.index(["report.pdf"])

    def test_retrieve_raises_not_implemented(self):
        """retrieve() raises NotImplementedError."""
        retriever = PDFRetriever()
        with pytest.raises(NotImplementedError):
            retriever.retrieve("What is in the report?")

    def test_repr(self):
        """Has a useful repr."""
        retriever = PDFRetriever()
        assert "PDFRetriever" in repr(retriever)
