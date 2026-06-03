"""
Tests for the Table Retriever (stub).

Verifies interface compliance and instantiation of the stub.
"""

import pytest

from hetrag.retrievers.table_retriever import TableRetriever
from hetrag.retrievers.base import BaseRetriever


class TestTableRetrieverStub:
    """Tests for TableRetriever stub."""

    def test_instantiation(self):
        """TableRetriever can be instantiated."""
        retriever = TableRetriever()
        assert retriever.modality == "table"
        assert retriever.is_indexed is False

    def test_inherits_base(self):
        """TableRetriever inherits from BaseRetriever."""
        retriever = TableRetriever()
        assert isinstance(retriever, BaseRetriever)

    def test_index_raises_not_implemented(self):
        """index() raises NotImplementedError."""
        retriever = TableRetriever()
        with pytest.raises(NotImplementedError):
            retriever.index(["file.csv"])

    def test_retrieve_raises_not_implemented(self):
        """retrieve() raises NotImplementedError."""
        retriever = TableRetriever()
        with pytest.raises(NotImplementedError):
            retriever.retrieve("query")

    def test_list_tables_empty(self):
        """list_tables() returns empty list initially."""
        retriever = TableRetriever()
        assert retriever.list_tables() == []

    def test_repr(self):
        """Has a useful repr."""
        retriever = TableRetriever()
        assert "TableRetriever" in repr(retriever)
