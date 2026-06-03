"""
Tests for the SQL Retriever (stub).

Verifies interface compliance and instantiation of the stub.
"""

import pytest

from hetrag.retrievers.sql_retriever import SQLRetriever
from hetrag.retrievers.base import BaseRetriever


class TestSQLRetrieverStub:
    """Tests for SQLRetriever stub."""

    def test_instantiation(self):
        """SQLRetriever can be instantiated."""
        retriever = SQLRetriever()
        assert retriever.modality == "sql"
        assert retriever.is_indexed is False

    def test_inherits_base(self):
        """SQLRetriever inherits from BaseRetriever."""
        retriever = SQLRetriever()
        assert isinstance(retriever, BaseRetriever)

    def test_index_raises_not_implemented(self):
        """index() raises NotImplementedError."""
        retriever = SQLRetriever()
        with pytest.raises(NotImplementedError):
            retriever.index(["sample.db"])

    def test_retrieve_raises_not_implemented(self):
        """retrieve() raises NotImplementedError."""
        retriever = SQLRetriever()
        with pytest.raises(NotImplementedError):
            retriever.retrieve("How many users?")

    def test_connect_raises_not_implemented(self):
        """connect() raises NotImplementedError."""
        retriever = SQLRetriever()
        with pytest.raises(NotImplementedError):
            retriever.connect()

    def test_repr(self):
        """Has a useful repr."""
        retriever = SQLRetriever()
        assert "SQLRetriever" in repr(retriever)
