"""
Base Retriever — Abstract interface for all HetRAG retrievers.

Every retriever in HetRAG (text, table, SQL, PDF, image) inherits from
BaseRetriever and implements the `index` and `retrieve` methods. This
ensures a uniform interface for the Coordinator Agent and Evidence Aggregator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from hetrag.config import RetrievalResult


class BaseRetriever(ABC):
    """Abstract base class for all HetRAG retrievers.

    Each retriever handles a single modality and must:
    1. Index source documents/data into a searchable format.
    2. Retrieve relevant evidence given a natural language query.

    Attributes:
        modality: String identifier for this retriever's modality.
        _is_indexed: Whether documents have been indexed.
    """

    def __init__(self, modality: str) -> None:
        """Initialize the base retriever.

        Args:
            modality: Modality label (e.g., "text", "table", "sql", "pdf", "image").
        """
        self._modality = modality
        self._is_indexed = False

    @property
    def modality(self) -> str:
        """Return the modality label for this retriever."""
        return self._modality

    @property
    def is_indexed(self) -> bool:
        """Return whether documents have been indexed."""
        return self._is_indexed

    @abstractmethod
    def index(self, documents: list[Any], **kwargs: Any) -> None:
        """Index documents into the retriever's search backend.

        Args:
            documents: List of documents to index (type depends on modality).
            **kwargs: Additional indexing parameters.

        Raises:
            NotImplementedError: If the subclass has not implemented this method.
        """
        ...

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 3) -> RetrievalResult:
        """Retrieve relevant evidence for the given query.

        Args:
            query: Natural language query string.
            top_k: Number of top results to return.

        Returns:
            RetrievalResult with chunks, scores, modality, and metadata.

        Raises:
            NotImplementedError: If the subclass has not implemented this method.
        """
        ...

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"modality='{self._modality}', "
            f"indexed={self._is_indexed})"
        )
