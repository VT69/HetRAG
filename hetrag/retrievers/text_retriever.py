"""
Text Retriever — ChromaDB + BGE Embeddings.

Fully implemented retriever for unstructured text documents. Uses ChromaDB
as the vector store and sentence-transformers BGE model for dense embeddings.

Usage:
    >>> retriever = TextRetriever()
    >>> retriever.index(["Document 1 text...", "Document 2 text..."])
    >>> result = retriever.retrieve("What is machine learning?", top_k=3)
    >>> print(result.chunks, result.scores)
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from hetrag.config import HetRAGConfig, RetrievalResult
from hetrag.retrievers.base import BaseRetriever

logger = logging.getLogger(__name__)


class TextRetriever(BaseRetriever):
    """Dense retriever for unstructured text using ChromaDB + BGE embeddings.

    This retriever indexes text documents as dense vectors using a BGE
    sentence-transformer model and stores them in a ChromaDB collection.
    Retrieval is performed via cosine similarity search.

    Attributes:
        config: HetRAGConfig instance with model and storage settings.
        _encoder: SentenceTransformer model for generating embeddings.
        _client: ChromaDB client (persistent or in-memory).
        _collection: ChromaDB collection for this retriever.
    """

    def __init__(
        self,
        config: HetRAGConfig | None = None,
        collection_name: str = "hetrag_text",
        persist: bool = False,
    ) -> None:
        """Initialize the TextRetriever.

        Args:
            config: HetRAGConfig instance. Uses defaults if None.
            collection_name: Name of the ChromaDB collection.
            persist: If True, persist ChromaDB to disk. If False, use in-memory.
        """
        super().__init__(modality="text")
        self.config = config or HetRAGConfig()
        self._collection_name = collection_name

        # Initialize embedding model
        logger.info(f"Loading embedding model: {self.config.embedding_model}")
        self._encoder = SentenceTransformer(self.config.embedding_model)

        # Initialize ChromaDB client
        if persist:
            self._client = chromadb.PersistentClient(
                path=self.config.chroma_persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        else:
            self._client = chromadb.Client(
                settings=ChromaSettings(anonymized_telemetry=False),
            )

        # Get or create collection
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        logger.info(
            f"TextRetriever initialized (collection='{collection_name}', "
            f"persist={persist}, model='{self.config.embedding_model}')"
        )

    def _generate_id(self, text: str, index: int) -> str:
        """Generate a deterministic document ID from content hash.

        Args:
            text: Document text content.
            index: Document index for uniqueness.

        Returns:
            Hex digest string suitable as a ChromaDB document ID.
        """
        content = f"{index}:{text[:200]}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def index(
        self,
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
    ) -> None:
        """Index a list of text documents into ChromaDB.

        Args:
            documents: List of text strings to index.
            metadatas: Optional list of metadata dicts (one per document).
            ids: Optional list of document IDs. Auto-generated if None.

        Raises:
            ValueError: If documents list is empty.
        """
        if not documents:
            raise ValueError("Cannot index an empty document list.")

        # Generate IDs if not provided
        if ids is None:
            ids = [self._generate_id(doc, i) for i, doc in enumerate(documents)]

        # Generate default metadata if not provided
        if metadatas is None:
            metadatas = [
                {"source": "text", "doc_index": i, "char_length": len(doc)}
                for i, doc in enumerate(documents)
            ]

        # Compute embeddings
        logger.info(f"Computing embeddings for {len(documents)} documents...")
        embeddings = self._encoder.encode(
            documents, show_progress_bar=False, normalize_embeddings=True
        ).tolist()

        # Upsert into ChromaDB
        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        self._is_indexed = True
        logger.info(
            f"Indexed {len(documents)} documents into collection "
            f"'{self._collection_name}' (total: {self._collection.count()})"
        )

    def retrieve(self, query: str, top_k: int = 3) -> RetrievalResult:
        """Retrieve the top-k most similar text chunks for a query.

        Args:
            query: Natural language query string.
            top_k: Number of top results to return.

        Returns:
            RetrievalResult containing chunks, similarity scores, and metadata.
        """
        # Handle empty collection
        collection_count = self._collection.count()
        if collection_count == 0:
            logger.warning("Collection is empty — returning empty result.")
            return RetrievalResult(
                chunks=[],
                scores=[],
                modality=self._modality,
                metadata={"warning": "Empty collection"},
            )

        # Clamp top_k to collection size
        effective_k = min(top_k, collection_count)

        # Compute query embedding
        query_embedding = self._encoder.encode(
            [query], normalize_embeddings=True
        ).tolist()

        # Query ChromaDB
        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=effective_k,
            include=["documents", "distances", "metadatas"],
        )

        # Extract results — ChromaDB returns lists of lists
        chunks = results["documents"][0] if results["documents"] else []
        distances = results["distances"][0] if results["distances"] else []
        result_metadatas = results["metadatas"][0] if results["metadatas"] else []

        # Convert cosine distances to similarity scores (1 - distance)
        scores = [round(1.0 - d, 6) for d in distances]

        logger.info(
            f"Retrieved {len(chunks)} chunks for query '{query[:50]}...' "
            f"(top_score={scores[0] if scores else 0:.4f})"
        )

        return RetrievalResult(
            chunks=chunks,
            scores=scores,
            modality=self._modality,
            metadata={
                "collection": self._collection_name,
                "top_k_requested": top_k,
                "top_k_returned": len(chunks),
                "result_metadatas": result_metadatas,
            },
        )

    def count(self) -> int:
        """Return the number of documents in the collection."""
        return self._collection.count()

    def reset(self) -> None:
        """Delete the collection and recreate it (useful for testing)."""
        self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._is_indexed = False
        logger.info(f"Reset collection '{self._collection_name}'")

    def __repr__(self) -> str:
        return (
            f"TextRetriever("
            f"model='{self.config.embedding_model}', "
            f"collection='{self._collection_name}', "
            f"count={self._collection.count()}, "
            f"indexed={self._is_indexed})"
        )


# ============================================================
# CLI entry point for standalone testing
# ============================================================

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    print("=" * 60)
    print("HetRAG TextRetriever — Standalone Test")
    print("=" * 60)

    # Sample documents
    sample_docs = [
        "Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
        "The stock market experienced significant volatility in Q3 2024 due to interest rate changes.",
        "Python is a high-level programming language known for its readability and versatility.",
        "Climate change is causing rising sea levels and more frequent extreme weather events.",
        "Revenue for FY2024 was $45.2 billion, representing a 12% year-over-year increase.",
        "Neural networks are computing systems inspired by biological neural networks in animal brains.",
        "The Federal Reserve raised interest rates by 25 basis points in September 2024.",
        "Deep learning uses multiple layers of neural networks to progressively extract features from data.",
    ]

    # Initialize and index
    retriever = TextRetriever(persist=False)
    retriever.index(sample_docs)
    print(f"\n✓ Indexed {retriever.count()} documents\n")

    # Query
    query = sys.argv[1] if len(sys.argv) > 1 else "What is deep learning?"
    result = retriever.retrieve(query, top_k=3)

    print(f"Query: {query}")
    print(f"Results ({len(result.chunks)} chunks):")
    for i, (chunk, score) in enumerate(zip(result.chunks, result.scores)):
        print(f"  [{i+1}] (score={score:.4f}) {chunk[:80]}...")

    print(f"\n{result!r}")
