"""
HetRAG Configuration Module.

Defines all core data structures used across the HetRAG pipeline:
- HetRAGConfig: Central configuration dataclass
- RetrievalResult: Typed output from any retriever
- RoutingDecision: Output of the Coordinator Agent's classification
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


# ============================================================
# Core Data Models (Pydantic)
# ============================================================


class RetrievalResult(BaseModel):
    """Typed result returned by any retriever.

    Attributes:
        chunks: List of retrieved text chunks or serialized evidence.
        scores: Corresponding similarity/relevance scores for each chunk.
        modality: Source modality label (e.g., "text", "table", "sql", "pdf", "image").
        metadata: Additional retriever-specific metadata (source file, page, etc.).
    """

    chunks: list[str] = Field(default_factory=list, description="Retrieved text chunks")
    scores: list[float] = Field(default_factory=list, description="Relevance scores")
    modality: str = Field(..., description="Source modality identifier")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Extra metadata")

    def __repr__(self) -> str:
        return (
            f"RetrievalResult(modality='{self.modality}', "
            f"num_chunks={len(self.chunks)}, "
            f"top_score={max(self.scores) if self.scores else 0:.4f})"
        )


class RoutingDecision(BaseModel):
    """Output of the Coordinator Agent's query classification.

    Attributes:
        query: The original user query.
        modalities: Ordered list of target modalities to query.
        confidence_scores: Confidence score per modality (0.0 to 1.0).
        sub_queries: Modality-specific sub-queries for mixed-intent queries.
        needs_vlm_fallback: Whether VLM escalation is flagged for PDF/image.
        reasoning: LLM's reasoning for the routing decision.
    """

    query: str = Field(..., description="Original user query")
    modalities: list[str] = Field(default_factory=list, description="Target modalities")
    confidence_scores: dict[str, float] = Field(
        default_factory=dict, description="Confidence per modality"
    )
    sub_queries: dict[str, str] = Field(
        default_factory=dict, description="Sub-queries per modality"
    )
    needs_vlm_fallback: bool = Field(
        default=False, description="Whether VLM fallback is needed"
    )
    reasoning: str = Field(default="", description="LLM reasoning for routing")

    def __repr__(self) -> str:
        return (
            f"RoutingDecision(modalities={self.modalities}, "
            f"vlm_fallback={self.needs_vlm_fallback}, "
            f"scores={self.confidence_scores})"
        )


# ============================================================
# Central Configuration
# ============================================================


@dataclass
class HetRAGConfig:
    """Central configuration for the HetRAG pipeline.

    Loads defaults from environment variables with sensible fallbacks.
    All parameters can be overridden at instantiation time.

    Attributes:
        llm_provider: LLM provider for coordinator ("groq" or "openai").
        llm_model: Model name for the coordinator LLM.
        embedding_model: HuggingFace model ID for text/table embeddings.
        clip_model: HuggingFace model ID for CLIP image embeddings.
        vlm_model: HuggingFace model ID for VLM fallback.
        chroma_persist_dir: Directory for ChromaDB persistent storage.
        sql_db_path: Path to SQLite database for SQL retriever.
        confidence_threshold: Minimum confidence to skip VLM fallback.
        top_k: Default number of results to retrieve.
        wandb_project: Weights & Biases project name.
        wandb_entity: Weights & Biases entity/username.
        api_host: FastAPI server host.
        api_port: FastAPI server port.
    """

    # LLM
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "groq")
    )
    llm_model: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    )

    # Embeddings
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )

    # CLIP (Image Retriever)
    clip_model: str = field(
        default_factory=lambda: os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")
    )

    # VLM
    vlm_model: str = field(
        default_factory=lambda: os.getenv("VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")
    )

    # Storage
    chroma_persist_dir: str = field(
        default_factory=lambda: os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    )
    sql_db_path: str = field(
        default_factory=lambda: os.getenv("SQL_DB_PATH", "./data/raw/sample.db")
    )

    # Thresholds
    confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("CONFIDENCE_THRESHOLD", "0.6"))
    )
    top_k: int = field(
        default_factory=lambda: int(os.getenv("TOP_K", "3"))
    )

    # Experiment tracking
    wandb_project: str = field(
        default_factory=lambda: os.getenv("WANDB_PROJECT", "hetrag")
    )
    wandb_entity: str = field(
        default_factory=lambda: os.getenv("WANDB_ENTITY", "")
    )

    # API
    api_host: str = field(
        default_factory=lambda: os.getenv("API_HOST", "0.0.0.0")
    )
    api_port: int = field(
        default_factory=lambda: int(os.getenv("API_PORT", "8000"))
    )

    def __repr__(self) -> str:
        return (
            f"HetRAGConfig(\n"
            f"  llm_provider='{self.llm_provider}',\n"
            f"  llm_model='{self.llm_model}',\n"
            f"  embedding_model='{self.embedding_model}',\n"
            f"  clip_model='{self.clip_model}',\n"
            f"  confidence_threshold={self.confidence_threshold},\n"
            f"  top_k={self.top_k}\n"
            f")"
        )

    def get_active_model(self) -> str:
        """Return the model name for the active LLM provider."""
        if self.llm_provider == "openai":
            return self.openai_model
        return self.llm_model
