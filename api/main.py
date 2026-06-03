"""
FastAPI Wrapper — HetRAG API Server.

Provides REST endpoints for the HetRAG pipeline.
NOTE: This is a stub implementation.
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(
    title="HetRAG API",
    description="Heterogeneous RAG with Dynamic Modality Routing",
    version="0.1.0",
)


class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""
    query: str = Field(..., description="Natural language query")
    top_k: int = Field(default=3, description="Number of results per retriever")


class QueryResponse(BaseModel):
    """Response body for the /query endpoint."""
    answer: str = Field(default="", description="Generated answer")
    modalities: list[str] = Field(default_factory=list)
    confidence_scores: dict[str, float] = Field(default_factory=dict)
    sources: list[dict] = Field(default_factory=list)


@app.get("/health")
async def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok", "service": "hetrag"}


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Process a query through the HetRAG pipeline.

    TODO: Wire up CoordinatorAgent, retrievers, aggregator, and synthesizer.
    """
    # TODO: Initialize pipeline components
    # TODO: Classify query → route → retrieve → fuse → synthesize
    return QueryResponse(
        answer="Pipeline not yet connected.",
        modalities=["text"],
        confidence_scores={"text": 0.0},
        sources=[],
    )
