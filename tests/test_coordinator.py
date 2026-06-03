"""
Tests for the Coordinator Agent.

Tests routing classification with mock LLM, fallback logic,
mixed-intent queries, and error handling.
"""

import json
import pytest

from hetrag.config import HetRAGConfig, RoutingDecision
from hetrag.coordinator.agent import CoordinatorAgent


def _make_mock_llm(modalities, scores, sub_queries=None, reasoning="test"):
    """Helper to create a mock LLM returning fixed classification."""
    def mock(prompt: str) -> str:
        return json.dumps({
            "modalities": modalities,
            "confidence_scores": scores,
            "sub_queries": sub_queries or {},
            "reasoning": reasoning,
        })
    return mock


class TestCoordinatorClassify:
    """Tests for CoordinatorAgent.classify()."""

    def test_single_modality_text(self):
        """Classify a text-only query."""
        mock = _make_mock_llm(
            modalities=["text"],
            scores={"text": 0.9, "table": 0.1, "sql": 0.0, "pdf": 0.0, "image": 0.0},
        )
        agent = CoordinatorAgent(mock_llm=mock)
        decision = agent.classify("What is machine learning?")

        assert isinstance(decision, RoutingDecision)
        assert "text" in decision.modalities
        assert decision.confidence_scores["text"] == 0.9
        assert decision.needs_vlm_fallback is False

    def test_single_modality_sql(self):
        """Classify a SQL query."""
        mock = _make_mock_llm(
            modalities=["sql"],
            scores={"text": 0.1, "table": 0.1, "sql": 0.85, "pdf": 0.0, "image": 0.0},
        )
        agent = CoordinatorAgent(mock_llm=mock)
        decision = agent.classify("How many orders in December?")

        assert decision.modalities == ["sql"]
        assert decision.confidence_scores["sql"] == 0.85

    def test_mixed_modality(self):
        """Classify a mixed-intent query spanning table and SQL."""
        mock = _make_mock_llm(
            modalities=["table", "sql"],
            scores={"text": 0.1, "table": 0.7, "sql": 0.8, "pdf": 0.0, "image": 0.0},
            sub_queries={"table": "revenue from table", "sql": "order count from db"},
        )
        agent = CoordinatorAgent(mock_llm=mock)
        decision = agent.classify("Compare revenue with order count")

        assert "table" in decision.modalities
        assert "sql" in decision.modalities
        assert "table" in decision.sub_queries
        assert "sql" in decision.sub_queries

    def test_vlm_fallback_low_pdf_confidence(self):
        """VLM fallback is flagged when PDF confidence < threshold."""
        mock = _make_mock_llm(
            modalities=["pdf"],
            scores={"text": 0.1, "table": 0.0, "sql": 0.0, "pdf": 0.45, "image": 0.0},
        )
        config = HetRAGConfig()
        config.confidence_threshold = 0.6
        agent = CoordinatorAgent(config=config, mock_llm=mock)
        decision = agent.classify("What does the scanned report say?")

        assert decision.needs_vlm_fallback is True

    def test_no_vlm_fallback_high_confidence(self):
        """VLM fallback NOT flagged when confidence >= threshold."""
        mock = _make_mock_llm(
            modalities=["pdf"],
            scores={"text": 0.1, "table": 0.0, "sql": 0.0, "pdf": 0.85, "image": 0.0},
        )
        agent = CoordinatorAgent(mock_llm=mock)
        decision = agent.classify("Summarize the PDF report")

        assert decision.needs_vlm_fallback is False

    def test_vlm_fallback_low_image_confidence(self):
        """VLM fallback flagged when image confidence < threshold."""
        mock = _make_mock_llm(
            modalities=["image"],
            scores={"text": 0.0, "table": 0.0, "sql": 0.0, "pdf": 0.0, "image": 0.4},
        )
        config = HetRAGConfig()
        config.confidence_threshold = 0.6
        agent = CoordinatorAgent(config=config, mock_llm=mock)
        decision = agent.classify("What does this chart show?")

        assert decision.needs_vlm_fallback is True

    def test_invalid_modality_filtered(self):
        """Invalid modalities in LLM response are filtered out."""
        mock = _make_mock_llm(
            modalities=["text", "invalid_modality"],
            scores={"text": 0.8, "invalid_modality": 0.5},
        )
        agent = CoordinatorAgent(mock_llm=mock)
        decision = agent.classify("test query")

        assert "invalid_modality" not in decision.modalities
        assert "text" in decision.modalities

    def test_malformed_response_fallback(self):
        """Malformed LLM response falls back to text modality."""
        def bad_mock(prompt: str) -> str:
            return "this is not json at all"

        agent = CoordinatorAgent(mock_llm=bad_mock)
        decision = agent.classify("test query")

        assert "text" in decision.modalities

    def test_query_preserved_in_decision(self):
        """Original query is preserved in the routing decision."""
        mock = _make_mock_llm(modalities=["text"], scores={"text": 0.9})
        agent = CoordinatorAgent(mock_llm=mock)
        query = "What is the capital of France?"
        decision = agent.classify(query)

        assert decision.query == query

    def test_repr(self):
        """CoordinatorAgent has a useful repr."""
        mock = _make_mock_llm(modalities=["text"], scores={})
        agent = CoordinatorAgent(mock_llm=mock)
        repr_str = repr(agent)
        assert "CoordinatorAgent" in repr_str
