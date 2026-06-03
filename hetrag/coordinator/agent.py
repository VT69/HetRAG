"""
Coordinator Agent — LLM-Based Modality Router with Confidence Scoring.

The Coordinator Agent is the central intelligence of HetRAG. It accepts
a user query, uses an LLM to classify the query into one or more target
modalities, returns confidence scores, and implements fallback escalation
logic (VLM for low-confidence text/PDF queries).

Fully implemented. Supports:
- Groq (free tier) and OpenAI LLM backends via LangChain
- Multi-modality classification with confidence scores
- Sub-query decomposition for mixed-intent queries
- VLM fallback flagging when confidence < threshold
- Mock LLM injection for testing

Usage:
    >>> agent = CoordinatorAgent()
    >>> decision = agent.classify("What was Q3 revenue from the database?")
    >>> print(decision.modalities, decision.confidence_scores)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from hetrag.config import HetRAGConfig, RetrievalResult, RoutingDecision

logger = logging.getLogger(__name__)

# ============================================================
# Classification Prompt
# ============================================================

CLASSIFICATION_PROMPT = """You are a query routing agent for a heterogeneous RAG system.
Your job is to analyze the user's query and determine which data modality (or modalities)
should be searched to find the answer.

Available modalities:
- "text": Unstructured text documents (reports, articles, memos, knowledge base)
- "table": Structured tabular data (CSV/Excel files with rows and columns)
- "sql": Live relational databases (SQL queries for transactional/operational data)
- "pdf": Complex PDF documents (financial reports, research papers, mixed layouts)
- "image": Visual content (charts, diagrams, photographs, scanned documents)

Rules:
1. Assign a confidence score (0.0 to 1.0) for EACH modality.
2. Only include modalities with confidence >= 0.3 in the "modalities" list.
3. If the query spans multiple modalities, decompose it into sub-queries.
4. Provide brief reasoning for your classification.

Respond ONLY with valid JSON in this exact format:
{{
    "modalities": ["text", "sql"],
    "confidence_scores": {{
        "text": 0.85,
        "table": 0.1,
        "sql": 0.75,
        "pdf": 0.05,
        "image": 0.02
    }},
    "sub_queries": {{
        "text": "sub-query for text retriever",
        "sql": "sub-query for sql retriever"
    }},
    "reasoning": "Brief explanation of why these modalities were chosen."
}}

User Query: {query}"""


# ============================================================
# Coordinator Agent
# ============================================================


class CoordinatorAgent:
    """LLM-based query router with confidence-scored modality selection.

    Analyzes incoming queries, classifies them into target modalities,
    and orchestrates retrieval across the appropriate backends. Implements
    dynamic escalation: lightweight retrievers first, VLM only when
    confidence falls below a configurable threshold.

    Attributes:
        config: HetRAGConfig instance with LLM and threshold settings.
        _llm: LangChain LLM instance (Groq or OpenAI).
        _mock_llm: Optional callable for testing without API calls.
    """

    VALID_MODALITIES = {"text", "table", "sql", "pdf", "image"}

    def __init__(
        self,
        config: HetRAGConfig | None = None,
        mock_llm: Any | None = None,
    ) -> None:
        """Initialize the CoordinatorAgent.

        Args:
            config: HetRAGConfig instance. Uses defaults if None.
            mock_llm: Optional callable(prompt: str) -> str for testing.
                      If provided, bypasses real LLM calls entirely.
        """
        self.config = config or HetRAGConfig()
        self._mock_llm = mock_llm
        self._llm: Any = None

        if mock_llm is None:
            self._init_llm()

        logger.info(
            f"CoordinatorAgent initialized ("
            f"provider={self.config.llm_provider}, "
            f"model={self.config.get_active_model()}, "
            f"threshold={self.config.confidence_threshold})"
        )

    def _init_llm(self) -> None:
        """Initialize the LangChain LLM based on configured provider."""
        provider = self.config.llm_provider.lower()

        if provider == "groq":
            from langchain_groq import ChatGroq

            self._llm = ChatGroq(
                model=self.config.llm_model,
                temperature=0.0,
                api_key=os.getenv("GROQ_API_KEY", ""),
            )
        elif provider == "openai":
            from langchain_openai import ChatOpenAI

            self._llm = ChatOpenAI(
                model=self.config.openai_model,
                temperature=0.0,
                api_key=os.getenv("OPENAI_API_KEY", ""),
            )
        else:
            raise ValueError(
                f"Unsupported LLM provider: '{provider}'. Use 'groq' or 'openai'."
            )

    def _call_llm(self, prompt: str) -> str:
        """Call the LLM (or mock) with the given prompt.

        Args:
            prompt: Formatted prompt string.

        Returns:
            Raw LLM response string.
        """
        if self._mock_llm is not None:
            return self._mock_llm(prompt)

        response = self._llm.invoke(prompt)
        return response.content

    def _parse_response(self, raw_response: str) -> dict[str, Any]:
        """Parse the LLM's JSON response, handling common formatting issues.

        Args:
            raw_response: Raw string from LLM.

        Returns:
            Parsed dictionary with modalities, scores, sub_queries, reasoning.
        """
        # Strip markdown code fences if present
        cleaned = raw_response.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            # Attempt to extract JSON from mixed text
            json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
            else:
                logger.error(f"Failed to parse LLM response: {raw_response[:200]}")
                # Return a safe fallback — route to text
                parsed = {
                    "modalities": ["text"],
                    "confidence_scores": {"text": 0.5},
                    "sub_queries": {},
                    "reasoning": "Fallback: could not parse LLM response.",
                }

        return parsed

    def _apply_fallback_logic(self, decision: RoutingDecision) -> RoutingDecision:
        """Apply VLM fallback escalation logic.

        If text or PDF confidence is below the threshold, flag the
        decision for VLM fallback processing.

        Args:
            decision: Initial routing decision from LLM classification.

        Returns:
            Updated RoutingDecision with VLM fallback flag set if needed.
        """
        threshold = self.config.confidence_threshold
        scores = decision.confidence_scores

        needs_vlm = False

        # Check if PDF is routed but with low confidence
        if "pdf" in decision.modalities:
            pdf_score = scores.get("pdf", 0.0)
            if pdf_score < threshold:
                needs_vlm = True
                logger.info(
                    f"VLM fallback flagged: PDF confidence {pdf_score:.2f} "
                    f"< threshold {threshold}"
                )

        # Check if text is routed but with low confidence
        if "text" in decision.modalities:
            text_score = scores.get("text", 0.0)
            if text_score < threshold:
                needs_vlm = True
                logger.info(
                    f"VLM fallback flagged: Text confidence {text_score:.2f} "
                    f"< threshold {threshold}"
                )

        # Check if image is routed but with low confidence
        if "image" in decision.modalities:
            image_score = scores.get("image", 0.0)
            if image_score < threshold:
                needs_vlm = True
                logger.info(
                    f"VLM fallback flagged: Image confidence {image_score:.2f} "
                    f"< threshold {threshold}"
                )

        decision.needs_vlm_fallback = needs_vlm
        return decision

    def classify(self, query: str) -> RoutingDecision:
        """Classify a query into target modalities with confidence scores.

        This is the core routing method. It sends the query to the LLM,
        parses the classification response, validates modalities, and
        applies fallback escalation logic.

        Args:
            query: Natural language query from the user.

        Returns:
            RoutingDecision with modalities, scores, sub-queries, and
            VLM fallback flag.
        """
        # Build prompt
        prompt = CLASSIFICATION_PROMPT.format(query=query)

        # Call LLM
        logger.info(f"Classifying query: '{query[:80]}...'")
        raw_response = self._call_llm(prompt)

        # Parse response
        parsed = self._parse_response(raw_response)

        # Validate and filter modalities
        modalities = [
            m for m in parsed.get("modalities", ["text"])
            if m in self.VALID_MODALITIES
        ]
        if not modalities:
            modalities = ["text"]

        # Build confidence scores (ensure all modalities have a score)
        raw_scores = parsed.get("confidence_scores", {})
        confidence_scores = {
            mod: float(raw_scores.get(mod, 0.0))
            for mod in self.VALID_MODALITIES
        }

        # Build sub-queries
        sub_queries = {
            mod: sq
            for mod, sq in parsed.get("sub_queries", {}).items()
            if mod in self.VALID_MODALITIES
        }
        # If no sub-queries provided, use original query for each modality
        for mod in modalities:
            if mod not in sub_queries:
                sub_queries[mod] = query

        # Build decision
        decision = RoutingDecision(
            query=query,
            modalities=modalities,
            confidence_scores=confidence_scores,
            sub_queries=sub_queries,
            reasoning=parsed.get("reasoning", ""),
        )

        # Apply fallback logic
        decision = self._apply_fallback_logic(decision)

        logger.info(f"Routing decision: {decision!r}")
        return decision

    def route(
        self,
        query: str,
        retrievers: dict[str, Any],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Classify query and dispatch to appropriate retrievers.

        Supports parallel execution for mixed-intent queries using
        ThreadPoolExecutor.

        Args:
            query: Natural language query from the user.
            retrievers: Dict mapping modality names to retriever instances.
            top_k: Number of results per retriever. Uses config default if None.

        Returns:
            List of RetrievalResult objects from all routed retrievers.
        """
        k = top_k or self.config.top_k
        decision = self.classify(query)
        results: list[RetrievalResult] = []

        # Collect valid retriever-query pairs
        tasks: list[tuple[str, Any, str]] = []
        for mod in decision.modalities:
            if mod in retrievers:
                sub_query = decision.sub_queries.get(mod, query)
                tasks.append((mod, retrievers[mod], sub_query))
            else:
                logger.warning(
                    f"No retriever registered for modality '{mod}' — skipping."
                )

        if not tasks:
            logger.warning("No valid retrievers for any routed modality.")
            return results

        # Execute retrievals — parallel for multiple modalities
        if len(tasks) == 1:
            mod, retriever, sub_q = tasks[0]
            result = retriever.retrieve(sub_q, top_k=k)
            results.append(result)
        else:
            with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
                future_to_mod = {
                    executor.submit(retriever.retrieve, sub_q, k): mod
                    for mod, retriever, sub_q in tasks
                }
                for future in as_completed(future_to_mod):
                    mod = future_to_mod[future]
                    try:
                        result = future.result()
                        results.append(result)
                    except Exception as e:
                        logger.error(f"Retriever '{mod}' failed: {e}")

        logger.info(
            f"Route complete: {len(results)} results from "
            f"{[r.modality for r in results]}"
        )
        return results

    def __repr__(self) -> str:
        return (
            f"CoordinatorAgent("
            f"provider='{self.config.llm_provider}', "
            f"model='{self.config.get_active_model()}', "
            f"threshold={self.config.confidence_threshold})"
        )


# ============================================================
# CLI Entry Point
# ============================================================

def main() -> None:
    """CLI entry point for testing the Coordinator Agent."""
    parser = argparse.ArgumentParser(
        description="HetRAG Coordinator Agent — Query Router"
    )
    parser.add_argument(
        "--query", type=str, required=True, help="Query to classify"
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="LLM provider (groq or openai). Overrides .env.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use a mock LLM (no API key needed) for testing.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    config = HetRAGConfig()
    if args.provider:
        config.llm_provider = args.provider

    # Build mock LLM if requested
    mock_llm = None
    if args.mock:
        def mock_llm(prompt: str) -> str:
            return json.dumps({
                "modalities": ["text"],
                "confidence_scores": {
                    "text": 0.85, "table": 0.1, "sql": 0.05,
                    "pdf": 0.1, "image": 0.02
                },
                "sub_queries": {"text": args.query},
                "reasoning": "Mock classification — defaulting to text.",
            })

    agent = CoordinatorAgent(config=config, mock_llm=mock_llm)

    print("=" * 60)
    print("HetRAG Coordinator Agent")
    print("=" * 60)
    print(f"Query: {args.query}")
    print()

    decision = agent.classify(args.query)

    print(f"Modalities:        {decision.modalities}")
    print(f"Confidence Scores: {decision.confidence_scores}")
    print(f"Sub-queries:       {decision.sub_queries}")
    print(f"VLM Fallback:      {decision.needs_vlm_fallback}")
    print(f"Reasoning:         {decision.reasoning}")


if __name__ == "__main__":
    main()
