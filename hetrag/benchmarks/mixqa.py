"""
MixQA — Mixed-Modality QA Benchmark.

A 100-sample benchmark spanning five modalities (text, table, SQL, PDF, image)
for evaluating heterogeneous RAG systems. Includes a stub dataset generator
for testing without the full benchmark.

Usage:
    >>> from hetrag.benchmarks.mixqa import MixQA
    >>> dataset = MixQA.create_stub_dataset()
    >>> print(len(dataset))  # 10 stub samples
    >>> for sample in dataset:
    ...     print(sample["question"], sample["modality"])
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)


class MixQASample:
    """A single MixQA benchmark sample.

    Attributes:
        question: Natural language question.
        answer: Ground truth answer string.
        modality: Target modality (text, table, sql, pdf, image, mixed).
        sub_modalities: For mixed queries, the component modalities.
        evidence: Ground truth evidence text/path.
        metadata: Additional sample metadata.
    """

    def __init__(
        self,
        question: str,
        answer: str,
        modality: str,
        sub_modalities: list[str] | None = None,
        evidence: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.question = question
        self.answer = answer
        self.modality = modality
        self.sub_modalities = sub_modalities or [modality]
        self.evidence = evidence
        self.metadata = metadata or {}

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "question": self.question,
            "answer": self.answer,
            "modality": self.modality,
            "sub_modalities": self.sub_modalities,
            "evidence": self.evidence,
            "metadata": self.metadata,
        }

    def __repr__(self) -> str:
        return (
            f"MixQASample(modality='{self.modality}', "
            f"q='{self.question[:50]}...')"
        )


class MixQA:
    """MixQA benchmark dataset loader.

    Loads and provides access to the MixQA mixed-modality QA benchmark.
    Supports loading from JSON files or creating stub datasets for testing.

    Attributes:
        samples: List of MixQASample instances.
        name: Dataset name identifier.
    """

    def __init__(self, samples: list[MixQASample] | None = None, name: str = "mixqa") -> None:
        """Initialize MixQA dataset.

        Args:
            samples: Pre-loaded samples. If None, dataset is empty.
            name: Dataset identifier.
        """
        self.samples = samples or []
        self.name = name

    @classmethod
    def from_json(cls, path: str | Path) -> MixQA:
        """Load MixQA dataset from a JSON file.

        Args:
            path: Path to JSON file with benchmark samples.

        Returns:
            MixQA instance with loaded samples.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Benchmark file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        samples = [
            MixQASample(
                question=item["question"],
                answer=item["answer"],
                modality=item["modality"],
                sub_modalities=item.get("sub_modalities"),
                evidence=item.get("evidence", ""),
                metadata=item.get("metadata", {}),
            )
            for item in data
        ]

        logger.info(f"Loaded {len(samples)} samples from {path}")
        return cls(samples=samples)

    @classmethod
    def create_stub_dataset(cls) -> MixQA:
        """Create a 10-sample stub dataset for testing.

        Returns:
            MixQA instance with representative samples across all modalities.
        """
        stub_samples = [
            MixQASample(
                question="What is retrieval-augmented generation?",
                answer="RAG is a technique that combines retrieval of relevant documents with text generation to produce more accurate and grounded responses.",
                modality="text",
                evidence="RAG combines information retrieval with language generation.",
            ),
            MixQASample(
                question="What was the company's total revenue in Q3 2024?",
                answer="$12.4 billion",
                modality="table",
                evidence="Revenue table row: Q3 2024 | $12.4B",
            ),
            MixQASample(
                question="How many orders were placed in December 2024?",
                answer="45,231 orders",
                modality="sql",
                evidence="SELECT COUNT(*) FROM orders WHERE month='2024-12'",
            ),
            MixQASample(
                question="What are the key findings in the 2024 annual report?",
                answer="Revenue grew 15% YoY, operating margin improved to 28%, and international expansion added 12 new markets.",
                modality="pdf",
                evidence="Annual report page 3, executive summary section.",
            ),
            MixQASample(
                question="What trend does the revenue chart show for 2024?",
                answer="The chart shows a steady upward trend with Q3 being the strongest quarter.",
                modality="image",
                evidence="Revenue bar chart showing quarterly growth.",
            ),
            MixQASample(
                question="Compare the Q3 revenue from the financial table with the number of orders in the database.",
                answer="Q3 revenue was $12.4B from 45,231 orders, averaging $274K per order.",
                modality="mixed",
                sub_modalities=["table", "sql"],
                evidence="Cross-reference: revenue table + orders database.",
            ),
            MixQASample(
                question="What does the abstract of the machine learning survey paper say?",
                answer="The survey covers recent advances in deep learning for NLP, including transformers, pre-training, and few-shot learning.",
                modality="pdf",
                evidence="PDF page 1, abstract section.",
            ),
            MixQASample(
                question="List all customers from New York with orders over $10,000.",
                answer="John Smith ($15,200), Jane Doe ($12,800), Bob Wilson ($11,500)",
                modality="sql",
                evidence="SELECT name, total FROM customers JOIN orders WHERE state='NY' AND total > 10000",
            ),
            MixQASample(
                question="What does the architecture diagram show about the system's data flow?",
                answer="The diagram shows data flowing from ingestion through preprocessing, indexing, and finally to the retrieval and generation stages.",
                modality="image",
                evidence="Architecture diagram showing pipeline stages.",
            ),
            MixQASample(
                question="Summarize the report findings and cross-reference with the sales database totals.",
                answer="The report projects 20% growth which aligns with the database showing $50M in confirmed orders for next quarter.",
                modality="mixed",
                sub_modalities=["pdf", "sql"],
                evidence="PDF summary + SQL aggregation.",
            ),
        ]

        logger.info(f"Created stub MixQA dataset with {len(stub_samples)} samples")
        return cls(samples=stub_samples, name="mixqa_stub")

    def save_json(self, path: str | Path) -> None:
        """Save dataset to a JSON file.

        Args:
            path: Output file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = [s.to_dict() for s in self.samples]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {len(self.samples)} samples to {path}")

    def filter_by_modality(self, modality: str) -> MixQA:
        """Return a filtered dataset containing only the given modality.

        Args:
            modality: Modality to filter for.

        Returns:
            New MixQA instance with filtered samples.
        """
        filtered = [s for s in self.samples if s.modality == modality]
        return MixQA(samples=filtered, name=f"{self.name}_{modality}")

    def get_modality_distribution(self) -> dict[str, int]:
        """Return count of samples per modality.

        Returns:
            Dict mapping modality names to sample counts.
        """
        dist: dict[str, int] = {}
        for s in self.samples:
            dist[s.modality] = dist.get(s.modality, 0) + 1
        return dist

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.samples[index].to_dict()

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for s in self.samples:
            yield s.to_dict()

    def __repr__(self) -> str:
        return (
            f"MixQA(name='{self.name}', "
            f"num_samples={len(self.samples)}, "
            f"modalities={self.get_modality_distribution()})"
        )
