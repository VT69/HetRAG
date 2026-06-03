"""
Evaluation Metrics — Routing Accuracy, Recall@k, EM, F1.

Fully implemented evaluation metrics for the HetRAG pipeline.
All metrics operate on simple Python types (strings, lists) and
are independently testable without any pipeline dependencies.
"""

from __future__ import annotations

import logging
import re
import string
from collections import Counter

logger = logging.getLogger(__name__)


def _normalize_text(text: str) -> str:
    """Normalize text for comparison: lowercase, remove punctuation/articles.

    Follows the standard SQuAD normalization procedure.

    Args:
        text: Raw text string.

    Returns:
        Normalized text string.
    """
    text = text.lower()
    # Remove articles
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Collapse whitespace
    text = " ".join(text.split())
    return text


def _get_tokens(text: str) -> list[str]:
    """Tokenize normalized text into words.

    Args:
        text: Normalized text string.

    Returns:
        List of word tokens.
    """
    return _normalize_text(text).split()


def routing_accuracy(
    predicted: list[list[str]],
    ground_truth: list[list[str]],
) -> float:
    """Compute routing accuracy across a batch of queries.

    A routing decision is correct if the predicted set of modalities
    exactly matches the ground truth set (order-independent).

    Args:
        predicted: List of predicted modality lists, one per query.
        ground_truth: List of ground truth modality lists, one per query.

    Returns:
        Fraction of queries with exactly correct routing (0.0 to 1.0).

    Raises:
        ValueError: If predicted and ground_truth have different lengths.
    """
    if len(predicted) != len(ground_truth):
        raise ValueError(
            f"Length mismatch: {len(predicted)} predictions vs "
            f"{len(ground_truth)} ground truth."
        )

    if not predicted:
        return 0.0

    correct = sum(
        1 for pred, gt in zip(predicted, ground_truth)
        if set(pred) == set(gt)
    )
    return correct / len(predicted)


def recall_at_k(
    retrieved: list[str],
    relevant: list[str],
    k: int = 3,
) -> float:
    """Compute Recall@k for a single query.

    Measures the fraction of relevant documents that appear in the
    top-k retrieved documents.

    Args:
        retrieved: Ordered list of retrieved document IDs/texts.
        relevant: List of ground-truth relevant document IDs/texts.
        k: Number of top results to consider.

    Returns:
        Recall@k score (0.0 to 1.0).
    """
    if not relevant:
        return 0.0

    top_k = set(retrieved[:k])
    relevant_set = set(relevant)
    hits = len(top_k & relevant_set)
    return hits / len(relevant_set)


def exact_match(predicted: str, ground_truth: str) -> float:
    """Compute Exact Match (EM) between predicted and ground truth.

    Both strings are normalized before comparison.

    Args:
        predicted: Predicted answer string.
        ground_truth: Ground truth answer string.

    Returns:
        1.0 if exact match after normalization, 0.0 otherwise.
    """
    return 1.0 if _normalize_text(predicted) == _normalize_text(ground_truth) else 0.0


def f1_score(predicted: str, ground_truth: str) -> float:
    """Compute token-level F1 score between predicted and ground truth.

    Follows the SQuAD evaluation methodology: tokenize, count overlaps,
    compute precision and recall, return harmonic mean.

    Args:
        predicted: Predicted answer string.
        ground_truth: Ground truth answer string.

    Returns:
        F1 score (0.0 to 1.0).
    """
    pred_tokens = _get_tokens(predicted)
    gt_tokens = _get_tokens(ground_truth)

    if not pred_tokens and not gt_tokens:
        return 1.0
    if not pred_tokens or not gt_tokens:
        return 0.0

    pred_counter = Counter(pred_tokens)
    gt_counter = Counter(gt_tokens)

    # Count common tokens
    common = sum((pred_counter & gt_counter).values())

    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall = common / len(gt_tokens)

    return 2.0 * (precision * recall) / (precision + recall)


def compute_all_metrics(
    results: list[dict],
) -> dict[str, float]:
    """Compute all metrics over a batch of evaluation results.

    Args:
        results: List of dicts, each with keys:
            - "predicted_answer" (str)
            - "ground_truth_answer" (str)
            - "predicted_modalities" (list[str])
            - "ground_truth_modalities" (list[str])
            - "retrieved_docs" (list[str])
            - "relevant_docs" (list[str])

    Returns:
        Dict with aggregated metrics:
            - "routing_accuracy": float
            - "recall_at_3": float
            - "exact_match": float
            - "f1_score": float
            - "num_samples": int
    """
    if not results:
        return {
            "routing_accuracy": 0.0,
            "recall_at_3": 0.0,
            "exact_match": 0.0,
            "f1_score": 0.0,
            "num_samples": 0,
        }

    # Routing accuracy
    pred_mods = [r.get("predicted_modalities", []) for r in results]
    gt_mods = [r.get("ground_truth_modalities", []) for r in results]
    ra = routing_accuracy(pred_mods, gt_mods)

    # Per-sample metrics
    em_scores = []
    f1_scores = []
    recall_scores = []

    for r in results:
        pred_ans = r.get("predicted_answer", "")
        gt_ans = r.get("ground_truth_answer", "")
        retrieved = r.get("retrieved_docs", [])
        relevant = r.get("relevant_docs", [])

        em_scores.append(exact_match(pred_ans, gt_ans))
        f1_scores.append(f1_score(pred_ans, gt_ans))
        recall_scores.append(recall_at_k(retrieved, relevant, k=3))

    return {
        "routing_accuracy": round(ra, 4),
        "recall_at_3": round(sum(recall_scores) / len(recall_scores), 4),
        "exact_match": round(sum(em_scores) / len(em_scores), 4),
        "f1_score": round(sum(f1_scores) / len(f1_scores), 4),
        "num_samples": len(results),
    }
