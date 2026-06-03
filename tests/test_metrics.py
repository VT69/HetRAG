"""
Tests for Evaluation Metrics.

Tests all metric functions with known inputs and expected outputs.
"""

import pytest

from hetrag.evaluation.metrics import (
    routing_accuracy,
    recall_at_k,
    exact_match,
    f1_score,
    compute_all_metrics,
)


class TestRoutingAccuracy:
    """Tests for routing_accuracy()."""

    def test_perfect_accuracy(self):
        predicted = [["text"], ["sql"], ["pdf"]]
        ground_truth = [["text"], ["sql"], ["pdf"]]
        assert routing_accuracy(predicted, ground_truth) == 1.0

    def test_zero_accuracy(self):
        predicted = [["text"], ["text"], ["text"]]
        ground_truth = [["sql"], ["pdf"], ["table"]]
        assert routing_accuracy(predicted, ground_truth) == 0.0

    def test_partial_accuracy(self):
        predicted = [["text"], ["sql"], ["pdf"]]
        ground_truth = [["text"], ["table"], ["pdf"]]
        assert routing_accuracy(predicted, ground_truth) == pytest.approx(2 / 3)

    def test_order_independent(self):
        """Set comparison — order should not matter."""
        predicted = [["sql", "text"]]
        ground_truth = [["text", "sql"]]
        assert routing_accuracy(predicted, ground_truth) == 1.0

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            routing_accuracy([["text"]], [["text"], ["sql"]])

    def test_empty_input(self):
        assert routing_accuracy([], []) == 0.0


class TestRecallAtK:
    """Tests for recall_at_k()."""

    def test_perfect_recall(self):
        retrieved = ["a", "b", "c"]
        relevant = ["a", "b", "c"]
        assert recall_at_k(retrieved, relevant, k=3) == 1.0

    def test_zero_recall(self):
        retrieved = ["x", "y", "z"]
        relevant = ["a", "b", "c"]
        assert recall_at_k(retrieved, relevant, k=3) == 0.0

    def test_partial_recall(self):
        retrieved = ["a", "x", "b"]
        relevant = ["a", "b", "c"]
        assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)

    def test_k_limits_results(self):
        retrieved = ["a", "b", "c", "d"]
        relevant = ["c", "d"]
        assert recall_at_k(retrieved, relevant, k=2) == 0.0

    def test_empty_relevant(self):
        assert recall_at_k(["a"], [], k=3) == 0.0


class TestExactMatch:
    """Tests for exact_match()."""

    def test_exact(self):
        assert exact_match("Paris", "Paris") == 1.0

    def test_case_insensitive(self):
        assert exact_match("PARIS", "paris") == 1.0

    def test_article_removal(self):
        assert exact_match("the answer", "answer") == 1.0

    def test_no_match(self):
        assert exact_match("London", "Paris") == 0.0

    def test_whitespace_normalized(self):
        assert exact_match("  hello   world  ", "hello world") == 1.0


class TestF1Score:
    """Tests for f1_score()."""

    def test_perfect_f1(self):
        assert f1_score("the quick brown fox", "the quick brown fox") == 1.0

    def test_zero_f1(self):
        assert f1_score("alpha beta", "gamma delta") == 0.0

    def test_partial_overlap(self):
        score = f1_score("the cat sat", "the cat ran")
        assert 0.0 < score < 1.0

    def test_both_empty(self):
        assert f1_score("", "") == 1.0

    def test_one_empty(self):
        assert f1_score("hello", "") == 0.0
        assert f1_score("", "hello") == 0.0


class TestComputeAllMetrics:
    """Tests for compute_all_metrics()."""

    def test_empty_results(self):
        metrics = compute_all_metrics([])
        assert metrics["num_samples"] == 0
        assert metrics["routing_accuracy"] == 0.0

    def test_single_sample(self):
        results = [{
            "predicted_answer": "Paris",
            "ground_truth_answer": "Paris",
            "predicted_modalities": ["text"],
            "ground_truth_modalities": ["text"],
            "retrieved_docs": ["doc1"],
            "relevant_docs": ["doc1"],
        }]
        metrics = compute_all_metrics(results)
        assert metrics["num_samples"] == 1
        assert metrics["exact_match"] == 1.0
        assert metrics["routing_accuracy"] == 1.0
        assert metrics["recall_at_3"] == 1.0
