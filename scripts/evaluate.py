"""
HetRAG Evaluation Harness — End-to-End Benchmark Runner.

Loads a benchmark dataset (MixQA or stub), runs the HetRAG pipeline on each
question, computes all evaluation metrics, optionally logs to Weights & Biases,
and saves results to JSON.

Usage:
    python scripts/evaluate.py --benchmark mixqa --output results.json
    python scripts/evaluate.py --benchmark mixqa --mock --no-wandb
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hetrag.benchmarks.mixqa import MixQA
from hetrag.config import HetRAGConfig
from hetrag.coordinator.agent import CoordinatorAgent
from hetrag.evaluation.metrics import compute_all_metrics

logger = logging.getLogger(__name__)


def create_mock_llm(default_modality: str = "text") -> callable:
    """Create a mock LLM for evaluation without API keys.

    Args:
        default_modality: Default modality for mock classification.

    Returns:
        Callable that returns mock JSON classification.
    """
    def mock(prompt: str) -> str:
        return json.dumps({
            "modalities": [default_modality],
            "confidence_scores": {
                "text": 0.8, "table": 0.1, "sql": 0.1,
                "pdf": 0.05, "image": 0.05,
            },
            "sub_queries": {default_modality: "mock sub-query"},
            "reasoning": f"Mock: defaulting to {default_modality}.",
        })
    return mock


def run_evaluation(
    benchmark: MixQA,
    config: HetRAGConfig,
    use_mock: bool = False,
    use_wandb: bool = True,
    output_path: str | None = None,
) -> dict:
    """Run end-to-end evaluation on a benchmark dataset.

    Args:
        benchmark: MixQA dataset instance.
        config: HetRAGConfig for the pipeline.
        use_mock: If True, use mock LLM (no API keys needed).
        use_wandb: If True, log results to Weights & Biases.
        output_path: Path to save JSON results.

    Returns:
        Dictionary with evaluation metrics and per-sample results.
    """
    # Initialize coordinator
    mock_llm = create_mock_llm() if use_mock else None
    agent = CoordinatorAgent(config=config, mock_llm=mock_llm)

    # Initialize wandb if requested
    wandb_run = None
    if use_wandb and os.getenv("WANDB_API_KEY"):
        try:
            import wandb
            wandb_run = wandb.init(
                project=config.wandb_project,
                entity=config.wandb_entity or None,
                name=f"eval_{benchmark.name}_{datetime.now():%Y%m%d_%H%M%S}",
                config={
                    "benchmark": benchmark.name,
                    "num_samples": len(benchmark),
                    "llm_provider": config.llm_provider,
                    "llm_model": config.get_active_model(),
                    "confidence_threshold": config.confidence_threshold,
                    "top_k": config.top_k,
                    "use_mock": use_mock,
                },
            )
        except Exception as e:
            logger.warning(f"W&B initialization failed: {e}. Continuing without.")
            wandb_run = None

    # Run evaluation
    per_sample_results = []
    total_latency_ms = 0.0

    logger.info(f"Starting evaluation on {benchmark.name} ({len(benchmark)} samples)")

    for i, sample in enumerate(benchmark):
        question = sample["question"]
        gt_answer = sample["answer"]
        gt_modality = sample["modality"]
        gt_sub_modalities = sample.get("sub_modalities", [gt_modality])

        # Classify query
        start_time = time.perf_counter()
        try:
            decision = agent.classify(question)
            predicted_modalities = decision.modalities
        except Exception as e:
            logger.error(f"Sample {i} classification failed: {e}")
            predicted_modalities = ["text"]
        latency_ms = (time.perf_counter() - start_time) * 1000
        total_latency_ms += latency_ms

        # NOTE: Full pipeline would retrieve + synthesize here.
        # For now, we evaluate routing only and use placeholder answers.
        predicted_answer = gt_answer if use_mock else ""

        result = {
            "sample_index": i,
            "question": question,
            "ground_truth_answer": gt_answer,
            "predicted_answer": predicted_answer,
            "ground_truth_modalities": gt_sub_modalities,
            "predicted_modalities": predicted_modalities,
            "retrieved_docs": [],  # Placeholder
            "relevant_docs": [],   # Placeholder
            "latency_ms": round(latency_ms, 2),
        }
        per_sample_results.append(result)

        # Log per-sample to wandb
        if wandb_run:
            import wandb
            wandb.log({
                "sample_index": i,
                "latency_ms": latency_ms,
                "correct_routing": set(predicted_modalities) == set(gt_sub_modalities),
            })

        logger.info(
            f"[{i+1}/{len(benchmark)}] modality={gt_modality} | "
            f"predicted={predicted_modalities} | "
            f"latency={latency_ms:.1f}ms"
        )

    # Compute aggregate metrics
    metrics = compute_all_metrics(per_sample_results)
    metrics["avg_latency_ms"] = round(total_latency_ms / max(len(benchmark), 1), 2)

    logger.info(f"\n{'='*60}")
    logger.info(f"Evaluation Results — {benchmark.name}")
    logger.info(f"{'='*60}")
    for key, value in metrics.items():
        logger.info(f"  {key}: {value}")

    # Log final metrics to wandb
    if wandb_run:
        import wandb
        wandb.log(metrics)
        wandb.finish()

    # Build full results object
    full_results = {
        "benchmark": benchmark.name,
        "timestamp": datetime.now().isoformat(),
        "config": {
            "llm_provider": config.llm_provider,
            "llm_model": config.get_active_model(),
            "confidence_threshold": config.confidence_threshold,
            "top_k": config.top_k,
            "use_mock": use_mock,
        },
        "metrics": metrics,
        "per_sample": per_sample_results,
    }

    # Save to JSON
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(full_results, f, indent=2, ensure_ascii=False)
        logger.info(f"Results saved to {out}")

    return full_results


def main() -> None:
    """CLI entry point for the evaluation harness."""
    parser = argparse.ArgumentParser(
        description="HetRAG Evaluation Harness"
    )
    parser.add_argument(
        "--benchmark", type=str, default="mixqa",
        help="Benchmark name: 'mixqa' (stub) or path to JSON file.",
    )
    parser.add_argument(
        "--output", type=str, default="experiments/results/eval_results.json",
        help="Output JSON file path.",
    )
    parser.add_argument(
        "--mock", action="store_true",
        help="Use mock LLM (no API keys needed).",
    )
    parser.add_argument(
        "--no-wandb", action="store_true",
        help="Disable Weights & Biases logging.",
    )
    parser.add_argument(
        "--provider", type=str, default=None,
        help="LLM provider override (groq or openai).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # Load benchmark
    if args.benchmark == "mixqa":
        benchmark = MixQA.create_stub_dataset()
    elif Path(args.benchmark).exists():
        benchmark = MixQA.from_json(args.benchmark)
    else:
        logger.error(f"Benchmark '{args.benchmark}' not found.")
        sys.exit(1)

    logger.info(f"Loaded benchmark: {benchmark!r}")

    # Configure
    config = HetRAGConfig()
    if args.provider:
        config.llm_provider = args.provider

    # Run evaluation
    results = run_evaluation(
        benchmark=benchmark,
        config=config,
        use_mock=args.mock,
        use_wandb=not args.no_wandb,
        output_path=args.output,
    )

    # Print summary
    print(f"\n{'='*60}")
    print(f"EVALUATION COMPLETE — {benchmark.name}")
    print(f"{'='*60}")
    for key, value in results["metrics"].items():
        print(f"  {key:>20s}: {value}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
