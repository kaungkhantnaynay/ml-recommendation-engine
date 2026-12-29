from dataclasses import dataclass

import pyarrow as pa
import pyarrow.compute as pc

from recommender.evaluation.metrics import (
    catalog_coverage_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from recommender.models.base import RankingQuery, RecommendationModel


@dataclass(frozen=True)
class BenchmarkResult:
    k: int
    total_examples: int
    evaluated_examples: int
    unsupported_targets: int
    precision: float
    recall: float
    ndcg: float
    catalog_coverage: float

def evaluate_at_k(
    model: RecommendationModel,
    examples: pa.Table,
    *,
    candidate_item_ids: frozenset[str],
    k: int,
) -> BenchmarkResult:
    """Evaluate a fitted model on validation baskets with eligible targets."""
    if k < 1:
        raise ValueError("k must be at least 1")

    rankings: list[list[str]] = []
    precision_sum = 0.0
    recall_sum = 0.0
    ndcg_sum = 0.0
    unsupported_targets = 0

    columns = ["subject_id", "history_items", "target_items"]
    for example in examples.select(columns).to_pylist():
        targets = set(example["target_items"])
        relevant = targets & candidate_item_ids
        unsupported_targets += len(targets - candidate_item_ids)

        if not relevant:
            continue

        query = RankingQuery(
            subject_id=example["subject_id"],
            history_items=tuple(example["history_items"]),
        )
        ranked = model.rank(query, candidate_item_ids=candidate_item_ids, limit=k)
        ids = [item.item_id for item in ranked]

        if len(ids) > k:
            raise ValueError("Model returned more items than requested")
        if any(item_id not in candidate_item_ids for item_id in ids):
            raise ValueError("Model returned an ineligible item")

        precision_sum += precision_at_k(ids, relevant, k=k)
        recall_sum += recall_at_k(ids, relevant, k=k)
        ndcg_sum += ndcg_at_k(ids, relevant, k=k)
        rankings.append(ids)

    evaluated = len(rankings)
    return BenchmarkResult(
        k=k,
        total_examples=examples.num_rows,
        evaluated_examples=evaluated,
        unsupported_targets=unsupported_targets,
        precision=precision_sum / evaluated if evaluated else 0.0,
        recall=recall_sum / evaluated if evaluated else 0.0,
        ndcg=ndcg_sum / evaluated if evaluated else 0.0,
        catalog_coverage=catalog_coverage_at_k(rankings, candidate_item_ids, k=k),
    )

def evaluate_benchmark(
    model: RecommendationModel,
    examples: pa.Table,
    *,
    candidate_item_ids: frozenset[str],
) -> dict[int, dict[str, BenchmarkResult]]:
    """Evaluate overall, warm, and cold validation results at each cutoff."""
    history_lengths = pc.list_value_length(examples["history_items"])
    is_warm = pc.greater(history_lengths, 0)

    cohorts = {
        "overall": examples,
        "warm": examples.filter(is_warm),
        "cold": examples.filter(pc.invert(is_warm)),
    }

    report = {}
    for k in (4, 5, 10):
        report[k] = {}
        for cohort_name, cohort_examples in cohorts.items():
            report[k][cohort_name] = evaluate_at_k(
                model,
                cohort_examples,
                candidate_item_ids=candidate_item_ids,
                k=k,
            )

    return report