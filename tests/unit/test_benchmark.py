import pyarrow as pa
import pytest

from recommender.evaluation.benchmark import evaluate_at_k, evaluate_benchmark
from recommender.models.base import RankedItem


class AlphabeticalModel:
    def fit(self, products, events, *, config):
        pass

    def rank(self, query, *, candidate_item_ids, limit):
        items = sorted(candidate_item_ids - query.exclude_item_ids)
        return [RankedItem(item_id=item, score=0.0) for item in items[:limit]]


def test_evaluate_at_k():
    examples = pa.table({
        "subject_id": ["u1", "u2", "u3"],
        "history_items": [["A"], [], ["B"]],
        "target_items": [["A", "C"], ["B", "X"], ["X"]],
    })

    result = evaluate_at_k(
        AlphabeticalModel(),
        examples,
        candidate_item_ids=frozenset({"A", "B", "C"}),
        k=2,
    )

    assert result.total_examples == 3
    assert result.evaluated_examples == 2
    assert result.unsupported_targets == 2
    assert result.precision == pytest.approx(0.5)
    assert result.recall == pytest.approx(0.75)
    assert result.ndcg == pytest.approx((0.613147193 + 0.630929754) / 2)
    assert result.catalog_coverage == pytest.approx(2 / 3)

def test_benchmark_reports_cutoffs_and_cohorts():
    examples = pa.table({
        "subject_id": ["u1", "u1", "u2"],
        "history_items": [[], ["A"], ["C"]],
        "target_items": [["A"], ["E"], ["X"]],
    })
    candidates = frozenset({"A", "B", "C", "D", "E"})

    report = evaluate_benchmark(
        AlphabeticalModel(),
        examples,
        candidate_item_ids=candidates,
    )

    assert set(report) == {4, 5, 10}

    for groups in report.values():
        assert set(groups) == {"overall", "warm", "cold"}
        assert groups["overall"].total_examples == 3
        assert groups["overall"].evaluated_examples == 2
        assert groups["warm"].total_examples == 2
        assert groups["warm"].evaluated_examples == 1
        assert groups["warm"].unsupported_targets == 1
        assert groups["cold"].evaluated_examples == 1

    assert report[4]["cold"].recall == 1.0
    assert report[4]["warm"].recall == 0.0
    assert report[4]["overall"].recall == pytest.approx(0.5)
    assert report[5]["warm"].recall == 1.0
    assert report[10]["overall"].precision == pytest.approx(0.1)
    assert report[4]["overall"].catalog_coverage == pytest.approx(4 / 5)

def test_short_rankings_and_empty_targets():
    examples = pa.table({
        "subject_id": ["empty-target", "missing-recommendation"],
        "history_items": [[], []],
        "target_items": [[], ["B"]],
    })
    result = evaluate_at_k(
        AlphabeticalModel(), examples, candidate_item_ids=frozenset({"B"}), k=4
    )
    assert result.total_examples == 2
    assert result.evaluated_examples == 1
    assert result.precision == 0.25
    assert result.recall == result.catalog_coverage == 1


def test_eligible_query_without_recommendations_is_counted():
    class EmptyModel(AlphabeticalModel):
        def rank(self, query, *, candidate_item_ids, limit):
            return []

    examples = pa.table({"subject_id": ["u"], "history_items": [[]], "target_items": [["B"]]})
    result = evaluate_at_k(EmptyModel(), examples, candidate_item_ids=frozenset({"B"}), k=4)
    assert result.evaluated_examples == 1
    assert result.precision == result.recall == result.ndcg == result.catalog_coverage == 0
