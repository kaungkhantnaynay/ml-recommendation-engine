import pytest

from recommender.evaluation.metrics import (
    catalog_coverage_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


@pytest.mark.parametrize(
    ("recommendations", "targets", "k", "expected"),
    [
        (["B", "C", "D"], {"B", "D"}, 2, 0.5),  # D is below the cutoff
        (["B"], {"B", "D"}, 4, 0.25),            # Three slots are empty
        ([], {"B", "D"}, 4, 0.0),                 # No recommendations
        (["B", "C"], set(), 2, 0.0),              # No relevant products
    ],
)
def test_precision_at_k(recommendations, targets, k, expected):
    assert precision_at_k(recommendations, targets, k=k) == expected


def test_precision_rejects_duplicate_recommendations():
    with pytest.raises(ValueError, match="unique"):
        precision_at_k(["B", "B"], {"B"}, k=2)


def test_precision_rejects_zero_k():
    with pytest.raises(ValueError, match="at least 1"):
        precision_at_k(["B"], {"B"}, k=0)

@pytest.mark.parametrize(
    ("recommendations", "targets", "k", "expected"),
    [
        (["B", "C", "D"], {"B", "D", "E"}, 2, 1 / 3),
        (["B"], {"B"}, 4, 1.0),
        (["B"], ["B", "B", "D"], 2, 0.5),
        ([], {"B", "D"}, 2, 0.0),
        (["B", "C"], set(), 2, 0.0),
    ],
)
def test_recall_at_k(recommendations, targets, k, expected):
    assert recall_at_k(recommendations, targets, k=k) == pytest.approx(expected)


def test_recall_rejects_duplicate_recommendations():
    with pytest.raises(ValueError, match="unique"):
        recall_at_k(["B", "B"], {"B"}, k=2)


def test_recall_rejects_zero_k():
    with pytest.raises(ValueError, match="at least 1"):
        recall_at_k(["B"], {"B"}, k=0)

@pytest.mark.parametrize(
    ("recommendations", "targets", "k", "expected"),
    [
        (["B", "C"], {"B"}, 2, 1.0),                  # Hit at rank 1
        (["C", "B"], {"B"}, 2, 0.630929754),          # Same hit at rank 2
        (["C", "A", "B"], {"B"}, 2, 0.0),             # Hit below the cutoff
        (["B"], {"B", "D"}, 2, 0.613147193),          # Only one of two ideal hits
        (["B", "D"], {"B", "D", "E"}, 2, 1.0),        # Best possible top two
        ([], {"B"}, 2, 0.0),
        (["B"], set(), 2, 0.0),
    ],
)
def test_ndcg_at_k(recommendations, targets, k, expected):
    assert ndcg_at_k(recommendations, targets, k=k) == pytest.approx(expected)


def test_ndcg_rejects_duplicate_recommendations():
    with pytest.raises(ValueError, match="unique"):
        ndcg_at_k(["B", "B"], {"B"}, k=2)


def test_ndcg_rejects_zero_k():
    with pytest.raises(ValueError, match="at least 1"):
        ndcg_at_k(["B"], {"B"}, k=0)

@pytest.mark.parametrize(
    ("rankings", "eligible", "k", "expected"),
    [
        ([["A", "B", "E"], ["A", "C", "D"]], {"A", "B", "C", "D", "E"}, 2, 0.6),
        ([["A"], ["A"], ["A"]], {"A", "B", "C", "D"}, 1, 0.25),
        ([["A"], [], ["B"]], {"A", "B"}, 4, 1.0),
        ([], {"A", "B"}, 2, 0.0),
        ([], set(), 2, 0.0),
    ],
)
def test_catalog_coverage_at_k(rankings, eligible, k, expected):
    assert catalog_coverage_at_k(rankings, eligible, k=k) == pytest.approx(expected)


def test_catalog_coverage_rejects_duplicates_within_one_ranking():
    with pytest.raises(ValueError, match="unique"):
        catalog_coverage_at_k([["A", "A"]], {"A", "B"}, k=2)


def test_catalog_coverage_rejects_ineligible_items():
    with pytest.raises(ValueError, match="eligible"):
        catalog_coverage_at_k([["A", "X"]], {"A", "B"}, k=2)


def test_catalog_coverage_rejects_zero_k():
    with pytest.raises(ValueError, match="at least 1"):
        catalog_coverage_at_k([["A"]], {"A"}, k=0)