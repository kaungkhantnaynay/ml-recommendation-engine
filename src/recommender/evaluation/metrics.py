from collections.abc import Collection, Iterable, Sequence
from math import log2


def precision_at_k(
    recommended_ids: Sequence[str],
    relevant_ids: Collection[str],
    *,
    k: int,
) -> float:
    """Return the fraction of the first k slots occupied by relevant items."""
    if k < 1:
        raise ValueError("k must be at least 1")

    if len(recommended_ids) != len(set(recommended_ids)):
        raise ValueError("Recommended item IDs must be unique")

    relevant = set(relevant_ids)
    hits = sum(item_id in relevant for item_id in recommended_ids[:k])
    return hits / k

def recall_at_k(
    recommended_ids: Sequence[str],
    relevant_ids: Collection[str],
    *,
    k: int,
) -> float:
    """Return the fraction of distinct relevant items found in the first k slots."""
    if k < 1:
        raise ValueError("k must be at least 1")

    if len(recommended_ids) != len(set(recommended_ids)):
        raise ValueError("Recommended item IDs must be unique")

    relevant = set(relevant_ids)
    if not relevant:
        return 0.0

    hits = sum(item_id in relevant for item_id in recommended_ids[:k])
    return hits / len(relevant)

def ndcg_at_k(
    recommended_ids: Sequence[str],
    relevant_ids: Collection[str],
    *,
    k: int,
) -> float:
    """Score the top k items using binary relevance and logarithmic rank discounts."""
    if k < 1:
        raise ValueError("k must be at least 1")

    if len(recommended_ids) != len(set(recommended_ids)):
        raise ValueError("Recommended item IDs must be unique")

    relevant = set(relevant_ids)
    if not relevant:
        return 0.0

    dcg = sum(
        1 / log2(rank + 1)
        for rank, item_id in enumerate(recommended_ids[:k], start=1)
        if item_id in relevant
    )

    ideal_hits = min(k, len(relevant))
    ideal_dcg = sum(1 / log2(rank + 1) for rank in range(1, ideal_hits + 1))

    return dcg / ideal_dcg

def catalog_coverage_at_k(
    rankings: Iterable[Sequence[str]],
    eligible_ids: Collection[str],
    *,
    k: int,
) -> float:
    """Return the share of eligible items shown in at least one top-k ranking."""
    if k < 1:
        raise ValueError("k must be at least 1")

    eligible = set(eligible_ids)
    shown: set[str] = set()

    for ranking in rankings:
        if len(ranking) != len(set(ranking)):
            raise ValueError("Recommended item IDs must be unique within each ranking")

        top_k = ranking[:k]
        if any(item_id not in eligible for item_id in top_k):
            raise ValueError("Top-k recommendations must belong to the eligible catalog")

        shown.update(top_k)

    if not eligible:
        return 0.0

    return len(shown) / len(eligible)