"""Basket-frequency popularity with deterministic catalog fallback."""

from itertools import islice

import pyarrow as pa

from recommender.config import ProjectConfig
from recommender.models.base import RankedItem, RankingQuery


class PopularityModel:
    def __init__(self) -> None:
        self._ranking: tuple[RankedItem, ...] | None = None

    def fit(self, products: pa.Table, events: pa.Table, *, config: ProjectConfig) -> None:
        """Count distinct purchase baskets per eligible training-catalog item."""
        rows = events.select(["event_type", "basket_id", "item_id"]).to_pandas()
        purchases = rows.loc[rows.event_type == "purchase", ["basket_id", "item_id"]]
        counts = purchases.drop_duplicates()["item_id"].value_counts()
        catalog = products["item_id"].to_pylist()
        self.load_counts({item: int(counts.get(item, 0)) for item in catalog})

    def load_counts(self, counts: dict[str, int]) -> None:
        if any(type(count) is not int or count < 0 for count in counts.values()):
            raise ValueError("Expected nonnegative integer basket counts")
        self._ranking = tuple(
            RankedItem(item, float(count))
            for item, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
        )

    def basket_counts(self) -> dict[str, int]:
        if self._ranking is None:
            raise ValueError("Fit or load the popularity model first")
        return {item.item_id: int(item.score) for item in self._ranking}

    def rank(
        self,
        query: RankingQuery,
        *,
        candidate_item_ids: frozenset[str],
        limit: int,
    ) -> list[RankedItem]:
        if self._ranking is None:
            raise ValueError("Fit or load the popularity model first")
        if limit < 1:
            raise ValueError("limit must be at least 1")
        excluded = query.exclude_item_ids.union(query.seed_item_ids)
        eligible = (
            item
            for item in self._ranking
            if item.item_id in candidate_item_ids and item.item_id not in excluded
        )
        return list(islice(eligible, limit))
