from dataclasses import dataclass
from typing import Protocol

import pyarrow as pa

from recommender.config import ProjectConfig


@dataclass(frozen=True)
class RankingQuery:
    """Information available when asking for recommendations."""

    subject_id: str | None = None
    history_items: tuple[str, ...] = ()
    seed_item_ids: tuple[str, ...] = ()
    exclude_item_ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class RankedItem:
    """One recommended product and its model score."""

    item_id: str
    score: float

class RecommendationModel(Protocol):
    """Operations shared by recommendation models."""

    def fit(
        self,
        products: pa.Table,
        events: pa.Table,
        *,
        config: ProjectConfig,
    ) -> None:
        """Fit the model using the training catalog and training events."""
        ...

    def rank(
        self,
        query: RankingQuery,
        *,
        candidate_item_ids: frozenset[str],
        limit: int,
    ) -> list[RankedItem]:
        """Return up to limit unique, eligible items in descending score order.

        Explicit exclusions apply. An empty candidate set yields an empty list.
        Break equal scores deterministically.
        """
        ...