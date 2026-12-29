from pathlib import Path

import pyarrow as pa
import pytest

from recommender.config import load_config
from recommender.models.base import RankedItem, RankingQuery
from recommender.models.popularity import PopularityModel


@pytest.fixture
def trained():
    model = PopularityModel()
    products = pa.table({"item_id": ["Z", "B", "A", "C"]})
    events = pa.table(
        {
            "event_type": ["purchase", "purchase", "purchase", "purchase", "purchase", "view"],
            "item_id": ["B", "B", "A", "B", "C", "A"],
            "basket_id": ["1", "1", "1", "2", "3", None],
            "quantity": [8, 4, 20, 1, 1, 1],
        }
    )
    config = load_config(Path(__file__).resolve().parents[2] / "configs/beanco-demo.toml")
    model.fit(products, events, config=config)
    return model, products, events, config


def test_counts_baskets_and_breaks_ties(trained):
    model, *_ = trained
    assert model.basket_counts() == {"B": 2, "A": 1, "C": 1, "Z": 0}
    expected = [RankedItem("B", 2.0), RankedItem("A", 1.0), RankedItem("C", 1.0)]
    for query in (RankingQuery(), RankingQuery(subject_id="new", history_items=("B",))):
        assert model.rank(query, candidate_item_ids=frozenset("ABCZ"), limit=3) == expected


def test_seed_exclusions_candidates_and_limit(trained):
    model, *_ = trained
    query = RankingQuery(seed_item_ids=("A",), exclude_item_ids=frozenset({"B"}))
    assert model.rank(query, candidate_item_ids=frozenset("ABZX"), limit=4) == [RankedItem("Z", 0)]
    assert model.rank(query, candidate_item_ids=frozenset(), limit=1) == []
    with pytest.raises(ValueError, match="limit"):
        model.rank(query, candidate_item_ids=frozenset("ABC"), limit=0)


def test_refit_replaces_old_counts_and_uses_catalog_fallback(trained):
    model, products, events, config = trained
    model.fit(products, events.slice(0, 0), config=config)
    query = RankingQuery(exclude_item_ids=frozenset("A"))
    assert model.rank(query, candidate_item_ids=frozenset("ZCB"), limit=2) == [
        RankedItem("B", 0),
        RankedItem("C", 0),
    ]
    model.fit(products.slice(0, 0), events.slice(0, 0), config=config)
    assert model.rank(query, candidate_item_ids=frozenset("ZCB"), limit=4) == []
