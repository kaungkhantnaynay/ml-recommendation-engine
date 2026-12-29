from datetime import UTC, datetime, timedelta
from random import Random

import pyarrow as pa

from recommender.data.schema import EVENT_SCHEMA, PRODUCT_SCHEMA


def build_synthetic_products() -> pa.Table:
    """Build a small fictional coffee catalog for repeatable tests."""
    rows = [
        {
            "item_id": "demo-espresso",
            "name": "Espresso Blend",
            "description": "Dark roast coffee beans with cocoa notes.",
            "category": "coffee",
            "active": True,
        },
        {
            "item_id": "demo-filter-roast",
            "name": "Filter Roast",
            "description": "Light roast coffee beans with citrus notes.",
            "category": "coffee",
            "active": True,
        },
        {
            "item_id": "demo-dripper",
            "name": "Pour-Over Dripper",
            "description": "Single-cup brewer for paper filters.",
            "category": "equipment",
            "active": True,
        },
        {
            "item_id": "demo-filters",
            "name": "Paper Filters",
            "description": "Paper filters for a pour-over dripper.",
            "category": "equipment",
            "active": True,
        },
    ]
    return pa.Table.from_pylist(rows, schema=PRODUCT_SCHEMA)

def build_synthetic_events(
    products: pa.Table,
    *,
    seed: int,
    basket_count: int = 30,
) -> pa.Table:
    """Generate repeatable purchase baskets from a synthetic catalog."""
    if basket_count < 0:
        raise ValueError("basket_count must be zero or greater")

    if basket_count == 0:
        return EVENT_SCHEMA.empty_table()

    active_products = products.filter(products["active"])
    item_ids = sorted(active_products["item_id"].to_pylist())
    if not item_ids:
        raise ValueError("At least one active product is required")

    rng = Random(seed)
    start = datetime(2024, 1, 1, 9, 0, tzinfo=UTC)
    rows = []

    for basket_index in range(basket_count):
        basket_id = f"demo-basket-{basket_index + 1:04d}"
        subject_id = f"demo-shopper-{basket_index % 5 + 1:02d}"
        occurred_at = start + timedelta(days=basket_index)

        basket_size = rng.randint(1, min(2, len(item_ids)))
        selected_items = rng.sample(item_ids, k=basket_size)

        for line_number, item_id in enumerate(selected_items, start=1):
            rows.append({
                "event_id": f"{basket_id}-line-{line_number}",
                "subject_id": subject_id,
                "item_id": item_id,
                "event_type": "purchase",
                "occurred_at": occurred_at,
                "quantity": rng.randint(1, 3),
                "basket_id": basket_id,
            })

    return pa.Table.from_pylist(rows, schema=EVENT_SCHEMA)