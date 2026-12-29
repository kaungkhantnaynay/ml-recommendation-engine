import pandas as pd
import pyarrow as pa


def assign_basket_splits(
    events: pa.Table, *, validation_start=None, test_start=None
) -> pd.DataFrame:
    """Assign validated purchase baskets to chronological dataset splits."""
    rows = events.select(["event_type", "basket_id", "occurred_at"]).to_pandas()
    purchases = rows.loc[rows["event_type"] == "purchase"]

    baskets = (
        purchases.groupby("basket_id", as_index=False)
        .agg(basket_time=("occurred_at", "max"))
        .sort_values(["basket_time", "basket_id"], ignore_index=True)
    )

    if baskets.empty:
        raise ValueError("Cannot split a dataset with no purchase baskets")

    basket_count = len(baskets)
    if validation_start is None and test_start is None:
        validation_start = baskets["basket_time"].iloc[int(basket_count * 0.70)]
        test_start = baskets["basket_time"].iloc[int(basket_count * 0.85)]

    elif validation_start is None or test_start is None or validation_start >= test_start:
        raise ValueError("Provide both split cutoffs in chronological order")

    baskets["split"] = "train"
    baskets.loc[baskets["basket_time"] >= validation_start, "split"] = "validation"
    baskets.loc[baskets["basket_time"] >= test_start, "split"] = "test"

    if baskets["split"].nunique() < 3:
        raise ValueError("The 70% and 85% cutoffs do not produce three nonempty time periods")

    return baskets


def assign_purchase_splits(events: pa.Table, baskets: pd.DataFrame) -> pa.Table:
    """Attach each purchase event's basket split to the original event row."""
    split_by_basket = baskets.set_index("basket_id")["split"]

    if not split_by_basket.index.is_unique:
        raise ValueError("Expected one split assignment per basket")

    if not split_by_basket.isin(["train", "validation", "test"]).all():
        raise ValueError("Basket assignments contain an invalid split label")

    is_purchase = events["event_type"].to_pandas().eq("purchase")
    purchases = events.filter(pa.array(is_purchase, type=pa.bool_()))

    basket_ids = purchases["basket_id"].to_pandas()
    labels = basket_ids.map(split_by_basket)

    if labels.isna().any():
        missing_ids = basket_ids[labels.isna()].unique().tolist()
        raise ValueError(f"Missing split assignment for purchase baskets: {missing_ids[:5]}")

    return purchases.append_column("split", pa.array(labels, type=pa.string()))


def build_validation_examples(labeled: pa.Table) -> pd.DataFrame:
    """Build next-basket examples using purchases known before each target."""
    columns = ["subject_id", "basket_id", "item_id", "occurred_at", "split"]
    rows = labeled.select(columns).to_pandas()
    rows = rows.loc[rows["subject_id"].notna() & rows["split"].isin(["train", "validation"])]

    baskets = rows.groupby(["subject_id", "basket_id"], as_index=False).agg(
        started_at=("occurred_at", "min"),
        finished_at=("occurred_at", "max"),
        items=("item_id", lambda items: tuple(sorted(set(items)))),
        split=("split", "first"),
    )

    examples = []
    for subject_id, customer in baskets.groupby("subject_id"):
        completed = list(customer.sort_values(["finished_at", "basket_id"]).itertuples(index=False))
        targets = customer.loc[customer["split"] == "validation"].sort_values(
            ["started_at", "basket_id"]
        )
        history = []
        cursor = 0

        for target in targets.itertuples(index=False):
            while cursor < len(completed) and completed[cursor].finished_at < target.started_at:
                history.extend(completed[cursor].items)
                cursor += 1

            examples.append(
                {
                    "subject_id": subject_id,
                    "basket_id": target.basket_id,
                    "target_time": target.started_at,
                    "history_items": tuple(history),
                    "target_items": target.items,
                }
            )

    return pd.DataFrame(
        examples,
        columns=["subject_id", "basket_id", "target_time", "history_items", "target_items"],
    )
