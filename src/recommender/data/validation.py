from decimal import Decimal, InvalidOperation

import pandas as pd
import pyarrow as pa

from recommender.data.schema import EVENT_SCHEMA, EVENT_TYPES, PRODUCT_SCHEMA


def _check_schema(table: pa.Table, expected: pa.Schema, name: str) -> None:
    """Check that a table has the canonical fields in the expected order."""
    if table.column_names != expected.names:
        raise ValueError(f"{name}: expected columns {expected.names}, got {table.column_names}")

    for actual, required in zip(table.schema, expected, strict=True):
        if actual != required:
            raise ValueError(f"{name}.{required.name}: expected {required}, got {actual}")


def validate_schemas(products: pa.Table, events: pa.Table) -> None:
    """Check the structure of the product and event tables."""
    _check_schema(products, PRODUCT_SCHEMA, "products")
    _check_schema(events, EVENT_SCHEMA, "events")


def _find_id_issues(
    table: pa.Table,
    id_column: str,
    row_column: str,
) -> pd.DataFrame:
    """Return every row whose ID is blank or repeated."""
    ids = table[id_column].to_pandas().astype("string")

    blank = ids.fillna("").str.strip().eq("")
    duplicate = ids.duplicated(keep=False) & ~blank

    issues = pd.DataFrame({id_column: ids})
    issues.index.name = row_column
    issues.loc[blank, "reason"] = f"blank_{id_column}"
    issues.loc[duplicate, "reason"] = f"duplicate_{id_column}"

    return issues.loc[blank | duplicate].reset_index()


def find_product_id_issues(products: pa.Table) -> pd.DataFrame:
    """Find blank or duplicate item IDs in the product catalog."""
    return _find_id_issues(products, "item_id", "product_row")


def find_event_id_issues(events: pa.Table) -> pd.DataFrame:
    """Find blank or duplicate event IDs in the interaction table."""
    return _find_id_issues(events, "event_id", "event_row")


def find_event_item_issues(
    events: pa.Table,
    products: pa.Table,
) -> pd.DataFrame:
    """Find events with a blank item ID or no matching catalog entry."""
    references = events.select(["event_id", "item_id"]).to_pandas()
    references.index.name = "event_row"

    item_ids = references["item_id"].astype("string")
    catalog_ids = products["item_id"].to_pandas().astype("string")

    blank = item_ids.fillna("").str.strip().eq("")
    unknown = ~blank & ~item_ids.isin(catalog_ids)

    references.loc[blank, "reason"] = "blank_item_id"
    references.loc[unknown, "reason"] = "unknown_item_id"

    return references.loc[blank | unknown].reset_index()


def find_event_value_issues(events: pa.Table) -> pd.DataFrame:
    """Report each invalid event type or quantity."""
    values = events.select(["event_id", "event_type", "quantity"]).to_pandas(
        types_mapper=pd.ArrowDtype
    )
    values.index.name = "event_row"

    invalid_type = ~values["event_type"].isin(EVENT_TYPES)
    invalid_quantity = values["quantity"].isna() | values["quantity"].le(0)

    type_issues = values.loc[invalid_type].assign(reason="invalid_event_type")
    quantity_issues = values.loc[invalid_quantity].assign(reason="invalid_quantity")

    return pd.concat([type_issues, quantity_issues]).sort_index().reset_index()


def find_event_timestamp_issues(events: pa.Table) -> pd.DataFrame:
    """Find events whose occurrence time is missing."""
    timestamps = events.select(["event_id", "occurred_at"]).to_pandas(types_mapper=pd.ArrowDtype)
    timestamps.index.name = "event_row"

    missing_time = timestamps["occurred_at"].isna()
    return timestamps.loc[missing_time].assign(reason="missing_occurred_at").reset_index()


def find_purchase_basket_issues(events: pa.Table) -> pd.DataFrame:
    """Find purchase events with a missing or blank basket ID."""
    baskets = events.select(["event_id", "event_type", "basket_id"]).to_pandas(
        types_mapper=pd.ArrowDtype
    )
    baskets.index.name = "event_row"

    is_purchase = baskets["event_type"].eq("purchase").fillna(False)
    blank_basket = baskets["basket_id"].fillna("").str.strip().eq("")

    return baskets.loc[is_purchase & blank_basket].assign(reason="missing_basket_id").reset_index()


def build_validation_report(
    products: pa.Table,
    events: pa.Table,
) -> pd.DataFrame:
    """Return one row per validation issue across both canonical tables."""
    validate_schemas(products, events)

    product_issues = (
        find_product_id_issues(products)
        .rename(columns={"product_row": "row_number", "item_id": "record_id"})
        .assign(table="products")
    )

    event_issues = pd.concat(
        [
            find_event_id_issues(events),
            find_event_item_issues(events, products),
            find_event_value_issues(events),
            find_event_timestamp_issues(events),
            find_purchase_basket_issues(events),
        ],
        ignore_index=True,
    )
    event_issues = event_issues.rename(
        columns={"event_row": "row_number", "event_id": "record_id"}
    ).assign(table="events")

    columns = ["table", "row_number", "record_id", "reason"]
    report = pd.concat(
        [product_issues[columns], event_issues[columns]],
        ignore_index=True,
    )
    return report.sort_values(["table", "row_number", "reason"], ignore_index=True)


def _valid_price(value: str) -> bool:
    try:
        price = Decimal(value)
    except InvalidOperation:
        return False
    return price.is_finite() and price >= 0


def clean_snapshot(products: pa.Table, events: pa.Table):
    """Collapse identical event replays, quarantine conflicts and invalid references."""
    validate_schemas(products, events)
    original = events.to_pandas(types_mapper=pd.ArrowDtype)
    replay = original.duplicated()
    # Keep every conflicting version for review, including its replayed copies.
    conflicts = original.loc[~replay, "event_id"]
    conflicts = conflicts[conflicts.duplicated(keep=False)]
    replay &= ~original["event_id"].isin(conflicts)
    positions = original.index[~replay]
    events = events.take(pa.array(positions, type=pa.int64()))
    report = build_validation_report(products, events)
    catalog = products.to_pandas(types_mapper=pd.ArrowDtype)
    extra = []
    for column in PRODUCT_SCHEMA:
        invalid = catalog[column.name].isna() if not column.nullable else None
        if column.name == "name":
            invalid |= catalog["name"].str.strip().eq("").fillna(False)
        if invalid is not None and invalid.any():
            extra.append(
                pd.DataFrame(
                    {
                        "table": "products",
                        "row_number": catalog.index[invalid],
                        "record_id": catalog.loc[invalid, "item_id"].to_numpy(),
                        "reason": f"invalid_{column.name}",
                    }
                )
            )
    prices = catalog["price"].dropna()
    bad_prices = prices.index[~prices.map(_valid_price).astype(bool)]
    if len(bad_prices):
        extra.append(
            pd.DataFrame(
                {
                    "table": "products",
                    "row_number": bad_prices,
                    "record_id": catalog.loc[bad_prices, "item_id"].to_numpy(),
                    "reason": "invalid_price",
                }
            )
        )
    if extra:
        report = pd.concat([report, *extra], ignore_index=True)
    bad_products = report.loc[report.table == "products", "row_number"]
    products = products.filter(pa.array(~catalog.index.isin(bad_products)))
    # Removing an invalid product can invalidate previously matching events.
    refs = (
        find_event_item_issues(events, products)
        .rename(columns={"event_row": "row_number", "event_id": "record_id"})
        .assign(table="events")
    )
    report = pd.concat([report, refs[report.columns]], ignore_index=True).drop_duplicates()
    bad_events = report.loc[report.table == "events", "row_number"]
    events = events.filter(pa.array(~pd.RangeIndex(events.num_rows).isin(bad_events)))
    event_mask = report.table == "events"
    report.loc[event_mask, "row_number"] = positions.take(
        report.loc[event_mask, "row_number"].astype(int)
    ).to_numpy()
    return products, events, report.reset_index(drop=True), int(replay.sum())
