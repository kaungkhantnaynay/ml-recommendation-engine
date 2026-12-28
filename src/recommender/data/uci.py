from pathlib import Path

import pandas as pd
import pyarrow as pa

from recommender.data.schema import EVENT_SCHEMA, PRODUCT_SCHEMA

EXCLUDED_STOCK_CODES = frozenset(
    {"POST", "DOT", "C2", "23444", "BANK CHARGES", "AMAZONFEE", "B", "M", "m", "S"}
)


def read_uci_workbook(path: Path) -> pd.DataFrame:
    """Read the UCI Online Retail workbook and preserve identifiers as strings."""
    rows = pd.read_excel(
        path,
        engine="openpyxl",
        dtype={
            "InvoiceNo": "string",
            "StockCode": "string",
            "CustomerID": "string",
        },
    )
    rows["source_row"] = rows.index + 2
    return rows

def filter_purchase_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep merchandise purchases, including purchases by anonymous customers."""
    cancelled = rows["InvoiceNo"].str.startswith("C", na=False)
    positive_sale = (rows["Quantity"] > 0) & (rows["UnitPrice"] > 0)

    stock_codes = rows["StockCode"]
    excluded = stock_codes.isin(EXCLUDED_STOCK_CODES) | stock_codes.str.startswith(
        "gift_0001_", na=False
    )

    return rows.loc[~cancelled & positive_sale & ~excluded].copy()

def build_products(purchases: pd.DataFrame) -> pa.Table:
    """Build one catalog entry per stock code in the supplied purchases."""
    labels = purchases[["StockCode", "Description"]].copy()
    labels["Description"] = labels["Description"].str.strip()

    counts = (
        labels.groupby(["StockCode", "Description"])
        .size()
        .reset_index(name="uses")
    )
    catalog = (
        counts.sort_values(
            ["StockCode", "uses", "Description"],
            ascending=[True, False, True],
        )
        .drop_duplicates("StockCode")
        .reset_index(drop=True)
    )

    products = pd.DataFrame({
        "item_id": catalog["StockCode"],
        "name": catalog["Description"],
        "description": catalog["Description"],
        "category": None,
        "attributes": None,
        "price": None,
        "active": True,
        "updated_at": None,
    })
    return pa.Table.from_pandas(products, schema=PRODUCT_SCHEMA, preserve_index=False)

def build_events(purchases: pd.DataFrame) -> pa.Table:
    """Map each retained workbook line to one purchase event."""
    occurred_at = (
        purchases["InvoiceDate"]
        .dt.tz_localize("Europe/London")
        .dt.tz_convert("UTC")
    )

    events = pd.DataFrame({
        "event_id": "uci-retail-line-" + purchases["source_row"].astype("string"),
        "subject_id": purchases["CustomerID"],
        "item_id": purchases["StockCode"],
        "event_type": "purchase",
        "occurred_at": occurred_at,
        "quantity": purchases["Quantity"],
        "basket_id": purchases["InvoiceNo"],
        "request_id": None,
        "placement": None,
    })
    return pa.Table.from_pandas(events, schema=EVENT_SCHEMA, preserve_index=False)